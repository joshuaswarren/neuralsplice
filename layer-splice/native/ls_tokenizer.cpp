// ls-tokenizer: persistent vocab-only tokenizer/detokenizer/chat-template
// daemon for the LayerSplice door.
//
// Replaces the llama-server sidecar a llamacpp-route `splice serve` used
// to spawn per session: the same three endpoints and response schemas,
// but a `vocab_only` model load — no inference context, sub-second
// startup, single-digit MB resident — and HTTP/1.1 keep-alive held for
// the session, so the door's per-token /detokenize never pays a TCP
// reconnect and no second full engine process loads the weights.
//
//   ls-tokenizer --model MODEL.gguf --port PORT [--host 127.0.0.1]
//
//   GET  /health          -> {"status":"ok"}
//   POST /tokenize        {"content":<str|[str|int,...]>,
//                          "add_special":bool,"parse_special":bool}
//                      -> {"tokens":[...]}
//   POST /detokenize      {"tokens":[...]} -> {"content":str}
//   GET  /vocab           -> {"n_vocab":N,"eog":[...]}: the logits row width
//                         and the end-of-generation ids, for the door's
//                         sampled (temperature > 0) requests
//   POST /apply-template  {"messages":[{role,content,...}],
//                          "tools":[...],"tool_choice":str,
//                          "add_generation_prompt":bool,
//                          "enable_thinking":bool,
//                          "chat_template_kwargs":{"enable_thinking":bool},
//                          "reasoning_effort":"none"|"off" (no thinking)}
//                      -> {"prompt":str,"thinking_open":bool}
//                         thinking_open: the prompt ends inside a <think>
//                         block; absent when the template has none
//   POST /parse-chat      the /apply-template body plus {"content":str},
//                         the text the model generated for that prompt
//                      -> {"message":{role,content,reasoning_content?,tool_calls?}}
//
// Semantics match llama-server's exactly (tokenize_mixed /
// tokens_to_str / oaicompat messages through common_chat_templates_apply)
// so the door's --tokenize-url/--detokenize-url/--template-url contract
// is unchanged.
//
// Build: make ls-tokenizer LLAMA_SRC=<llama.cpp> LLAMA_BUILD=<build-ls>

#include "llama.h"
#include "common.h"
#include "chat.h"
#include "json.h"

#include "httplib.h"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <stdexcept>
#include <string>
#include <type_traits>

static void fatal(const char * msg) {
    fprintf(stderr, "ls-tokenizer: %s\n", msg);
    exit(1);
}

static std::string err_json(const std::string & what) {
    common_json e = common_json::object();
    e["error"] = what;
    return e.dump();
}

// One reading of a chat request for both /apply-template and /parse-chat:
// the parser that splits a reply must come from the prompt that produced it.
static common_chat_templates_inputs chat_inputs(const common_json & body) {
    common_chat_templates_inputs inputs;
    if (body.contains("messages"))
        inputs.messages = common_chat_msgs_parse_oaicompat(body.at("messages"));
    inputs.add_generation_prompt = body.value("add_generation_prompt", true);
    inputs.enable_thinking = body.value("enable_thinking", true);
    // The door forwards OpenAI-style chat_template_kwargs as the client sent
    // them; that spelling wins, as in llama-server.
    if (body.contains("chat_template_kwargs") && !body.at("chat_template_kwargs").is_null()) {
        const common_json & kwargs = body.at("chat_template_kwargs");
        if (!kwargs.is_object())
            throw std::invalid_argument("chat_template_kwargs must be an object");
        if (kwargs.contains("enable_thinking")) {
            const common_json & v = kwargs.at("enable_thinking");
            if (!v.is_boolean())
                throw std::invalid_argument("chat_template_kwargs.enable_thinking must be true or false");
            inputs.enable_thinking = v.get<bool>();
        }
    }
    // As in llama-server. Other levels are the template's own and are not passed on yet.
    if (body.contains("reasoning_effort") && body.at("reasoning_effort").is_string()) {
        const std::string effort = body.at("reasoning_effort").get<std::string>();
        if (effort == "none" || effort == "off") inputs.enable_thinking = false;
    }
    // llama-server's default. Without it the parser leaves the thinking in the answer.
    inputs.reasoning_format = COMMON_REASONING_FORMAT_DEEPSEEK;
    // OpenAI's default. Without it the parser drops every call after the first.
    inputs.parallel_tool_calls = true;
    if (body.contains("tools"))
        inputs.tools = common_chat_tools_parse_oaicompat(body.at("tools"));
    if (body.contains("tool_choice")) {
        const auto & choice = body.at("tool_choice");
        inputs.tool_choice = [&](auto parse) {
            if constexpr (std::is_invocable_v<decltype(parse), decltype(choice), decltype(inputs.tools) &>)
                return parse(choice, inputs.tools);
            else
                return parse(choice.get<std::string>());
        }(common_chat_tool_choice_parse_oaicompat);
    }
    inputs.use_jinja = true;
    return inputs;
}

static std::string tool_call_id() {
    static const char alnum[] =
        "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz";
    static thread_local std::mt19937 rng{std::random_device{}()};
    std::string id = "call_";
    for (int i = 0; i < 24; i++) id += alnum[rng() % (sizeof alnum - 1)];
    return id;
}

// llama-server's tokenize_mixed: a string prompt is one segment; an array
// mixes strings (tokenized, add_special on the first only) and raw ids.
static llama_tokens tokenize_mixed(const llama_vocab * vocab,
                                   const common_json & prompt,
                                   bool add_special, bool parse_special) {
    llama_tokens out;
    if (prompt.is_array()) {
        bool first = true;
        for (size_t i = 0; i < prompt.size(); i++) {
            const common_json & p = prompt.at(i);
            if (p.is_string()) {
                const llama_tokens t = common_tokenize(
                    vocab, p.get<std::string>(),
                    first && add_special, parse_special);
                first = false;
                out.insert(out.end(), t.begin(), t.end());
            } else {
                first = false;
                out.push_back((llama_token) p.get<int32_t>());
            }
        }
    } else {
        out = common_tokenize(vocab, prompt.get<std::string>(),
                              add_special, parse_special);
    }
    return out;
}

int main(int argc, char ** argv) {
    std::string model_path;
    std::string host = "127.0.0.1";
    int port = 0;

    for (int i = 1; i < argc; i++) {
        std::string a = argv[i];
        auto need = [&](const char * k) -> const char * {
            if (i + 1 >= argc) fatal(k);
            return argv[++i];
        };
        if      (a == "--model") model_path = need("--model");
        else if (a == "--port")  port = atoi(need("--port"));
        else if (a == "--host")  host = need("--host");
        else fatal("unknown arg");
    }
    if (model_path.empty() || port <= 0)
        fatal("usage: ls-tokenizer --model MODEL.gguf --port PORT [--host 127.0.0.1]");

    llama_backend_init();
    auto mparams = llama_model_default_params();
    mparams.vocab_only = true;   // vocabulary + metadata only; no weights
    llama_model * model = llama_model_load_from_file(model_path.c_str(), mparams);
    if (!model) fatal("model load failed (vocab_only)");
    const llama_vocab * vocab = llama_model_get_vocab(model);

    auto tmpls = common_chat_templates_init(model, "");
    if (!tmpls)
        fprintf(stderr, "ls-tokenizer: no chat template in model; "
                        "/apply-template will answer 503\n");
    fprintf(stderr, "ls-tokenizer: model=%s n_vocab=%d listen=%s:%d\n",
            model_path.c_str(), (int) llama_vocab_n_tokens(vocab),
            host.c_str(), port);

    httplib::Server svr;
    // The vendored httplib listener defaults to SO_REUSEPORT on Linux, which
    // does not mark closed sockets' TIME_WAIT as rebindable: a restart then
    // hits EADDRINUSE on this port for ~60s (e.g. the admission probe's
    // tokenizer holding it when the real launch binds). SO_REUSEADDR marks
    // them rebindable and, unlike REUSEPORT, still refuses a second live
    // listener.
    svr.set_socket_options([](socket_t sock) {
        int on = 1;
        setsockopt(sock, SOL_SOCKET, SO_REUSEADDR, &on, sizeof(on));
    });
    // one worker thread is enough — handlers are microseconds of CPU; the
    // pool exists so a slow third-party probe can't wedge the door's
    // detokenize stream
    svr.new_task_queue = [] { return new httplib::ThreadPool(4); };
    svr.set_keep_alive_max_count(0);      // 0 = unlimited reqs/connection
    svr.set_keep_alive_timeout(600);      // s; outlive decode pauses
    svr.set_tcp_nodelay(true);            // per-token RTT matters

    svr.Get("/health", [](const httplib::Request &, httplib::Response & res) {
        res.set_content("{\"status\":\"ok\"}", "application/json");
    });

    common_json vocab_info = common_json::object();
    vocab_info["n_vocab"] = llama_vocab_n_tokens(vocab);
    vocab_info["eog"] = common_json::array();
    for (llama_token t = 0; t < llama_vocab_n_tokens(vocab); t++)
        if (llama_vocab_is_eog(vocab, t)) vocab_info["eog"].push_back(t);
    const std::string vocab_body = vocab_info.dump();
    svr.Get("/vocab", [&](const httplib::Request &, httplib::Response & res) {
        res.set_content(vocab_body, "application/json");
    });

    svr.Post("/tokenize", [&](const httplib::Request & req, httplib::Response & res) {
        try {
            const common_json body = common_json::parse(req.body);
            common_json tokens_response = common_json::array();
            if (body.contains("content")) {
                const bool add_special   = body.value("add_special", false);
                const bool parse_special = body.value("parse_special", true);
                const llama_tokens tokens = tokenize_mixed(
                    vocab, body.at("content"), add_special, parse_special);
                for (const auto t : tokens)
                    tokens_response.push_back((int32_t) t);
            }
            common_json outj = common_json::object();
            outj["tokens"] = tokens_response;
            res.set_content(outj.dump(), "application/json");
        } catch (const std::exception & e) {
            res.status = 400;
            res.set_content(err_json(e.what()), "application/json");
        }
    });

    svr.Post("/detokenize", [&](const httplib::Request & req, httplib::Response & res) {
        try {
            const common_json body = common_json::parse(req.body);
            std::string content;
            if (body.contains("tokens")) {
                const common_json & arr = body.at("tokens");
                for (size_t i = 0; i < arr.size(); i++)
                    content += common_token_to_piece(
                        vocab, (llama_token) arr.at(i).get<int32_t>());
            }
            common_json outj = common_json::object();
            outj["content"] = content;
            // A token limit can split a UTF-8 scalar. The door buffers a trailing U+FFFD.
            res.set_content(outj.dump_safe(), "application/json");
        } catch (const std::exception & e) {
            res.status = 400;
            res.set_content(err_json(e.what()), "application/json");
        }
    });

    svr.Post("/apply-template", [&](const httplib::Request & req, httplib::Response & res) {
        if (!tmpls) {
            res.status = 503;
            res.set_content(err_json("model has no chat template"),
                            "application/json");
            return;
        }
        try {
            const common_json body = common_json::parse(req.body);
            const common_chat_params params =
                common_chat_templates_apply(tmpls.get(), chat_inputs(body));
            common_json outj = common_json::object();
            outj["prompt"] = params.prompt.str();
            if (string_strip(params.thinking_start_tag) == "<think>") {
                const std::string tail = string_strip(params.generation_prompt);
                const std::string open = "<think>";
                outj["thinking_open"] = tail.size() >= open.size() &&
                    tail.compare(tail.size() - open.size(), open.size(), open) == 0;
            }
            res.set_content(outj.dump(), "application/json");
        } catch (const std::exception & e) {
            res.status = 400;
            res.set_content(err_json(e.what()), "application/json");
        }
    });

    // The reply half of a tools request: the door generates raw text, and the
    // template that rendered the tools is the one that can split calls out.
    // A reply that does not parse answers 400 and the door returns it as text.
    svr.Post("/parse-chat", [&](const httplib::Request & req, httplib::Response & res) {
        if (!tmpls) {
            res.status = 503;
            res.set_content(err_json("model has no chat template"),
                            "application/json");
            return;
        }
        try {
            const common_json body = common_json::parse(req.body);
            common_chat_session session(tmpls.get(), vocab, chat_inputs(body));
            // Tokenized, because some parsers (Qwen4's, not Qwen3's) match <tool_call>
            // as a token: in a plain string they find none and return it all as content.
            common_chat_msg msg = session.finish(
                common_chat_input_tokenize(vocab, body.at("content").get<std::string>()));
            for (auto & call : msg.tool_calls)
                if (call.id.empty()) call.id = tool_call_id();
            common_json message = msg.to_json_oaicompat();
            // a streamed delta needs each call's position; a buffered message ignores it
            if (message.contains("tool_calls"))
                for (size_t i = 0; i < message["tool_calls"].size(); i++)
                    message["tool_calls"][i]["index"] = (int32_t) i;
            common_json outj = common_json::object();
            outj["message"] = message;
            res.set_content(outj.dump_safe(), "application/json");
        } catch (const std::exception & e) {
            res.status = 400;
            res.set_content(err_json(e.what()), "application/json");
        }
    });

    if (!svr.listen(host, port)) fatal("listen failed");
    return 0;
}
