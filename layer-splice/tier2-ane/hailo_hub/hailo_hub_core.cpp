#include "hailo/hailort.hpp"
#include "hailo/hailort_defaults.hpp"
#include "hailo/genai/speech2text/speech2text.hpp"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <chrono>
#include <csignal>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <memory>
#include <mutex>
#include <shared_mutex>
#include <sstream>
#include <string>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/un.h>
#include <thread>
#include <unistd.h>
#include <vector>

using namespace hailort;
using SteadyClock = std::chrono::steady_clock;

namespace {

constexpr uint8_t CMD_LIST    = 0;
constexpr uint8_t CMD_INFER   = 1;
constexpr uint8_t CMD_WHISPER = 2;
constexpr uint8_t CMD_LOAD    = 3;

constexpr uint8_t ST_OK            = 0;
constexpr uint8_t ST_BAD_REQUEST   = 1;
constexpr uint8_t ST_NOT_FOUND     = 2;
constexpr uint8_t ST_SIZE_MISMATCH = 3;
constexpr uint8_t ST_HAILO_ERROR   = 4;
constexpr uint8_t ST_UNAVAILABLE   = 5;

constexpr size_t MAX_NAME_LEN    = 256;
constexpr size_t MAX_PAYLOAD_LEN = 64u * 1024u * 1024u;
constexpr size_t MAX_POOL_CTXS   = 16;

std::atomic<bool> g_stop{false};
std::atomic<int>  g_listen_fd{-1};

void on_signal(int) {
    g_stop.store(true);
    int fd = g_listen_fd.exchange(-1);
    if (fd >= 0) ::shutdown(fd, SHUT_RDWR);
}

struct AlignedBuf {
    void*  ptr  = nullptr;
    size_t size = 0;

    AlignedBuf() = default;
    explicit AlignedBuf(size_t n) : size(n) {
        size_t page = static_cast<size_t>(::sysconf(_SC_PAGESIZE));
        if (page == 0) page = 4096;
        size_t alloc_n = std::max(page, ((n + page - 1) / page) * page);
        if (::posix_memalign(&ptr, page, alloc_n) != 0) {
            throw std::bad_alloc();
        }
        std::memset(ptr, 0, alloc_n);
    }
    ~AlignedBuf() { std::free(ptr); }
    AlignedBuf(const AlignedBuf&) = delete;
    AlignedBuf& operator=(const AlignedBuf&) = delete;
    AlignedBuf(AlignedBuf&& o) noexcept : ptr(o.ptr), size(o.size) { o.ptr = nullptr; o.size = 0; }
    AlignedBuf& operator=(AlignedBuf&& o) noexcept {
        if (this != &o) {
            std::free(ptr);
            ptr = o.ptr;
            size = o.size;
            o.ptr = nullptr;
            o.size = 0;
        }
        return *this;
    }
};

struct LatencyStats {
    static constexpr size_t CAP = 1024;
    std::mutex mtx;
    uint64_t count  = 0;
    uint64_t sum_us = 0;
    uint32_t ring[CAP]{};

    void record(uint32_t us) {
        std::lock_guard<std::mutex> lk(mtx);
        ring[count % CAP] = us;
        count++;
        sum_us += us;
    }

    void snapshot(uint64_t& out_count, double& mean_us, uint32_t& p50_us, uint32_t& p95_us) {
        std::vector<uint32_t> vals;
        {
            std::lock_guard<std::mutex> lk(mtx);
            out_count = count;
            if (count == 0) {
                mean_us = 0.0;
                p50_us = p95_us = 0;
                return;
            }
            mean_us = static_cast<double>(sum_us) / static_cast<double>(count);
            size_t n = std::min<size_t>(count, CAP);
            vals.assign(ring, ring + n);
        }
        std::sort(vals.begin(), vals.end());
        p50_us = vals[(vals.size() - 1) * 50 / 100];
        p95_us = vals[(vals.size() - 1) * 95 / 100];
    }
};

struct StreamMeta {
    std::string name;
    uint32_t h = 0, w = 0, c = 0;
    std::string format_type;
    bool is_nms = false;
    size_t frame_bytes = 0;
    float qp_zp = 0.0f;
    float qp_scale = 1.0f;
};

struct RunCtx {
    ConfiguredInferModel::Bindings bindings;
    std::vector<AlignedBuf> in_bufs;
    std::vector<AlignedBuf> out_bufs;
};

struct Slot {
    std::string name;
    std::string hef_path;
    std::string hef_sha256;
    bool mock = false;
    std::shared_ptr<InferModel> infer_model;
    ConfiguredInferModel configured;
    std::vector<StreamMeta> inputs;
    std::vector<StreamMeta> outputs;
    size_t total_in_bytes  = 0;
    size_t total_out_bytes = 0;
    std::mutex pool_mtx;
    std::vector<std::unique_ptr<RunCtx>> pool;
    LatencyStats stats;
};

std::string json_escape(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 8);
    for (unsigned char c : s) {
        switch (c) {
            case '"':  out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b";  break;
            case '\f': out += "\\f";  break;
            case '\n': out += "\\n";  break;
            case '\r': out += "\\r";  break;
            case '\t': out += "\\t";  break;
            default:
                if (c < 0x20) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", c);
                    out += buf;
                } else {
                    out.push_back(static_cast<char>(c));
                }
        }
    }
    return out;
}

const char* format_type_str(hailo_format_type_t t) {
    switch (t) {
        case HAILO_FORMAT_TYPE_UINT8:   return "UINT8";
        case HAILO_FORMAT_TYPE_UINT16:  return "UINT16";
        case HAILO_FORMAT_TYPE_FLOAT32: return "FLOAT32";
        case HAILO_FORMAT_TYPE_AUTO:    return "AUTO";
        default:                        return "UNKNOWN";
    }
}

bool parse_format_type(const std::string& s, hailo_format_type_t& out, bool& override_fmt) {
    if (s.empty() || s == "auto" || s == "AUTO") {
        override_fmt = false;
        out = HAILO_FORMAT_TYPE_AUTO;
        return true;
    }
    override_fmt = true;
    if (s == "uint8" || s == "UINT8")     { out = HAILO_FORMAT_TYPE_UINT8;   return true; }
    if (s == "uint16" || s == "UINT16")   { out = HAILO_FORMAT_TYPE_UINT16;  return true; }
    if (s == "float32" || s == "FLOAT32") { out = HAILO_FORMAT_TYPE_FLOAT32; return true; }
    return false;
}

std::string stream_meta_json(const std::vector<StreamMeta>& streams) {
    std::ostringstream os;
    os << "[";
    for (size_t i = 0; i < streams.size(); ++i) {
        if (i) os << ",";
        const auto& m = streams[i];
        os << "{\"name\":\"" << json_escape(m.name) << "\","
           << "\"shape\":[" << m.h << "," << m.w << "," << m.c << "],"
           << "\"format\":\"" << m.format_type << "\","
           << "\"is_nms\":" << (m.is_nms ? "true" : "false") << ","
           << "\"bytes\":" << m.frame_bytes << ","
           << "\"qp_zp\":" << m.qp_zp << ","
           << "\"qp_scale\":" << m.qp_scale << "}";
    }
    os << "]";
    return os.str();
}

std::string sha256_file_hex(const std::string& path) {
    static constexpr uint32_t k[64] = {
        0x428a2f98,0x71374491,0xb5c0fbcf,0xe9b5dba5,0x3956c25b,0x59f111f1,0x923f82a4,0xab1c5ed5,
        0xd807aa98,0x12835b01,0x243185be,0x550c7dc3,0x72be5d74,0x80deb1fe,0x9bdc06a7,0xc19bf174,
        0xe49b69c1,0xefbe4786,0x0fc19dc6,0x240ca1cc,0x2de92c6f,0x4a7484aa,0x5cb0a9dc,0x76f988da,
        0x983e5152,0xa831c66d,0xb00327c8,0xbf597fc7,0xc6e00bf3,0xd5a79147,0x06ca6351,0x14292967,
        0x27b70a85,0x2e1b2138,0x4d2c6dfc,0x53380d13,0x650a7354,0x766a0abb,0x81c2c92e,0x92722c85,
        0xa2bfe8a1,0xa81a664b,0xc24b8b70,0xc76c51a3,0xd192e819,0xd6990624,0xf40e3585,0x106aa070,
        0x19a4c116,0x1e376c08,0x2748774c,0x34b0bcb5,0x391c0cb3,0x4ed8aa4a,0x5b9cca4f,0x682e6ff3,
        0x748f82ee,0x78a5636f,0x84c87814,0x8cc70208,0x90befffa,0xa4506ceb,0xbef9a3f7,0xc67178f2
    };
    std::ifstream f(path, std::ios::binary);
    if (!f) return "";
    uint32_t h[8] = {
        0x6a09e667,0xbb67ae85,0x3c6ef372,0xa54ff53a,
        0x510e527f,0x9b05688c,0x1f83d9ab,0x5be0cd19
    };
    uint8_t blk[64];
    size_t blen = 0;
    uint64_t total_bits = 0;
    auto rotr = [](uint32_t x, uint32_t n) { return (x >> n) | (x << (32 - n)); };
    auto compress = [&](const uint8_t* p) {
        uint32_t w[64];
        for (int i = 0; i < 16; ++i) {
            w[i] = (uint32_t(p[i*4]) << 24) | (uint32_t(p[i*4+1]) << 16) | (uint32_t(p[i*4+2]) << 8) | uint32_t(p[i*4+3]);
        }
        for (int i = 16; i < 64; ++i) {
            uint32_t s0 = rotr(w[i-15], 7) ^ rotr(w[i-15], 18) ^ (w[i-15] >> 3);
            uint32_t s1 = rotr(w[i-2], 17) ^ rotr(w[i-2], 19) ^ (w[i-2] >> 10);
            w[i] = w[i-16] + s0 + w[i-7] + s1;
        }
        uint32_t a=h[0], b=h[1], c=h[2], d=h[3], e=h[4], f2=h[5], g=h[6], h2=h[7];
        for (int i = 0; i < 64; ++i) {
            uint32_t S1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
            uint32_t ch = (e & f2) ^ ((~e) & g);
            uint32_t t1 = h2 + S1 + ch + k[i] + w[i];
            uint32_t S0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
            uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
            uint32_t t2 = S0 + maj;
            h2 = g; g = f2; f2 = e; e = d + t1;
            d = c; c = b; b = a; a = t1 + t2;
        }
        h[0]+=a; h[1]+=b; h[2]+=c; h[3]+=d; h[4]+=e; h[5]+=f2; h[6]+=g; h[7]+=h2;
    };
    char buf[4096];
    while (f.read(buf, sizeof(buf)) || f.gcount() > 0) {
        size_t n = static_cast<size_t>(f.gcount());
        total_bits += uint64_t(n) * 8;
        size_t off = 0;
        while (off < n) {
            size_t take = std::min(64 - blen, n - off);
            std::memcpy(blk + blen, buf + off, take);
            blen += take; off += take;
            if (blen == 64) { compress(blk); blen = 0; }
        }
    }
    blk[blen++] = 0x80;
    if (blen > 56) {
        std::memset(blk + blen, 0, 64 - blen);
        compress(blk);
        blen = 0;
    }
    std::memset(blk + blen, 0, 56 - blen);
    for (int i = 0; i < 8; ++i) blk[56 + i] = static_cast<uint8_t>((total_bits >> (56 - i * 8)) & 0xff);
    compress(blk);
    std::ostringstream os;
    os << std::hex << std::setfill('0');
    for (int i = 0; i < 8; ++i) os << std::setw(8) << h[i];
    return os.str();
}

std::string slot_json(Slot& slot) {
    uint64_t cnt = 0;
    double mean_us = 0.0;
    uint32_t p50 = 0, p95 = 0;
    slot.stats.snapshot(cnt, mean_us, p50, p95);
    std::ostringstream os;
    os << std::fixed << std::setprecision(1);
    os << "{\"hef\":\"" << json_escape(slot.hef_path) << "\","
       << "\"hef_sha256\":\"" << json_escape(slot.hef_sha256) << "\","
       << "\"inputs\":" << stream_meta_json(slot.inputs) << ","
       << "\"outputs\":" << stream_meta_json(slot.outputs) << ","
       << "\"in_bytes\":" << slot.total_in_bytes << ","
       << "\"out_bytes\":" << slot.total_out_bytes << ","
       << "\"count\":" << cnt << ","
       << "\"mean_us\":" << mean_us << ","
       << "\"p50_us\":" << p50 << ","
       << "\"p95_us\":" << p95 << "}";
    return os.str();
}

bool read_exact(int fd, void* dst, size_t n) {
    uint8_t* p = static_cast<uint8_t*>(dst);
    size_t got = 0;
    while (got < n) {
        ssize_t r = ::recv(fd, p + got, n - got, 0);
        if (r < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        if (r == 0) return false;
        got += static_cast<size_t>(r);
    }
    return true;
}

bool write_exact(int fd, const void* src, size_t n) {
    const uint8_t* p = static_cast<const uint8_t*>(src);
    size_t sent = 0;
    while (sent < n) {
        ssize_t w = ::send(fd, p + sent, n - sent, MSG_NOSIGNAL);
        if (w < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        if (w == 0) return false;
        sent += static_cast<size_t>(w);
    }
    return true;
}

bool send_response(int fd, uint8_t status, uint32_t infer_us, const void* data, uint32_t len) {
    uint8_t hdr[9];
    hdr[0] = status;
    std::memcpy(hdr + 1, &len, 4);
    std::memcpy(hdr + 5, &infer_us, 4);
    if (!write_exact(fd, hdr, sizeof(hdr))) return false;
    if (len > 0 && !write_exact(fd, data, len)) return false;
    return true;
}

bool send_error(int fd, uint8_t status, const std::string& msg) {
    return send_response(fd, status, 0, msg.data(), static_cast<uint32_t>(msg.size()));
}

class HailoHub {
public:
    explicit HailoHub(bool mock) : mock_(mock), start_tp_(SteadyClock::now()) {}

    bool init_vdevice() {
        if (mock_) {
            device_id_ = "mock/usb-offline";
            return true;
        }
        auto params = HailoRTDefaults::get_vdevice_params();
        params.scheduling_algorithm = HAILO_SCHEDULING_ALGORITHM_ROUND_ROBIN;
        auto vdev_exp = VDevice::create_shared(params);
        if (!vdev_exp) {
            std::cerr << "[hailo-hub] VDevice::create_shared failed: " << vdev_exp.status() << "\n";
            return false;
        }
        vdevice_ = vdev_exp.release();
        auto ids_exp = vdevice_->get_physical_devices_ids();
        if (ids_exp && !ids_exp->empty()) {
            device_id_ = ids_exp->front();
        } else {
            device_id_ = "unknown";
        }
        std::cerr << "[hailo-hub] VDevice ready (" << device_id_ << ", ROUND_ROBIN)\n";
        return true;
    }

    bool load_whisper(const std::string& hef_path, std::string& err) {
        if (mock_) {
            std::lock_guard<std::mutex> lk(whisper_mtx_);
            whisper_hef_ = hef_path;
            whisper_loaded_ = true;
            return true;
        }
        auto t0 = SteadyClock::now();
        genai::Speech2TextParams s2t_params;
        s2t_params.set_model(hef_path);
        auto exp = genai::Speech2Text::create(vdevice_, s2t_params);
        if (!exp) {
            err = "Speech2Text::create failed status=" + std::to_string(exp.status());
            return false;
        }
        std::lock_guard<std::mutex> lk(whisper_mtx_);
        whisper_ = std::make_unique<genai::Speech2Text>(exp.release());
        whisper_hef_ = hef_path;
        whisper_loaded_ = true;
        double ms = std::chrono::duration<double, std::milli>(SteadyClock::now() - t0).count();
        std::cerr << "[hailo-hub] Loaded whisper (" << hef_path << ") in " << ms << " ms\n";
        return true;
    }

    bool load_slot(const std::string& name, const std::string& hef_path,
                   const std::string& in_fmt_str, const std::string& out_fmt_str,
                   std::string& out_json, std::string& err) {
        hailo_format_type_t in_fmt = HAILO_FORMAT_TYPE_AUTO;
        hailo_format_type_t out_fmt = HAILO_FORMAT_TYPE_AUTO;
        bool override_in = false, override_out = false;
        if (!parse_format_type(in_fmt_str, in_fmt, override_in) ||
            !parse_format_type(out_fmt_str, out_fmt, override_out)) {
            err = "Invalid format type (use auto|uint8|uint16|float32)";
            return false;
        }

        auto slot = std::make_shared<Slot>();
        slot->name = name;
        slot->hef_path = hef_path;
        slot->hef_sha256 = sha256_file_hex(hef_path);
        slot->mock = mock_;

        if (mock_) {
            StreamMeta in_m, out_m;
            in_m.name = name + "/input";
            out_m.name = name + "/output";
            if (name == "tinyclip_text") {
                in_m.h = 1; in_m.w = 77; in_m.c = 512; in_m.format_type = "FLOAT32"; in_m.frame_bytes = 77 * 512 * 4;
                out_m.h = 1; out_m.w = 77; out_m.c = 512; out_m.format_type = "FLOAT32"; out_m.frame_bytes = 77 * 512 * 4;
            } else if (name == "clip_image") {
                in_m.h = 224; in_m.w = 224; in_m.c = 3; in_m.format_type = "UINT8"; in_m.frame_bytes = 224 * 224 * 3;
                out_m.h = 1; out_m.w = 1; out_m.c = 512; out_m.format_type = "FLOAT32"; out_m.frame_bytes = 512 * 4;
            } else if (name == "yolov8s") {
                in_m.h = 640; in_m.w = 640; in_m.c = 3; in_m.format_type = "UINT8"; in_m.frame_bytes = 640 * 640 * 3;
                out_m.h = 80; out_m.w = 5; out_m.c = 100; out_m.format_type = "FLOAT32"; out_m.is_nms = true; out_m.frame_bytes = 160320;
            } else if (name == "resnet50") {
                in_m.h = 224; in_m.w = 224; in_m.c = 3; in_m.format_type = "UINT8"; in_m.frame_bytes = 224 * 224 * 3;
                out_m.h = 1; out_m.w = 1; out_m.c = 1000; out_m.format_type = "FLOAT32"; out_m.frame_bytes = 1000 * 4;
            } else {
                in_m.h = 224; in_m.w = 224; in_m.c = 3; in_m.format_type = "UINT8"; in_m.frame_bytes = 224 * 224 * 3;
                out_m.h = 1; out_m.w = 1; out_m.c = 1001; out_m.format_type = "UINT8"; out_m.frame_bytes = 1001;
            }
            slot->inputs.push_back(in_m);
            slot->outputs.push_back(out_m);
            slot->total_in_bytes = in_m.frame_bytes;
            slot->total_out_bytes = out_m.frame_bytes;
        } else {
            auto t0 = SteadyClock::now();
            auto im_exp = vdevice_->create_infer_model(hef_path);
            if (!im_exp) {
                err = "create_infer_model failed status=" + std::to_string(im_exp.status());
                return false;
            }
            auto im = im_exp.release();
            if (override_in) {
                for (const auto& sname : im->get_input_names()) {
                    auto st = im->input(sname);
                    if (st) st->set_format_type(in_fmt);
                }
            }
            if (override_out) {
                for (const auto& sname : im->get_output_names()) {
                    auto st = im->output(sname);
                    if (st && !st->is_nms()) st->set_format_type(out_fmt);
                }
            }
            auto cfg_exp = im->configure();
            if (!cfg_exp) {
                err = "configure() failed status=" + std::to_string(cfg_exp.status());
                return false;
            }
            slot->infer_model = im;
            slot->configured = cfg_exp.release();

            for (const auto& inp : im->inputs()) {
                StreamMeta m;
                m.name = inp.name();
                auto sh = inp.shape();
                m.h = sh.height; m.w = sh.width; m.c = sh.features;
                m.format_type = format_type_str(inp.format().type);
                m.is_nms = inp.is_nms();
                m.frame_bytes = inp.get_frame_size();
                auto qis = inp.get_quant_infos();
                if (!qis.empty()) { m.qp_zp = qis[0].qp_zp; m.qp_scale = qis[0].qp_scale; }
                slot->total_in_bytes += m.frame_bytes;
                slot->inputs.push_back(m);
            }
            for (const auto& out : im->outputs()) {
                StreamMeta m;
                m.name = out.name();
                auto sh = out.shape();
                m.h = sh.height; m.w = sh.width; m.c = sh.features;
                m.format_type = format_type_str(out.format().type);
                m.is_nms = out.is_nms();
                m.frame_bytes = out.get_frame_size();
                auto qis = out.get_quant_infos();
                if (!qis.empty()) { m.qp_zp = qis[0].qp_zp; m.qp_scale = qis[0].qp_scale; }
                slot->total_out_bytes += m.frame_bytes;
                slot->outputs.push_back(m);
            }
            double ms = std::chrono::duration<double, std::milli>(SteadyClock::now() - t0).count();
            std::cerr << "[hailo-hub] Loaded slot " << name << " (" << hef_path << ") in="
                      << slot->total_in_bytes << "B out=" << slot->total_out_bytes
                      << "B in " << ms << " ms\n";
        }

        out_json = slot_json(*slot);
        {
            std::unique_lock<std::shared_mutex> lk(slots_mtx_);
            slots_[name] = std::move(slot);
        }
        return true;
    }

    bool load_config_file(const std::string& path) {
        std::ifstream f(path);
        if (!f) {
            std::cerr << "[hailo-hub] Cannot open config: " << path << "\n";
            return false;
        }
        std::string line;
        int lineno = 0;
        while (std::getline(f, line)) {
            lineno++;
            auto hash = line.find('#');
            if (hash != std::string::npos) line.resize(hash);
            std::istringstream iss(line);
            std::string name, hef, in_fmt = "auto", out_fmt = "auto";
            if (!(iss >> name)) continue;
            if (!(iss >> hef)) {
                std::cerr << "[hailo-hub] Config line " << lineno << " missing hef path\n";
                return false;
            }
            iss >> in_fmt >> out_fmt;
            std::string err, j;
            if (name == "whisper") {
                if (!load_whisper(hef, err)) {
                    std::cerr << "[hailo-hub] Warning: whisper load failed: " << err << "\n";
                }
            } else {
                if (!load_slot(name, hef, in_fmt, out_fmt, j, err)) {
                    std::cerr << "[hailo-hub] Failed loading slot " << name << ": " << err << "\n";
                    return false;
                }
            }
        }
        return true;
    }

    std::string handle_list() {
        double uptime_s = std::chrono::duration<double>(SteadyClock::now() - start_tp_).count();
        std::ostringstream os;
        os << std::fixed << std::setprecision(2);
        os << "{\"device_id\":\"" << json_escape(device_id_) << "\","
           << "\"scheduler\":\"ROUND_ROBIN\","
           << "\"uptime_s\":" << uptime_s << ",";

        if (!mock_ && vdevice_) {
            auto devs = vdevice_->get_physical_devices();
            if (devs && !devs->empty()) {
                auto t = devs->front().get().get_chip_temperature();
                if (t) {
                    os << "\"temp_c\":{\"ts0\":" << t->ts0_temperature
                       << ",\"ts1\":" << t->ts1_temperature << "},";
                } else {
                    os << "\"temp_c\":null,";
                }
            } else {
                os << "\"temp_c\":null,";
            }
        } else {
            os << "\"temp_c\":{\"ts0\":40.0,\"ts1\":40.5},";
        }

        {
            uint64_t cnt = 0; double mean_us = 0.0; uint32_t p50 = 0, p95 = 0;
            whisper_stats_.snapshot(cnt, mean_us, p50, p95);
            std::lock_guard<std::mutex> lk(whisper_mtx_);
            os << "\"whisper\":{\"loaded\":" << (whisper_loaded_ ? "true" : "false")
               << ",\"hef\":\"" << json_escape(whisper_hef_) << "\""
               << ",\"count\":" << cnt
               << ",\"mean_us\":" << std::setprecision(1) << mean_us
               << ",\"p50_us\":" << p50
               << ",\"p95_us\":" << p95 << "},";
        }

        os << "\"slots\":{";
        std::shared_lock<std::shared_mutex> lk(slots_mtx_);
        bool first = true;
        for (auto& kv : slots_) {
            if (!first) os << ",";
            first = false;
            os << "\"" << json_escape(kv.first) << "\":" << slot_json(*kv.second);
        }
        os << "}}";
        return os.str();
    }

    uint8_t handle_infer(const std::string& slot_name, const std::vector<uint8_t>& in_data,
                         std::vector<uint8_t>& out_data, uint32_t& infer_us, std::string& err) {
        std::shared_ptr<Slot> slot;
        {
            std::shared_lock<std::shared_mutex> lk(slots_mtx_);
            auto it = slots_.find(slot_name);
            if (it == slots_.end()) {
                err = "unknown slot: " + slot_name;
                return ST_NOT_FOUND;
            }
            slot = it->second;
        }

        if (in_data.size() != slot->total_in_bytes) {
            err = "input size mismatch for " + slot_name + ": got " +
                  std::to_string(in_data.size()) + " expected " +
                  std::to_string(slot->total_in_bytes);
            return ST_SIZE_MISMATCH;
        }

        if (slot->mock) {
            auto t0 = SteadyClock::now();
            out_data.assign(slot->total_out_bytes, 0);
            if (slot->name == "tinyclip_text" && out_data.size() >= sizeof(float)) {
                float* out_f = reinterpret_cast<float*>(out_data.data());
                const float* in_f = reinterpret_cast<const float*>(in_data.data());
                size_t n_f = out_data.size() / sizeof(float);
                for (size_t i = 0; i < n_f; ++i) out_f[i] = in_f[i] * 0.5f + 0.01f;
            } else if (slot->name == "resnet50" && out_data.size() >= 1000 * sizeof(float)) {
                float* out_f = reinterpret_cast<float*>(out_data.data());
                out_f[281] = 0.85f; out_f[282] = 0.10f; out_f[285] = 0.05f;
            } else if (slot->name == "clip_image" && out_data.size() >= 512 * sizeof(float)) {
                float* out_f = reinterpret_cast<float*>(out_data.data());
                for (size_t i = 0; i < 512; ++i) out_f[i] = static_cast<float>((i % 7) - 3) * 0.1f;
            }
            infer_us = static_cast<uint32_t>(
                std::chrono::duration_cast<std::chrono::microseconds>(SteadyClock::now() - t0).count());
            slot->stats.record(infer_us);
            return ST_OK;
        }

        std::unique_ptr<RunCtx> ctx;
        {
            std::lock_guard<std::mutex> lk(slot->pool_mtx);
            if (!slot->pool.empty()) {
                ctx = std::move(slot->pool.back());
                slot->pool.pop_back();
            } else {
                auto b_exp = slot->configured.create_bindings();
                if (!b_exp) {
                    err = "create_bindings failed status=" + std::to_string(b_exp.status());
                    return ST_HAILO_ERROR;
                }
                ctx = std::make_unique<RunCtx>();
                ctx->bindings = b_exp.release();
                ctx->in_bufs.reserve(slot->inputs.size());
                for (const auto& m : slot->inputs) {
                    ctx->in_bufs.emplace_back(m.frame_bytes);
                    auto inp_b = ctx->bindings.input(m.name);
                    if (!inp_b) { err = "binding input failed"; return ST_HAILO_ERROR; }
                    auto st = inp_b->set_buffer(MemoryView(ctx->in_bufs.back().ptr, m.frame_bytes));
                    if (st != HAILO_SUCCESS) { err = "set_buffer(in) failed status=" + std::to_string(st); return ST_HAILO_ERROR; }
                }
                ctx->out_bufs.reserve(slot->outputs.size());
                for (const auto& m : slot->outputs) {
                    ctx->out_bufs.emplace_back(m.frame_bytes);
                    auto out_b = ctx->bindings.output(m.name);
                    if (!out_b) { err = "binding output failed"; return ST_HAILO_ERROR; }
                    auto st = out_b->set_buffer(MemoryView(ctx->out_bufs.back().ptr, m.frame_bytes));
                    if (st != HAILO_SUCCESS) { err = "set_buffer(out) failed status=" + std::to_string(st); return ST_HAILO_ERROR; }
                }
            }
        }

        size_t off = 0;
        for (auto& b : ctx->in_bufs) {
            std::memcpy(b.ptr, in_data.data() + off, b.size);
            off += b.size;
        }

        auto t0 = SteadyClock::now();
        hailo_status st = slot->configured.run(ctx->bindings, std::chrono::milliseconds(30000));
        infer_us = static_cast<uint32_t>(
            std::chrono::duration_cast<std::chrono::microseconds>(SteadyClock::now() - t0).count());

        if (st == HAILO_SUCCESS) {
            out_data.resize(slot->total_out_bytes);
            size_t out_off = 0;
            for (const auto& b : ctx->out_bufs) {
                std::memcpy(out_data.data() + out_off, b.ptr, b.size);
                out_off += b.size;
            }
            slot->stats.record(infer_us);
        } else {
            err = "ConfiguredInferModel::run failed status=" + std::to_string(st);
        }

        {
            std::lock_guard<std::mutex> lk(slot->pool_mtx);
            if (slot->pool.size() < MAX_POOL_CTXS) {
                slot->pool.push_back(std::move(ctx));
            }
        }
        return (st == HAILO_SUCCESS) ? ST_OK : ST_HAILO_ERROR;
    }

    uint8_t handle_whisper(const std::string& lang_req, const std::vector<uint8_t>& pcm_bytes,
                           std::string& text_out, uint32_t& infer_us, std::string& err) {
        if (pcm_bytes.empty() || (pcm_bytes.size() % sizeof(float)) != 0) {
            err = "whisper payload must be non-empty float32 PCM (multiple of 4 bytes)";
            return ST_BAD_REQUEST;
        }
        std::lock_guard<std::mutex> lk(whisper_mtx_);
        if (!whisper_loaded_) {
            err = "whisper model not loaded";
            return ST_UNAVAILABLE;
        }
        auto t0 = SteadyClock::now();
        if (mock_) {
            text_out = "mock transcription (" + std::to_string(pcm_bytes.size() / 4) + " samples)";
            infer_us = static_cast<uint32_t>(
                std::chrono::duration_cast<std::chrono::microseconds>(SteadyClock::now() - t0).count());
            whisper_stats_.record(infer_us);
            return ST_OK;
        }
        auto params_exp = whisper_->create_generator_params();
        if (!params_exp) {
            err = "create_generator_params failed status=" + std::to_string(params_exp.status());
            return ST_HAILO_ERROR;
        }
        auto params = params_exp.release();
        params.set_task(genai::Speech2TextTask::TRANSCRIBE);
        if (lang_req.empty()) {
            params.set_language("en");
        } else if (lang_req != "auto") {
            params.set_language(lang_req);
        }
        auto res = whisper_->generate_all_text(
            MemoryView(const_cast<uint8_t*>(pcm_bytes.data()), pcm_bytes.size()), params);
        infer_us = static_cast<uint32_t>(
            std::chrono::duration_cast<std::chrono::microseconds>(SteadyClock::now() - t0).count());
        if (!res) {
            err = "Speech2Text::generate_all_text failed status=" + std::to_string(res.status());
            return ST_HAILO_ERROR;
        }
        text_out = res.release();
        whisper_stats_.record(infer_us);
        return ST_OK;
    }

    uint8_t handle_load(const std::string& slot_name, const std::string& spec,
                        std::string& out_json, std::string& err) {
        if (slot_name.empty() || spec.empty()) {
            err = "CMD_LOAD requires non-empty slot_name and payload (<hef_path>[|<in_fmt>|<out_fmt>] or raw HEF bytes)";
            return ST_BAD_REQUEST;
        }
        std::string hef;
        std::string in_fmt = "auto";
        std::string out_fmt = "auto";
        struct TempUnlink {
            std::string path;
            ~TempUnlink() { if (!path.empty()) ::unlink(path.c_str()); }
        } staged_cleanup;
        if (spec.size() > 512 || spec.find('\0') != std::string::npos) {
            std::string safe;
            for (char c : slot_name) {
                safe.push_back((std::isalnum(static_cast<unsigned char>(c)) || c == '_' || c == '-') ? c : '_');
            }
            std::string tmpl = "/tmp/hailo-hub-slot-" + safe + "-XXXXXX.hef";
            std::vector<char> path_buf(tmpl.begin(), tmpl.end());
            path_buf.push_back('\0');
            int fd = ::mkstemps(path_buf.data(), 4);
            if (fd < 0) {
                err = "failed to create exclusive temp HEF file";
                return ST_HAILO_ERROR;
            }
            hef.assign(path_buf.data());
            staged_cleanup.path = hef;
            const char* p = spec.data();
            size_t rem = spec.size();
            while (rem > 0) {
                ssize_t w = ::write(fd, p, rem);
                if (w < 0) {
                    if (errno == EINTR) continue;
                    ::close(fd);
                    err = "failed writing raw HEF bytes to " + hef;
                    return ST_HAILO_ERROR;
                }
                p += static_cast<size_t>(w);
                rem -= static_cast<size_t>(w);
            }
            if (::close(fd) != 0) {
                err = "failed closing staged HEF file " + hef;
                return ST_HAILO_ERROR;
            }
            in_fmt = "float32";
            out_fmt = "float32";
        } else {
            std::vector<std::string> parts;
            std::stringstream ss(spec);
            std::string item;
            while (std::getline(ss, item, '|')) parts.push_back(item);
            hef = parts[0];
            if (parts.size() > 1) in_fmt = parts[1];
            if (parts.size() > 2) out_fmt = parts[2];
        }
        if (slot_name == "whisper") {
            if (!load_whisper(hef, err)) return ST_HAILO_ERROR;
            out_json = "{\"whisper\":true,\"hef\":\"" + json_escape(hef) + "\"}";
            return ST_OK;
        }
        if (!load_slot(slot_name, hef, in_fmt, out_fmt, out_json, err)) {
            return ST_HAILO_ERROR;
        }
        return ST_OK;
    }

private:
    bool mock_ = false;
    SteadyClock::time_point start_tp_;
    std::shared_ptr<VDevice> vdevice_;
    std::string device_id_;

    std::shared_mutex slots_mtx_;
    std::map<std::string, std::shared_ptr<Slot>> slots_;

    std::mutex whisper_mtx_;
    std::unique_ptr<genai::Speech2Text> whisper_;
    std::string whisper_hef_;
    bool whisper_loaded_ = false;
    LatencyStats whisper_stats_;
};

void handle_client(int cfd, HailoHub* hub) {
    struct FdGuard { int fd; ~FdGuard() { if (fd >= 0) ::close(fd); } } guard{cfd};
    std::vector<uint8_t> payload;
    std::vector<uint8_t> out_buf;

    while (!g_stop.load()) {
        uint8_t hdr[7];
        if (!read_exact(cfd, hdr, sizeof(hdr))) break;
        uint8_t  cmd = hdr[0];
        uint16_t name_len = 0;
        uint32_t payload_len = 0;
        std::memcpy(&name_len, hdr + 1, 2);
        std::memcpy(&payload_len, hdr + 3, 4);

        if (name_len > MAX_NAME_LEN || payload_len > MAX_PAYLOAD_LEN) {
            send_error(cfd, ST_BAD_REQUEST, "frame header exceeds limit");
            break;
        }

        std::string name(name_len, '\0');
        if (name_len > 0 && !read_exact(cfd, name.data(), name_len)) break;
        payload.resize(payload_len);
        if (payload_len > 0 && !read_exact(cfd, payload.data(), payload_len)) break;

        if (cmd == CMD_LIST) {
            std::string j = hub->handle_list();
            if (!send_response(cfd, ST_OK, 0, j.data(), static_cast<uint32_t>(j.size()))) break;
        } else if (cmd == CMD_INFER) {
            out_buf.clear();
            uint32_t infer_us = 0;
            std::string err;
            uint8_t st = hub->handle_infer(name, payload, out_buf, infer_us, err);
            if (st == ST_OK) {
                if (!send_response(cfd, ST_OK, infer_us, out_buf.data(), static_cast<uint32_t>(out_buf.size()))) break;
            } else {
                if (!send_error(cfd, st, err)) break;
            }
        } else if (cmd == CMD_WHISPER) {
            std::string text, err;
            uint32_t infer_us = 0;
            uint8_t st = hub->handle_whisper(name, payload, text, infer_us, err);
            if (st == ST_OK) {
                if (!send_response(cfd, ST_OK, infer_us, text.data(), static_cast<uint32_t>(text.size()))) break;
            } else {
                if (!send_error(cfd, st, err)) break;
            }
        } else if (cmd == CMD_LOAD) {
            std::string spec(reinterpret_cast<const char*>(payload.data()), payload.size());
            std::string out_j, err;
            uint8_t st = hub->handle_load(name, spec, out_j, err);
            if (st == ST_OK) {
                if (!send_response(cfd, ST_OK, 0, out_j.data(), static_cast<uint32_t>(out_j.size()))) break;
            } else {
                if (!send_error(cfd, st, err)) break;
            }
        } else {
            if (!send_error(cfd, ST_BAD_REQUEST, "unknown cmd=" + std::to_string(cmd))) break;
        }
    }
}

} // namespace

int main(int argc, char** argv) {
    std::string sock_path = "/tmp/hailo-hub.sock";
    std::string cfg_path  = "slots.conf";
    bool cfg_explicit = false;
    bool mock = false;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--sock" && i + 1 < argc) sock_path = argv[++i];
        else if (a == "--config" && i + 1 < argc) { cfg_path = argv[++i]; cfg_explicit = true; }
        else if (a == "--mock") mock = true;
        else {
            std::cerr << "Usage: hailo_hub_core [--sock PATH] [--config PATH] [--mock]\n";
            return 2;
        }
    }

    std::signal(SIGPIPE, SIG_IGN);
    std::signal(SIGINT, on_signal);
    std::signal(SIGTERM, on_signal);

    HailoHub hub(mock);
    if (!hub.init_vdevice()) return 1;
    if ((!mock || cfg_explicit) && !cfg_path.empty() && !hub.load_config_file(cfg_path)) return 1;

    ::unlink(sock_path.c_str());
    int lfd = ::socket(AF_UNIX, SOCK_STREAM, 0);
    if (lfd < 0) { std::perror("socket"); return 1; }

    sockaddr_un addr{};
    addr.sun_family = AF_UNIX;
    if (sock_path.size() >= sizeof(addr.sun_path)) {
        std::cerr << "Socket path too long: " << sock_path << "\n";
        ::close(lfd);
        return 1;
    }
    std::strncpy(addr.sun_path, sock_path.c_str(), sizeof(addr.sun_path) - 1);

    if (::bind(lfd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) < 0) {
        std::perror("bind");
        ::close(lfd);
        return 1;
    }
    ::chmod(sock_path.c_str(), 0666);
    if (::listen(lfd, 128) < 0) {
        std::perror("listen");
        ::close(lfd);
        ::unlink(sock_path.c_str());
        return 1;
    }
    g_listen_fd.store(lfd);
    std::cerr << "[hailo-hub] Listening on " << sock_path << (mock ? " (MOCK)" : "") << "\n";

    while (!g_stop.load()) {
        int cfd = ::accept(lfd, nullptr, nullptr);
        if (cfd < 0) {
            if (errno == EINTR) continue;
            if (g_stop.load()) break;
            std::perror("accept");
            continue;
        }
        std::thread(handle_client, cfd, &hub).detach();
    }

    int fd = g_listen_fd.exchange(-1);
    if (fd >= 0) ::close(fd);
    ::unlink(sock_path.c_str());
    std::cerr << "[hailo-hub] Shutdown complete\n";
    return 0;
}
