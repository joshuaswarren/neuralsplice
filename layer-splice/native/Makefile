CC      ?= cc
CXX     ?= c++
CFLAGS  ?= -O2 -Wall -Wextra -std=c11
CXXFLAGS ?= -O2 -Wall -Wextra -std=c++17
AR      ?= ar
PYTHON  ?= python3

# Point LLAMA_BUILD at a build with llama_ls_set_layer_range for partial cuts.
LLAMA_SRC   ?= $(HOME)/src/llama.cpp
LLAMA_BUILD ?= $(LLAMA_SRC)/build-ls

# Probe the header each worker actually includes: Ollama vendors a separate
# llama.cpp, and legacy partial-decode builds lack the split/width queries.
llama_flags = $(shell grep -q llama_ls_set_layer_range $(1)/include/llama.h && echo -DHAVE_LLAMA_LS; \
                      grep -q llama_ls_arch_split_support $(1)/include/llama.h && echo -DHAVE_LLAMA_LS_ARCH; \
                      grep -q llama_state_seq_get_data $(1)/include/llama.h && echo -DHAVE_LLAMA_STATE_SEQ; \
                      grep -q n_rs_seq $(1)/include/llama.h && echo -DHAVE_LLAMA_RS_SEQ; \
                      grep -q n_outputs_max_per_seq $(1)/include/llama.h && \
                      grep -q llama_get_sampled_candidates_count_ith $(1)/include/llama.h && echo -DHAVE_LLAMA_TOP2; \
                      grep -q ple_prewarm $(1)/include/llama.h && echo -DHAVE_LLAMA_PLE_PREWARM; \
                      grep -q llama_moe_prefetch_active $(1)/include/llama.h && echo -DHAVE_LLAMA_CHONK)

all: liblsp1.a liblsp1.so lsp1_echo

libreflex.so: splice-core/src/reflex_strategy.zig splice-core/src/splm.zig
	zig build-lib --name reflex -OReleaseFast -dynamic -lc -mcpu=baseline -femit-bin=$@ $<

liblsp1.a: lsp1.o
	$(AR) rcs $@ $<

# Shared object for the Python ctypes shim (layersplice/lsp1py.py) — the
# same translation unit, so the frozen ABI has exactly one implementation.
liblsp1.so: lsp1.c lsp1.h
	$(CC) $(CFLAGS) -fPIC -shared -o $@ lsp1.c

lsp1.o: lsp1.c lsp1.h
	$(CC) $(CFLAGS) -fPIC -c -o $@ $<

lsp1_echo: lsp1_echo.c lsp1.c lsp1.h
	$(CC) $(CFLAGS) -o $@ lsp1_echo.c lsp1.c

# The in-worker drafter (ls_managed.h) drives llama.cpp's own speculators, so it
# links llama-common when a shared build has it (cmake --build ... --target llama-common).
# Without it the worker builds as before and refuses --draft-spec/--draft-model.
LLAMA_COMMON := $(if $(wildcard $(LLAMA_SRC)/common/speculative.h),$(wildcard $(LLAMA_BUILD)/bin/libllama-common.so $(LLAMA_BUILD)/bin/libllama-common.dylib))
LLAMA_COMMON_FLAGS := $(if $(LLAMA_COMMON),-DHAVE_LLAMA_COMMON -I$(LLAMA_SRC)/common)
LLAMA_COMMON_LIBS := $(if $(LLAMA_COMMON),-lllama-common)

ls-worker-llamacpp: ls_worker_llamacpp.cpp cuda_verify.h draft_pick.h ls_managed.h chonk.h lsp1.o lsp1.h $(LLAMA_SRC)/include/llama.h
	$(CXX) $(CXXFLAGS) $(call llama_flags,$(LLAMA_SRC)) $(LLAMA_COMMON_FLAGS) -I$(LLAMA_SRC)/include -I$(LLAMA_SRC)/ggml/include -o $@ \
	    ls_worker_llamacpp.cpp lsp1.o \
	    -L$(LLAMA_BUILD)/bin $(LLAMA_COMMON_LIBS) -lllama -lggml -lggml-base \
	    -Wl,-rpath,$(abspath $(LLAMA_BUILD)/bin)

# Zero-patch SandRunes build: same worker source linked against SandRunes main
# (KyaniteLabs/sandrune >= 0344df2, pin 1b95ed2 added llama_ls_* + llama_oecp_*),
# which ships both inside libllama. No engine patch is applied or needed. The
# dedicated -DBUILD_SANDRUNES build adds --sandrunes-abi and exclusive --oecp-fd.
# Needs a built tree: cmake -B build-ls -DCMAKE_BUILD_TYPE=Release \
#   && cmake --build build-ls --target llama ggml-base ggml common
SANDRUNE_SRC   ?= $(HOME)/src/sandrune
SANDRUNE_BUILD ?= $(SANDRUNE_SRC)/build-ls
SANDRUNE_COMMON := $(if $(wildcard $(SANDRUNE_SRC)/common/speculative.h),$(wildcard $(SANDRUNE_BUILD)/bin/libllama-common.so $(SANDRUNE_BUILD)/bin/libllama-common.dylib))
SANDRUNE_COMMON_FLAGS := $(if $(SANDRUNE_COMMON),-DHAVE_LLAMA_COMMON -I$(SANDRUNE_SRC)/common)
SANDRUNE_COMMON_LIBS := $(if $(SANDRUNE_COMMON),-lllama-common)

ls-worker-sandrunes: ls_worker_llamacpp.cpp cuda_verify.h draft_pick.h ls_managed.h chonk.h lsp1.o lsp1.h $(SANDRUNE_SRC)/include/llama.h
	$(CXX) $(CXXFLAGS) $(call llama_flags,$(SANDRUNE_SRC)) $(SANDRUNE_COMMON_FLAGS) -DBUILD_SANDRUNES -I$(SANDRUNE_SRC)/include -I$(SANDRUNE_SRC)/ggml/include -o $@ \
	    ls_worker_llamacpp.cpp lsp1.o \
	    -L$(SANDRUNE_BUILD)/bin $(SANDRUNE_COMMON_LIBS) -lllama -lggml -lggml-base \
	    -Wl,-rpath,$(abspath $(SANDRUNE_BUILD)/bin)

# Model-free ABI validation against the actual pinned headers: assert the tree
# really ships the LS/OECP API (an older tree would silently compile the legacy
# path), then type-check the whole worker, drafter seam included. No engine
# libs, no model, no link. Validated against pin 0344df2 on 2026-12-26.
check-sandrunes-abi:
	@grep -q llama_ls_resid_width $(SANDRUNE_SRC)/include/llama.h || { echo "SandRunes too old: no llama_ls_* (need >= 1b95ed2)" >&2; exit 1; }
	@grep -q llama_oecp_uds_handle_client_fd $(SANDRUNE_SRC)/include/oecp.h || { echo "SandRunes too old: no llama_oecp_* (need >= 1b95ed2)" >&2; exit 1; }
	$(CXX) $(CXXFLAGS) $(call llama_flags,$(SANDRUNE_SRC)) -DHAVE_LLAMA_COMMON -I$(SANDRUNE_SRC)/common -DBUILD_SANDRUNES -fsyntax-only \
	    -I$(SANDRUNE_SRC)/include -I$(SANDRUNE_SRC)/ggml/include ls_worker_llamacpp.cpp
	@echo "check-sandrunes-abi: pinned-header compile OK ($(SANDRUNE_SRC))"
# Flag contract for the sandrunes-only flags. Model-free: every probe dies in
# argument validation, before any model load. Needs the linked binary.
test-sandrunes-abi: ls-worker-sandrunes ls-worker-llamacpp
	@[ "$$(./ls-worker-sandrunes --sandrunes-abi)" = "sandrunes-abi:1" ] || { echo "--sandrunes-abi must report sandrunes-abi:1" >&2; exit 1; }
	@if ./ls-worker-llamacpp --sandrunes-abi >/dev/null 2>&1; then echo "stock build must not accept --sandrunes-abi" >&2; exit 1; fi
	@./ls-worker-sandrunes --model m.gguf --session s --oecp-fd 3 3</etc/hostname && { echo "--oecp-fd must reject non-socket fds" >&2; exit 1; } || true
	@./ls-worker-sandrunes --model m.gguf --session s --oecp-fd 3 --chan-in c && { echo "--oecp-fd must reject LSP1 channels" >&2; exit 1; } || true
	@./ls-worker-sandrunes --model m.gguf --session s --oecp-fd 3 --draft-model d.gguf && { echo "--oecp-fd must reject a drafter" >&2; exit 1; } || true
	@./ls-worker-sandrunes --model m.gguf --session s --oecp-fd bogus && { echo "--oecp-fd must reject non-numeric fds" >&2; exit 1; } || true
	@echo "test-sandrunes-abi: flag contract OK"

test_cuda_verify: test_cuda_verify.cpp cuda_verify.h $(LLAMA_SRC)/include/llama.h
	$(CXX) $(CXXFLAGS) -I$(LLAMA_SRC)/include -I$(LLAMA_SRC)/ggml/include -o $@ $< \
	    -L$(LLAMA_BUILD)/bin -lllama -lggml -lggml-base \
	    -Wl,-rpath,$(abspath $(LLAMA_BUILD)/bin)

.PHONY: test-aldrise-hooks
test-aldrise-hooks: test_aldrise_hooks.cpp $(LLAMA_SRC)/src/splice-weight-cache.h \
                    $(LLAMA_SRC)/ggml/src/ggml-cuda/splice-singleton.h
	$(CXX) $(CXXFLAGS) -UNDEBUG -I$(LLAMA_SRC)/src -I$(LLAMA_SRC)/ggml/src/ggml-cuda -o test_aldrise_hooks $<
	./test_aldrise_hooks

# ls-tokenizer: vocab_only tokenizer/detokenizer/chat-template daemon —
# the /tokenize /detokenize /apply-template surface a llamacpp-route door
# needs, without a second full llama-server. Links llama-common (jinja chat
# templates + common_json) and vendored cpp-httplib (HTTP/1.1 keep-alive);
# both -L paths cover shared- and static-lib llama.cpp builds.
ls-tokenizer: ls_tokenizer.cpp
	$(CXX) $(CXXFLAGS) -I$(LLAMA_SRC)/include -I$(LLAMA_SRC)/ggml/include \
	    -I$(LLAMA_SRC)/common -I$(LLAMA_SRC)/vendor/cpp-httplib -o $@ \
	    ls_tokenizer.cpp \
	    -L$(LLAMA_BUILD)/bin -L$(LLAMA_BUILD)/common \
	    -lllama-common -lllama -lggml \
	    -L$(LLAMA_BUILD)/vendor/cpp-httplib -lcpp-httplib \
	    -Wl,-rpath,$(abspath $(LLAMA_BUILD)/bin) -lpthread

# Strata engine source + build dir (engine/ inside the checkout; the layer-
# split seam is strata::core::Verifier::set_stage + strata-ls-porting.txt's
# strata_ls_* API for the component split). Override on the command line.
STRATA_SRC   ?= $(HOME)/src/strata/engine
STRATA_BUILD ?= $(STRATA_SRC)/build
# CUDA toolkit for the engine SDK headers/libs (cuda_runtime.h gates
# LS_STRATA_ENGINE; without it the worker builds engine-free by design).
CUDA_HOME  ?= /usr/local/cuda
STRATA_CUDA_INC := $(if $(wildcard $(CUDA_HOME)/include/cuda_runtime.h),-I$(CUDA_HOME)/include)
STRATA_CUDA_LIB := $(if $(wildcard $(CUDA_HOME)/lib64/libcudart.so),-L$(CUDA_HOME)/lib64 -Xlinker -rpath -Xlinker $(CUDA_HOME)/lib64)

# A non-default -DSTRATA_GEOMETRY build writes geometry_selected.hpp under
# <build>/strata_geometry; without it on the include path the worker compiles
# the default (flash_next) shape and refuses every other pack's geometry.
STRATA_GEO_INC := $(if $(wildcard $(abspath $(STRATA_BUILD))/strata_geometry/strata/core/geometry_selected.hpp),-I$(abspath $(STRATA_BUILD))/strata_geometry)

# The engine's public headers change member layout under its build defines
# (STRATA_WITH_LOOP on the q4_lite geometry inserts Verifier members;
# STRATA_VERIFY_MAX_T sets the window cap). Compiling the worker without the
# same -D set misreads every member after the first #ifdef block: out-of-line
# calls still run, but inline accessors like final_R_all() return garbage and
# managed rounds die on a null R_rows. Scrape the DEFINES the engine's core
# objects were built with (verify.cpp carries the fullest set every strata TU
# shares); STRATA_DEFINES overrides for hand-rolled builds.
STRATA_DEFINES ?= $(shell \
    d=$$(awk '/build CMakeFiles\/strata_engine\.dir\/src\/core\/verify\.cpp\.o:/{f=1} f&&/^  DEFINES = /{sub(/^  DEFINES = /,""); print; exit}' \
        "$(abspath $(STRATA_BUILD))/build.ninja" 2>/dev/null); \
    if [ -z "$$d" ]; then \
        d=$$(awk '/build [^ ]*src\/core\/verify\.cpp\.o:/{f=1} f&&/^  DEFINES = /{sub(/^  DEFINES = /,""); print; exit}' \
            "$(abspath $(STRATA_BUILD))/build.ninja" 2>/dev/null); \
    fi; \
    if [ -z "$$d" ]; then \
        d=$$(sed -n 's/^CXX_DEFINES = //p' \
            "$(abspath $(STRATA_BUILD))/CMakeFiles/strata_engine.dir/flags.make" 2>/dev/null | head -1); \
    fi; \
    printf '%s' "$$d")

# Engine builds ship one archive per module plus the CUDA libs they were
# configured against; link every libstrata_*.a present, else the legacy pair.
STRATA_LIBS_AUTO := -lstrata_engine $(filter-out -lstrata_engine,$(patsubst $(abspath $(STRATA_BUILD))/lib%.a,-l%,$(sort $(wildcard $(abspath $(STRATA_BUILD))/libstrata_*.a)))) -lcudart -lcublas -lcublasLt
STRATA_LIBS  ?= $(if $(wildcard $(abspath $(STRATA_BUILD))/libstrata_engine.a),$(STRATA_LIBS_AUTO),-lstrata_engine -lcudart)

# strata-ls partial-decode patch presence: -DHAVE_STRATA_LS unlocks the
# strata_ls_* calls (parts split, KV export/import, seq trims); without it the
# worker serves layer_range+embed+lm_head+argmax and dies loudly on the rest.
HAVE_STRATA_LS := $(shell grep -c strata_ls_set_parts $(STRATA_SRC)/include/strata/core/verify.hpp 2>/dev/null)

ls-worker-strata: CXXFLAGS += $(if $(filter-out 0,$(HAVE_STRATA_LS)),-DHAVE_STRATA_LS,)

ls-worker-strata: ls_worker_strata.cpp ls_strata_worker.h lsp1.o lsp1.h
	$(CXX) $(CXXFLAGS) $(STRATA_DEFINES) $(STRATA_CUDA_INC) $(STRATA_GEO_INC) -I$(STRATA_SRC)/include -o $@ \
	    ls_worker_strata.cpp lsp1.o \
	    -L$(STRATA_BUILD) $(STRATA_CUDA_LIB) $(STRATA_LIBS) \
	    -Wl,-rpath,$(abspath $(STRATA_BUILD))

# Strata Q4Lite (.strata packs + PLE-Q8/Q4 + DFlash2 Tree8 CUDA Graph worker).
# Point STRATA_Q4_BUILD at a CMake build dir containing libq4lite_gpu.a + libq4lite_core.a
# Apply the prefix and prefill patches before building both libraries (docs/standing-service.md).
# Without the SDK, compile protocol-only (--capabilities).
STRATA_Q4_BUILD ?= $(STRATA_SRC)/build-q4
STRATA_Q4_INC := -I$(STRATA_Q4_BUILD)/strata_geometry -I$(STRATA_SRC)/include -I$(STRATA_SRC)/src/q4lite -I$(STRATA_SRC)/src/ling32
STRATA_Q4_HAS_SDK := $(if $(and $(wildcard $(STRATA_Q4_BUILD)/libq4lite_gpu.a),$(wildcard $(STRATA_SRC)/src/q4lite/q4_engine.hpp)),1,)
STRATA_Q4_DEFINES := $(if $(STRATA_Q4_HAS_SDK),-DQ4LITE_BW_Q4_ENABLED=1)
STRATA_Q4_LIBS := $(if $(STRATA_Q4_HAS_SDK),-L$(STRATA_Q4_BUILD) -lq4lite_gpu -lq4lite_core -lstrata_zstd_dec $(STRATA_CUDA_LIB) -lcudart -lcublas -lcublasLt -lcuda -lpthread -ldl -Xlinker -rpath -Xlinker $(abspath $(STRATA_Q4_BUILD)))

Q4_HEADERS := ls_strata_q4_loop.h ls_q4_prefix.h ls_q4_images.h ls_q4_rejection.h
ls-worker-strata-q4: ls_worker_strata_q4.cpp $(Q4_HEADERS) ls_q4_sample_window.h lsp1.o lsp1.h $(if $(STRATA_Q4_HAS_SDK),$(STRATA_Q4_BUILD)/libq4lite_gpu.a)
	$(CXX) $(CXXFLAGS) $(STRATA_Q4_DEFINES) $(if $(STRATA_Q4_HAS_SDK),$(STRATA_CUDA_INC) $(STRATA_Q4_INC)) -o $@ \
	    ls_worker_strata_q4.cpp lsp1.o $(STRATA_Q4_LIBS)

# Engine backends implement ls_engine.h; LS_BACKEND picks the object.
# splash:  make ls-worker-splash LS_BACKEND=ls_splash.o SPLASH_SRC=/path/to/splash
# nanoattention: make ls-worker-nanoattention LS_BACKEND=ls_nano.o NANO_SRC=/path/to/nanoattention
SPLASH_SRC  ?= $(HOME)/src/splash
NANO_SRC    ?= $(HOME)/src/nanoattention
TF_SRC      ?= $(HOME)/src/TensorFold
UNAME_S     := $(shell uname -s)
# nanoattention's Metal bridge (metal.m/image.m, inside libnano_ls.a)
ifeq ($(UNAME_S),Darwin)
NANO_LIBS   := -framework Foundation -framework Metal -framework CoreGraphics -framework ImageIO -framework Accelerate
else
NANO_LIBS   :=
endif
NANO_LS_LIB := $(NANO_SRC)/zig-out/lib/libnano_ls.a
TF_LS_LIB   := $(TF_SRC)/zig-out/lib/libtf_ls.a
# TensorFold's Metal bridge (inside libtf_ls.a)
ifeq ($(UNAME_S),Darwin)
TF_LIBS     := -framework Foundation -framework Metal -framework IOSurface -lobjc
else
TF_LIBS     :=
endif

ls_splash.o: backends/ls_splash.cpp backends/splash_module.hpp ls_engine.h lsp1.h
	$(CXX) $(CXXFLAGS) -I$(SPLASH_SRC) -c -o $@ $<

ls_nano.o: backends/ls_nano.zig ls_engine.h
	zig build-obj -O ReleaseFast -I. -lc -femit-bin=$@ $<

# omarchy-ane: ls_engine backend driving compiled .anec layer blocks
# through a resident ane-session helper (LOADIDX/LINK/CALL). The worker
# needs no libane/DRM link -- the session binary owns the accel fd; the
# model dir's ls_ane.model names the session_bin path on the run host.
ls_ane.o: backends/ls_ane.c ls_engine.h lsp1.h
	$(CC) $(CFLAGS) -c -o $@ $<
ls_tensorfold.o: backends/ls_tensorfold.zig ls_engine.h
	zig build-obj -O ReleaseFast -I. -lc -femit-bin=$@ $<

LS_BACKEND_LIBS ?= -lpthread

ls_worker_generic.o: ls_worker_generic.c lsp1.h ls_engine.h
	$(CC) $(CFLAGS) -c -o $@ $<

# link with $(CXX): pulls libstdc++ when the backend needs it (splash),
# harmless for C/Zig backends.
ls-worker-generic: ls_worker_generic.o $(LS_BACKEND) lsp1.o ls_engine.h
	$(CXX) $(CXXFLAGS) -o $@ ls_worker_generic.o $(LS_BACKEND) lsp1.o \
	    $(LS_BACKEND_LIBS)

# Convention for standalone C backends in the contributor seam.
ls-worker-%: backends/ls_%.c ls_worker_generic.o lsp1.o ls_engine.h
	$(CC) $(CFLAGS) -I. -o $@ $< ls_worker_generic.o lsp1.o -lpthread $(LS_BACKEND_LIBS)

ls-worker-splash: ls_worker_generic.o ls_splash.o lsp1.o ls_engine.h
	$(CXX) $(CXXFLAGS) -o $@ ls_worker_generic.o ls_splash.o lsp1.o -lpthread

# NANO_SRC must hold a ReleaseFast build (zig build nano-ls -Doptimize=ReleaseFast):
# a Debug library carries UBSan handlers this link does not provide.
ls-worker-nanoattention: $(NANO_LS_LIB) ls_worker_generic.o ls_nano.o lsp1.o ls_engine.h
	zig c++ $(CXXFLAGS) -o $@ ls_worker_generic.o ls_nano.o lsp1.o \
	    $(NANO_LS_LIB) $(NANO_LIBS) -lpthread

# Backend state-machine tests against a fake device. Needs zig, so it stays
# out of `test`, which hosts without a Zig toolchain must keep running.
test-nano:
	zig test -lc backends/test_nano.zig

ls-worker-ane: ls_worker_generic.o ls_ane.o lsp1.o ls_engine.h
	$(CXX) $(CXXFLAGS) -o $@ ls_worker_generic.o ls_ane.o lsp1.o -lpthread -lm

# Ollama pins its own llama.cpp (LLAMA_CPP_VERSION, fetched at
# `cmake -S llama/server --preset cpu` into _deps/llama_cpp-src and
# patched with llama/compat). ollama-ls-partial.patch applies to that
# materialized tree. Its build splits ggml CPU variants into
# libggml-cpu-*.so dlopened from the executable dir — the last step
# symlinks them next to the worker so ggml_backend_load_all finds them.
OLLAMA_BUILD ?= $(HOME)/src/ollama-ls/build/llama-server-cpu
OLLAMA_SRC = $(OLLAMA_BUILD)/_deps/llama_cpp-src
ls-worker-ollama: ls_worker_llamacpp.cpp cuda_verify.h draft_pick.h ls_managed.h chonk.h lsp1.o lsp1.h $(OLLAMA_SRC)/include/llama.h
	$(CXX) $(CXXFLAGS) $(call llama_flags,$(OLLAMA_SRC)) -I$(OLLAMA_SRC)/include \
	    -I$(OLLAMA_SRC)/ggml/include -o $@ \
	    ls_worker_llamacpp.cpp lsp1.o -L$(OLLAMA_BUILD)/bin -lllama -lggml -lggml-base \
	    -Wl,-rpath,$(abspath $(OLLAMA_BUILD)/bin)
	ln -sf $(OLLAMA_BUILD)/bin/libggml-*.so .

$(NANO_LS_LIB):
	@echo "libnano_ls.a missing: apply nano-ls-partial.patch to $(NANO_SRC) and run 'zig build nano-ls -Doptimize=ReleaseFast' there" >&2
	@echo "  git -C $(NANO_SRC) apply $(abspath nano-ls-partial.patch) && cd $(NANO_SRC) && zig build nano-ls -Doptimize=ReleaseFast" >&2
	@exit 1

ls-worker-tensorfold: $(TF_LS_LIB) ls_worker_generic.o ls_tensorfold.o lsp1.o ls_engine.h
	$(CXX) $(CXXFLAGS) -o $@ ls_worker_generic.o ls_tensorfold.o lsp1.o \
	    $(TF_LS_LIB) $(TF_LIBS) -lpthread

$(TF_LS_LIB):
	@echo "libtf_ls.a missing: apply tensorfold-ls-partial.patch to $(TF_SRC) and run 'zig build tf-ls' there" >&2
	@echo "  git -C $(TF_SRC) apply $(abspath tensorfold-ls-partial.patch) && cd $(TF_SRC) && zig build tf-ls" >&2
	@exit 1

# ls-worker-tqllm: tqLLM's Flash-Next engine behind LSP1. tqLLM is pinned
# and builds in its own tree with cmake (it needs CUDA): tqllm-ls-overlay.patch
# adds a friend line there and a target, ls-worker-tqllm, compiled from this
# directory's ls_worker_tqllm.cpp and lsp1.o with the engine objects tqserve serves.
# A private target: the default build never names tqLLM.
TQLLM_SRC    ?= $(HOME)/src/tqllm
TQLLM_COMMIT = f8cbcba857c24e71af8cd0ac4ad5905a739627f4
TQLLM_BUILD ?= $(TQLLM_SRC)/build-ls
TQLLM_WORKER = $(TQLLM_BUILD)/ls-worker-tqllm

ls-worker-tqllm: $(TQLLM_WORKER) lsp1.o
	@if [ -d $(TQLLM_SRC)/.git ] && [ "$$(git -C $(TQLLM_SRC) rev-parse HEAD)" != "$(TQLLM_COMMIT)" ]; then \
	    echo "$(TQLLM_SRC) is not at $(TQLLM_COMMIT)" >&2; exit 1; fi
	cp $(TQLLM_WORKER) $@

$(TQLLM_WORKER): lsp1.o
	@echo "ls-worker-tqllm missing: apply tqllm-ls-overlay.patch to $(TQLLM_SRC) at $(TQLLM_COMMIT) and build it there" >&2
	@echo "  git -C $(TQLLM_SRC) apply $(abspath tqllm-ls-overlay.patch)" >&2
	@echo "  cmake -S $(TQLLM_SRC) -B $(TQLLM_BUILD) -DNS_LSP1_NATIVE_DIR=$(abspath .) -DNS_LSP1_OBJ=$(abspath lsp1.o) && cmake --build $(TQLLM_BUILD) --target ls-worker-tqllm" >&2
	@exit 1

# The record loop and the session over real channels, with a stand-in engine whose
# answer depends only on the rows it was fed: a trimmed run must equal a run never trimmed.
test_tqllm_worker: test_tqllm_worker.cpp ls_tqllm_session.h ls_tqllm_worker.h lsp1.o lsp1.h
	$(CXX) $(CXXFLAGS) -pthread -o $@ $< lsp1.o

# The live gate's own logic (../tests/test_tqllm_lsp1_live.py) over a stand-in
# worker with the same command line and record loop: it runs on any host, so a
# harness bug shows up here and not in a live run.
test_tqllm_fake_worker: test_tqllm_fake_worker.cpp ls_tqllm_worker.h ls_tqllm_session.h lsp1.o lsp1.h
	$(CXX) $(CXXFLAGS) -pthread -o $@ $< lsp1.o

test_tqllm_driver: test_tqllm_fake_worker liblsp1.so
	python3 test_tqllm_driver.py ./test_tqllm_fake_worker $(abspath ../tests/test_tqllm_lsp1_live.py)

test_draft_pick: test_draft_pick.cpp draft_pick.h
	$(CXX) $(CXXFLAGS) -o $@ $<

test_reflex_price: test_reflex_price.cpp reflex_price.h
	$(CXX) $(CXXFLAGS) -o $@ $<

# Exercise the actual Chonk host cache and Vulkan split planner without a model or GPU.
.PHONY: test-chonk-cache
test-chonk-cache:
	@set -e; bin=$$(mktemp); trap 'rm -f "$$bin"' EXIT; \
	$(CXX) $(CXXFLAGS) -ffunction-sections -fdata-sections -Wl,--gc-sections \
	    -I$(LLAMA_SRC)/include -isystem $(LLAMA_SRC)/src -I$(LLAMA_SRC)/ggml/include \
	    test_chonk_cache.cpp -o "$$bin"; "$$bin"

# These two private CPU functions have no shared-library ABI. Compile their pinned definitions
# with the test, so the rollback oracle runs without a configured backend or model weights.
.PHONY: test-chonk-gdp
test-chonk-gdp:
	@set -e; bin=$$(mktemp); trap 'rm -f "$$bin"' EXIT; cpu=$(LLAMA_SRC)/ggml/src/ggml-cpu; \
	{ cat test_chonk_gdp.cpp; \
	  sed -n '/^void ggml_vec_dot_f32(/,/^}/p' "$$cpu/vec.cpp"; \
	  sed -n '/^\/\/ ggml_compute_forward_gated_delta_product$$/,/^\/\/ ggml_compute_forward_dsv4_hc_comb/p' \
	      "$$cpu/ops.cpp"; } | \
	$(CXX) $(CXXFLAGS) -I$(LLAMA_SRC)/ggml/include -isystem $(LLAMA_SRC)/ggml/src \
	    -x c++ - -o "$$bin"; "$$bin"

test_managed: test_managed.cpp ls_managed.h chonk.h lsp1.o lsp1.h
	$(CXX) $(CXXFLAGS) -o $@ $< lsp1.o

test_econ_gate: test_econ_gate.cpp econ_gate.h
	$(CXX) $(CXXFLAGS) -o $@ $<

test_merlin_head: test_merlin_head.cpp merlin_head.h
	$(CXX) $(CXXFLAGS) -o $@ $<

test_merlin_build: test_merlin_build.cpp merlin_build.h merlin_head.h
	$(CXX) $(CXXFLAGS) -o $@ $<

# Offline sketch-index builder: reads the lm_head tensor out of a GGUF via
# gguf/ggml (any quant type), emits the ~32 MB Merlin index. Needs a ggml
# build with gguf symbols (LLAMA_SRC pointing at the fork build).
merlin_build: merlin_build.cpp merlin_build.h merlin_head.h $(LLAMA_SRC)/ggml/include/gguf.h
	$(CXX) $(CXXFLAGS) -I$(LLAMA_SRC)/ggml/include -o $@ $< \
	    -L$(LLAMA_BUILD)/bin -lggml -lggml-base \
	    -Wl,-rpath,$(abspath $(LLAMA_BUILD)/bin)

test_spec_tree: test_spec_tree.cpp spec_tree.h
	$(CXX) $(CXXFLAGS) -o $@ $<

test_global_kv_tap: test_global_kv_tap.cpp ls_global_kv_tap.h
	$(CXX) $(CXXFLAGS) -o $@ $<

test_strata_worker: test_strata_worker.cpp ls_strata_worker.h lsp1.o lsp1.h
	$(CXX) $(CXXFLAGS) -o $@ test_strata_worker.cpp lsp1.o -lpthread

test_strata_q4_worker: test_strata_q4_worker.cpp $(Q4_HEADERS) lsp1.o lsp1.h
	$(CXX) $(CXXFLAGS) -o $@ test_strata_q4_worker.cpp lsp1.o -lpthread

test_q4_prefix: test_q4_prefix.cpp ls_q4_prefix.h ls_q4_images.h lsp1.h
	$(CXX) $(CXXFLAGS) -o $@ $<

test_q4_rejection: test_q4_rejection.cpp ls_q4_rejection.h
	$(CXX) $(CXXFLAGS) -o $@ $<

test: lsp1_echo test_draft_pick test_reflex_price test_managed test_econ_gate test_merlin_head test_merlin_build \
      test_strata_worker test_strata_q4_worker test_q4_prefix test_q4_rejection test_tqllm_worker test_tqllm_driver test_spec_tree test_global_kv_tap
	./test_draft_pick
	./test_reflex_price
	./test_managed
	./test_econ_gate
	./test_merlin_head
	./test_merlin_build
	./test_spec_tree
	./test_global_kv_tap
	./test_strata_worker
	./test_strata_q4_worker
	./test_q4_prefix
	./test_q4_rejection
	./test_tqllm_worker
	./lsp1_echo selftest 1000 2560
	$(MAKE) ls-worker-generic LS_BACKEND=ls_engine_stub.o
	$(PYTHON) test_generic_stub.py
	$(PYTHON) test_strata_driver.py

ls_engine_stub.o: ls_engine_stub.c ls_engine.h lsp1.h
	$(CC) $(CFLAGS) -c -o $@ $<

clean:
	rm -f lsp1.o liblsp1.a liblsp1.so libreflex.so lsp1_echo test_cuda_verify test_aldrise_hooks \
	    test_draft_pick test_reflex_price test_managed test_merlin_head test_merlin_build test_strata_worker test_strata_q4_worker test_tqllm_worker test_tqllm_fake_worker \
	    merlin_build test_q4_prefix test_q4_rejection test_global_kv_tap \
	    ls-worker-* ls_engine_stub.o ls_splash.o ls_nano.o ls_tensorfold.o

.PHONY: all test test-nano clean ls-worker-splash ls-worker-nanoattention ls-worker-tensorfold ls-worker-tqllm test_tqllm_driver ls-worker-sandrunes check-sandrunes-abi test-sandrunes-abi
