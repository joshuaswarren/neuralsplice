// Test the upstream dispatcher, not a model: only the engine callbacks are doubles.
#include "oecp.h"
#include <cstdlib>
#include <cstring>

int main(int argc, char ** argv) {
    if (argc != 2) return 1;
    oecp_capability_desc_t caps = {};
    caps.size = sizeof(caps);
    caps.abi_version = OECP_ABI_VERSION;
    caps.greedy_batched_exact_max_width = 1;
    oecp_engine_ops_t ops = {};
    ops.size = sizeof(ops);
    ops.get_capabilities_json = [](void *, char * out, size_t cap, size_t * size) {
        const char json[] = "{\"oecp_version\":\"1.0\"}";
        if (cap < sizeof(json)) return OECP_ERR_CAPACITY;
        *size = sizeof(json) - 1;
        std::memcpy(out, json, *size);
        return OECP_OK;
    };
    ops.session_open = [](void *, oecp_str_t mid, uint32_t max_ctx, uint64_t fp,
                          uint32_t flags, void **) {
        return mid.len == 0 && max_ctx == 245760 && fp == 42 && flags == 1
            ? OECP_OK : OECP_ERR_INVALID_ARG;
    };
    ops.prefill = [](void *, const uint32_t * ids, uint32_t n, uint32_t pos, uint32_t flags,
                     uint32_t * next, oecp_step_metrics_t *) {
        if (pos != 7 || n != 2 || flags != 0 || ids[0] != 11 || ids[1] != 19) return OECP_ERR_INVALID_ARG;
        *next = 23;
        return OECP_OK;
    };
    oecp_engine_t * engine = nullptr;
    if (oecp_engine_create(&caps, &ops, nullptr, &engine) != OECP_OK) return 2;
    const auto status = llama_oecp_uds_handle_client_fd(engine, std::atoi(argv[1]));
    oecp_engine_destroy(engine);
    return status == OECP_OK ? 0 : 3;
}
