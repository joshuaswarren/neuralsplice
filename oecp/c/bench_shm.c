/* Build with `make oecp.o oecp_shm.o && cc -std=c99 -O2 bench_shm.c oecp.o oecp_shm.o -o /tmp/bench-shm`.
 * Run in a writable directory on the filesystem under test. */
#define _POSIX_C_SOURCE 200809L
#include "oecp_shm.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

static uint64_t now_ns(void) {
    struct timespec ts;
    if (clock_gettime(CLOCK_MONOTONIC, &ts) != 0) abort();
    return (uint64_t)ts.tv_sec * 1000000000u + ts.tv_nsec;
}

static void bench(size_t bytes, int rounds) {
    char path[] = "oecp-bench-XXXXXX";
    int fd = mkstemp(path);
    oecp_cxl_region_t *region;
    oecp_cxl_slot_info_t slot;
    const uint8_t *view;
    uint8_t *payload = malloc(bytes);
    uint64_t publish = 0, read_view = 0;
    if (fd < 0 || close(fd) || !payload) abort();
    if (oecp_cxl_shm_create(path, bytes, 1, true, &region) != OECP_OK || unlink(path)) abort();
    for (size_t i = 0; i < bytes; ++i) payload[i] = (uint8_t)(i * 37u + 11u);

    for (int i = 0; i <= rounds; ++i) {
        if (oecp_cxl_shm_reset(region, 1) != OECP_OK) abort();
        uint64_t start = now_ns();
        if (oecp_cxl_shm_publish(region, 1, 1, 0, 0, 0, payload, bytes, &slot) != OECP_OK) abort();
        uint64_t mid = now_ns();
        if (oecp_cxl_shm_read_view(region, 1, &slot, &view) != OECP_OK) abort();
        uint64_t end = now_ns();
        if (slot.payload_len != bytes || memcmp(view, payload, bytes)) abort();
        if (i > 0) { /* discard warmup */
            publish += mid - start;
            read_view += end - mid;
        }
    }
    printf("%zu,%d,%.1f,%.1f\n", bytes, rounds, (double)publish / rounds, (double)read_view / rounds);
    oecp_cxl_shm_close(region);
    free(payload);
}

int main(void) {
    puts("bytes,rounds,publish_ns,read_view_ns");
    bench(64, 1000);
    bench(4096, 256);
    bench(65536, 64);
    bench(1048576, 8);
    bench(8388608, 2);
    return 0;
}
