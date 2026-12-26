// Strata's prefix visitor provides the native KV, recurrent and draft spans.
// Store them in order without changing their format (including INT8 scales).
#pragma once

#include "ls_q4_snapshot_disk.h"
#include "ls_q4_tiered_images.h"

#include <cuda_runtime.h>
#include <memory>

struct LsQ4CudaImage {
    struct Free { void operator()(uint8_t* p) const { cudaFree(p); } };
    struct FreeHost { void operator()(uint8_t* p) const { cudaFreeHost(p); } };
    std::unique_ptr<uint8_t, Free> device;
    std::unique_ptr<uint8_t, FreeHost> host;
    LsQ4SnapshotDisk disk;
    size_t size = 0;

    uint8_t* ptr() const { return device ? device.get() : host.get(); }

    bool allocate(LsQ4Tier tier, size_t bytes, const char* directory) {
        size = bytes;
        if (tier == LsQ4Tier::disk) return disk.open(directory);
        uint8_t* p = nullptr;
        const auto status = tier == LsQ4Tier::hot ? cudaMalloc(&p, bytes) : cudaMallocHost(&p, bytes);
        if (status != cudaSuccess) {
            cudaGetLastError();
            return false;
        }
        if (tier == LsQ4Tier::hot) device.reset(p);
        else host.reset(p);
        return true;
    }
};

class LsQ4SnapshotCopy {
    static constexpr size_t chunk_bytes = 4u << 20;
    cudaStream_t stream_;
    std::unique_ptr<uint8_t, LsQ4CudaImage::FreeHost> staging_;

    bool stage() {
        if (staging_) return true;
        uint8_t* p = nullptr;
        if (cudaMallocHost(&p, chunk_bytes) != cudaSuccess) {
            cudaGetLastError();
            return false;
        }
        staging_.reset(p);
        return true;
    }

    bool copy(void* dst, const void* src, size_t bytes) const {
        return cudaMemcpyAsync(dst, src, bytes, cudaMemcpyDefault, stream_) == cudaSuccess;
    }

public:
    explicit LsQ4SnapshotCopy(cudaStream_t stream) : stream_(stream) {}
    bool sync() const { return cudaStreamSynchronize(stream_) == cudaSuccess; }

    bool capture(LsQ4CudaImage& dst, size_t offset, const void* src, size_t bytes) {
        if (!dst.disk) return copy(dst.ptr() + offset, src, bytes);
        if (!stage()) return false;
        auto* p = static_cast<const uint8_t*>(src);
        for (size_t at = 0; at < bytes;) {
            const size_t len = std::min(bytes - at, chunk_bytes);
            if (!copy(staging_.get(), p + at, len) || !sync() ||
                !dst.disk.write(offset + at, staging_.get(), len)) return false;
            at += len;
        }
        return true;
    }

    bool restore(void* dst, const LsQ4CudaImage& src, size_t offset, size_t bytes) {
        if (!src.disk) return copy(dst, src.ptr() + offset, bytes);
        if (!stage()) return false;
        auto* p = static_cast<uint8_t*>(dst);
        for (size_t at = 0; at < bytes;) {
            const size_t len = std::min(bytes - at, chunk_bytes);
            if (!src.disk.read(offset + at, staging_.get(), len) ||
                !copy(p + at, staging_.get(), len) || !sync()) return false;
            at += len;
        }
        return true;
    }

    bool transfer(LsQ4CudaImage& dst, LsQ4Tier tier, const LsQ4CudaImage& src,
                  size_t bytes, const char* directory) {
        if (!dst.allocate(tier, bytes, directory)) return false;
        if (src.disk) {
            const bool restored = restore(dst.ptr(), src, 0, bytes);
            src.disk.discard_cache();
            return restored;
        }
        if (dst.disk && src.host) return dst.disk.write(0, src.host.get(), bytes) && dst.disk.finish();
        const bool copied = capture(dst, 0, src.ptr(), bytes);
        return sync() && copied && (!dst.disk || dst.disk.finish());
    }
};
