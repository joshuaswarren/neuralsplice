#include "rope_kv.cuh"
#include "bench.hpp"

using namespace ls::rope_kv;
using namespace ls::rope_kv::test;

static void check(cudaError_t error) {
    if (error != cudaSuccess) throw std::runtime_error(cudaGetErrorString(error));
}

struct Stream {
    cudaStream_t handle{};
    Stream() { check(cudaStreamCreateWithFlags(&handle, cudaStreamNonBlocking)); }
    ~Stream() { cudaStreamDestroy(handle); }
};

struct Event {
    cudaEvent_t handle{};
    Event() { check(cudaEventCreate(&handle)); }
    ~Event() { cudaEventDestroy(handle); }
};

template<class T>
struct Buffer {
    T *data{};
    explicit Buffer(std::size_t n) { check(cudaMalloc(reinterpret_cast<void **>(&data), n * sizeof(T))); }
    explicit Buffer(const std::vector<T> &src) : Buffer(src.size()) {
        check(cudaMemcpy(data, src.data(), src.size() * sizeof(T), cudaMemcpyHostToDevice));
    }
    Buffer(const Buffer &) = delete;
    ~Buffer() { cudaFree(data); }
};

class Session {
    Stream stream;
    Event start, stop;
    std::size_t size;
    Buffer<KvU16> k, v;
    Buffer<KvU32> slots;
    Buffer<KvAngle> angles;
    Buffer<KvScale> scales;
    Buffer<std::uint8_t> cache_k, cache_v;
    Buffer<KvU16> scratch;

    void submit(Plan p) {
        auto tmp = p.scratch_bytes() ? reinterpret_cast<__half *>(scratch.data) : nullptr;
        check(dispatch_cuda(p, {reinterpret_cast<const __half *>(k.data), reinterpret_cast<const __half *>(v.data),
            angles.data, slots.data, scales.data, cache_k.data, cache_v.data, tmp}, stream.handle));
    }
public:
    Session(const Fixture &fixture, Plan p) : size(p.cache_rows() * p.row_bytes()), k(fixture.k), v(fixture.v),
        slots(fixture.slots), angles(fixture.angles), scales(fixture.scales), cache_k(size), cache_v(size),
        scratch(p.scratch_bytes() / sizeof(KvU16)) {}

    Planes submit_read(Plan p) {
        check(cudaMemsetAsync(cache_k.data, Fixture::untouched, size, stream.handle));
        check(cudaMemsetAsync(cache_v.data, Fixture::untouched, size, stream.handle));
        submit(p);
        check(cudaStreamSynchronize(stream.handle));
        Planes out{std::vector<std::uint8_t>(size), std::vector<std::uint8_t>(size)};
        check(cudaMemcpy(out.k.data(), cache_k.data, size, cudaMemcpyDeviceToHost));
        check(cudaMemcpy(out.v.data(), cache_v.data, size, cudaMemcpyDeviceToHost));
        return out;
    }

    double time_ns(Plan p, int n) {
        check(cudaEventRecord(start.handle, stream.handle));
        for (int i = 0; i < n; ++i) submit(p);
        check(cudaEventRecord(stop.handle, stream.handle));
        check(cudaEventSynchronize(stop.handle));
        float ms{};
        check(cudaEventElapsedTime(&ms, start.handle, stop.handle));
        return double(ms) * 1e6 / n;
    }
};

int main(int argc, char **argv) try {
    const std::string_view arg = argc > 1 ? argv[1] : "--test";
    if (arg != "--test" && arg != "--benchmark" && arg != "--baseline") return 2;
    int count = 0;
    cudaError_t status = cudaGetDeviceCount(&count);
    if (status == cudaErrorNoDevice || status == cudaErrorInsufficientDriver || (status == cudaSuccess && !count)) {
        std::cerr << "No CUDA device available; device parity and timing unmeasured\n";
        return 77;
    }
    check(status);
    cudaDeviceProp device{};
    check(cudaGetDeviceProperties(&device, 0));
    std::cerr << device.name << " sm_" << device.major << device.minor << '\n';
    const auto caps = Caps{unsigned(device.warpSize), unsigned(device.maxThreadsPerBlock), true, false};
    if (arg != "--test") csv_header();
    return run("cuda", arg != "--test", arg == "--baseline", caps,
               [](const Fixture &fixture, Plan p) { return Session(fixture, p); });
} catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
}
