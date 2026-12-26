#include "rms_qkv.cuh"
#include "bench.hpp"

using namespace ls::rms_qkv;
using namespace ls::rms_qkv::test;

static void cuda_check(cudaError_t e) {
    if (e != cudaSuccess) throw std::runtime_error(cudaGetErrorString(e));
}

struct Stream {
    cudaStream_t stream{};
    Stream() { cuda_check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking)); }
    ~Stream() { cudaStreamDestroy(stream); }
};

struct Event {
    cudaEvent_t event{};
    Event() { cuda_check(cudaEventCreate(&event)); }
    ~Event() { cudaEventDestroy(event); }
};

template<class T>
struct Buffer {
    T *ptr{};
    explicit Buffer(std::size_t n) { cuda_check(cudaMalloc(reinterpret_cast<void **>(&ptr), n * sizeof(T))); }
    explicit Buffer(const std::vector<T> &src) : Buffer(src.size()) {
        cuda_check(cudaMemcpy(ptr, src.data(), src.size() * sizeof(T), cudaMemcpyHostToDevice));
    }
    Buffer(const Buffer &) = delete;
    ~Buffer() { cudaFree(ptr); }
    void fill(std::size_t n, int byte, cudaStream_t stream) {
        cuda_check(cudaMemsetAsync(ptr, byte, n * sizeof(T), stream));
    }
    void download(std::vector<T> &out) const {
        cuda_check(cudaMemcpy(out.data(), ptr, out.size() * sizeof(T), cudaMemcpyDeviceToHost));
    }
};

class Session {
    Stream q;
    Event begin, end;
    Buffer<std::uint16_t> input, gamma, norm;
    Buffer<QkvWord> weights, words;
    Buffer<float> weight_scales, scales, projection;

    void submit(Plan p) {
        cuda_check(dispatch_cuda(p, {reinterpret_cast<const __half *>(input.ptr),
            reinterpret_cast<const __half *>(gamma.ptr), weights.ptr, weight_scales.ptr, words.ptr, scales.ptr,
            projection.ptr, p.path == Path::staged ? reinterpret_cast<__half *>(norm.ptr) : nullptr}, q.stream));
    }
public:
    Session(const Fixture &f, Plan p) : input(f.x), gamma(f.gamma), norm(p.elements()), weights(f.weights),
        words(p.elements() / 4), weight_scales(f.weight_scales), scales(p.shape.rows * p.groups()),
        projection(p.shape.rows * p.columns()) {}

    Result read(Plan p, int byte) {
        Result out(p);
        words.fill(out.words.size(), byte, q.stream);
        scales.fill(out.scales.size(), byte, q.stream);
        projection.fill(out.projection.size(), byte, q.stream);
        if (p.path == Path::staged) norm.fill(p.elements(), byte, q.stream);
        submit(p);
        cuda_check(cudaStreamSynchronize(q.stream));
        words.download(out.words);
        scales.download(out.scales);
        projection.download(out.projection);
        return out;
    }

    double time_ns(Plan p, unsigned n) {
        cuda_check(cudaEventRecord(begin.event, q.stream));
        for (unsigned i = 0; i < n; ++i) submit(p);
        cuda_check(cudaEventRecord(end.event, q.stream));
        cuda_check(cudaEventSynchronize(end.event));
        float ms = 0;
        cuda_check(cudaEventElapsedTime(&ms, begin.event, end.event));
        return double(ms) * 1e6 / n;
    }
};

int main(int argc, char **argv) try {
    const std::string_view mode = argc > 1 ? argv[1] : "--test";
    if (mode != "--test" && mode != "--benchmark" && mode != "--baseline") return 2;
    int count = 0;
    const auto status = cudaGetDeviceCount(&count);
    if (status == cudaErrorInsufficientDriver || status == cudaErrorNoDevice || (status == cudaSuccess && !count)) {
        std::cerr << "No CUDA device; device parity and timing unmeasured\n";
        return 77;
    }
    cuda_check(status);
    cudaDeviceProp dev{};
    cuda_check(cudaGetDeviceProperties(&dev, 0));
    std::cerr << dev.name << " (sm_" << dev.major << dev.minor << ")\n";
    const Caps caps{unsigned(dev.warpSize), unsigned(dev.maxThreadsPerBlock), unsigned(dev.sharedMemPerBlock)};
    return run("cuda", mode, caps, [](const Fixture &f, Plan p) { return Session(f, p); });
} catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
}
