/* Minimal C-ABI shim over HailoRT 5.x C++ InferModel for Linux aarch64 & x86_64.
 * Compiled lazily on demand when the Python hailo_platform wheel is absent.
 */

#include <hailo/hailort.hpp>

#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <unistd.h>
#include <vector>

namespace {

void set_err(char *buf, size_t len, const char *msg) {
    if (!buf || len == 0) {
        return;
    }
    std::snprintf(buf, len, "%s", msg ? msg : "unknown error");
}

void set_status_err(char *buf, size_t len, const char *what, hailo_status status) {
    if (!buf || len == 0) {
        return;
    }
    const char *text = hailo_get_status_message(status);
    std::snprintf(buf, len, "%s: %s (%d)", what, text ? text : "status", static_cast<int>(status));
}

void *alloc_page_aligned(size_t bytes) {
    long page = sysconf(_SC_PAGESIZE);
    size_t page_size = (page > 0) ? static_cast<size_t>(page) : 4096u;
    size_t aligned = ((bytes + page_size - 1u) / page_size) * page_size;
    if (aligned == 0) {
        aligned = page_size;
    }
    void *ptr = nullptr;
    if (posix_memalign(&ptr, page_size, aligned) != 0) {
        return nullptr;
    }
    std::memset(ptr, 0, aligned);
    return ptr;
}

struct HailoShimHandle {
    void *in_buf = nullptr;
    void *out_buf = nullptr;
    size_t in_bytes = 0;
    size_t out_bytes = 0;
    uint32_t in_shape[3] = {0, 0, 0};
    uint32_t out_shape[3] = {0, 0, 0};
    bool poisoned = false;

    std::unique_ptr<hailort::VDevice> vdevice;
    std::shared_ptr<hailort::InferModel> model;
    hailort::ConfiguredInferModel configured;
    hailort::ConfiguredInferModel::Bindings bindings;

    ~HailoShimHandle() {
        /* Release HailoRT objects before freeing DMA-aligned host buffers. */
        bindings = hailort::ConfiguredInferModel::Bindings();
        configured = hailort::ConfiguredInferModel();
        model.reset();
        vdevice.reset();
        std::free(in_buf);
        std::free(out_buf);
    }
};

} /* namespace */

extern "C" {

int ns_hailo_version(uint32_t *major, uint32_t *minor, uint32_t *revision) {
    hailo_version_t ver{};
    hailo_status status = hailo_get_library_version(&ver);
    if (status != HAILO_SUCCESS) {
        return static_cast<int>(status);
    }
    if (major) *major = ver.major;
    if (minor) *minor = ver.minor;
    if (revision) *revision = ver.revision;
    return 0;
}

int ns_hailo_scan_usb(char *out_buf, size_t buf_len, size_t *out_count) {
    if (out_count) *out_count = 0;
    if (out_buf && buf_len > 0) out_buf[0] = '\0';

    auto scanned = hailort::Device::scan();
    if (!scanned) {
        return static_cast<int>(scanned.status());
    }
    size_t written = 0;
    size_t count = 0;
    for (const auto &dev_id : scanned.value()) {
        if (dev_id.rfind("usb/", 0) != 0) {
            continue;
        }
        count++;
        if (out_buf && buf_len > 0) {
            int n = std::snprintf(
                out_buf + written,
                (written < buf_len) ? (buf_len - written) : 0,
                "%s%s",
                (written > 0) ? "\n" : "",
                dev_id.c_str()
            );
            if (n > 0) {
                written += static_cast<size_t>(n);
                if (written >= buf_len) {
                    written = buf_len - 1;
                }
            }
        }
    }
    if (out_count) *out_count = count;
    return 0;
}

void *ns_hailo_open(
    const char *device_id,
    const void *hef_data,
    size_t hef_size,
    uint32_t expected_width,
    char *err_buf,
    size_t err_len
) {
    if (!device_id || !device_id[0] || !hef_data || hef_size == 0) {
        set_err(err_buf, err_len, "invalid arguments to ns_hailo_open");
        return nullptr;
    }

    auto handle = std::make_unique<HailoShimHandle>();
    std::vector<std::string> ids{std::string(device_id)};
    auto vdev = hailort::VDevice::create(ids);
    if (!vdev) {
        set_status_err(err_buf, err_len, "VDevice::create", vdev.status());
        return nullptr;
    }
    handle->vdevice = std::move(vdev.value());

    hailort::MemoryView hef_view(const_cast<void *>(hef_data), hef_size);
    auto model = handle->vdevice->create_infer_model(hef_view);
    if (!model) {
        set_status_err(err_buf, err_len, "create_infer_model", model.status());
        return nullptr;
    }
    handle->model = std::move(model.value());
    handle->model->set_batch_size(1);

    if (handle->model->inputs().size() != 1 || handle->model->outputs().size() != 1) {
        set_err(err_buf, err_len, "expected exactly one input and one output");
        return nullptr;
    }

    auto inp = handle->model->input();
    auto out = handle->model->output();
    if (!inp || !out) {
        set_err(err_buf, err_len, "failed to resolve input/output streams");
        return nullptr;
    }

    auto in_shape = inp->shape();
    auto out_shape = out->shape();
    handle->in_shape[0] = in_shape.height;
    handle->in_shape[1] = in_shape.width;
    handle->in_shape[2] = in_shape.features;
    handle->out_shape[0] = out_shape.height;
    handle->out_shape[1] = out_shape.width;
    handle->out_shape[2] = out_shape.features;

    auto valid_shape = [expected_width](const hailo_3d_image_shape_t &s) {
        return s.height == 1 && s.width == 1 && s.features == expected_width;
    };
    if (!valid_shape(in_shape) || !valid_shape(out_shape)) {
        if (err_buf && err_len > 0) {
            std::snprintf(
                err_buf, err_len,
                "invalid tile stream shape: in=(%u,%u,%u) out=(%u,%u,%u)",
                in_shape.height, in_shape.width, in_shape.features,
                out_shape.height, out_shape.width, out_shape.features
            );
        }
        return nullptr;
    }

    inp->set_format_type(HAILO_FORMAT_TYPE_FLOAT32);
    out->set_format_type(HAILO_FORMAT_TYPE_FLOAT32);

    handle->in_bytes = inp->get_frame_size();
    handle->out_bytes = out->get_frame_size();
    size_t expected_bytes = static_cast<size_t>(expected_width) * sizeof(float);
    if (handle->in_bytes != expected_bytes || handle->out_bytes != expected_bytes) {
        if (err_buf && err_len > 0) {
            std::snprintf(
                err_buf, err_len,
                "unexpected float32 frame bytes: in=%zu out=%zu expected=%zu",
                handle->in_bytes, handle->out_bytes, expected_bytes
            );
        }
        return nullptr;
    }

    auto configured = handle->model->configure();
    if (!configured) {
        set_status_err(err_buf, err_len, "InferModel::configure", configured.status());
        return nullptr;
    }
    handle->configured = std::move(configured.value());

    handle->in_buf = alloc_page_aligned(handle->in_bytes);
    handle->out_buf = alloc_page_aligned(handle->out_bytes);
    if (!handle->in_buf || !handle->out_buf) {
        set_err(err_buf, err_len, "page-aligned buffer allocation failed");
        return nullptr;
    }

    auto bindings = handle->configured.create_bindings();
    if (!bindings) {
        set_status_err(err_buf, err_len, "create_bindings", bindings.status());
        return nullptr;
    }
    handle->bindings = std::move(bindings.value());

    auto b_in = handle->bindings.input();
    auto b_out = handle->bindings.output();
    if (!b_in || !b_out) {
        set_err(err_buf, err_len, "failed to resolve binding streams");
        return nullptr;
    }
    hailo_status st = b_in->set_buffer(hailort::MemoryView(handle->in_buf, handle->in_bytes));
    if (st != HAILO_SUCCESS) {
        set_status_err(err_buf, err_len, "input set_buffer", st);
        return nullptr;
    }
    st = b_out->set_buffer(hailort::MemoryView(handle->out_buf, handle->out_bytes));
    if (st != HAILO_SUCCESS) {
        set_status_err(err_buf, err_len, "output set_buffer", st);
        return nullptr;
    }

    return handle.release();
}

int ns_hailo_get_shapes(void *raw, uint32_t in_hwc[3], uint32_t out_hwc[3]) {
    if (!raw) return -1;
    auto *h = static_cast<HailoShimHandle *>(raw);
    if (in_hwc) std::memcpy(in_hwc, h->in_shape, sizeof(h->in_shape));
    if (out_hwc) std::memcpy(out_hwc, h->out_shape, sizeof(h->out_shape));
    return 0;
}

int ns_hailo_run(
    void *raw,
    const float *in_f32,
    size_t in_count,
    float *out_f32,
    size_t out_count,
    uint32_t timeout_ms,
    char *err_buf,
    size_t err_len
) {
    if (!raw || !in_f32 || !out_f32) {
        set_err(err_buf, err_len, "invalid arguments to ns_hailo_run");
        return -1;
    }
    auto *h = static_cast<HailoShimHandle *>(raw);
    if (h->poisoned) {
        set_err(err_buf, err_len, "projection used after close or failed inference");
        return -3;
    }
    if (in_count * sizeof(float) != h->in_bytes || out_count * sizeof(float) != h->out_bytes) {
        set_err(err_buf, err_len, "float32 buffer length mismatch");
        return -1;
    }

    std::memcpy(h->in_buf, in_f32, h->in_bytes);
    auto *out_words = static_cast<float *>(h->out_buf);
    for (size_t i = 0; i < out_count; ++i) {
        out_words[i] = NAN;
    }

    h->poisoned = true;
    hailo_status st = h->configured.run(h->bindings, std::chrono::milliseconds(timeout_ms));
    if (st == HAILO_TIMEOUT) {
        set_status_err(err_buf, err_len, "ConfiguredInferModel::run", st);
        return -2;
    }
    if (st != HAILO_SUCCESS) {
        set_status_err(err_buf, err_len, "ConfiguredInferModel::run", st);
        return -1;
    }

    std::memcpy(out_f32, h->out_buf, h->out_bytes);
    h->poisoned = false;
    return 0;
}

void ns_hailo_close(void *raw) {
    delete static_cast<HailoShimHandle *>(raw);
}

} /* extern "C" */
