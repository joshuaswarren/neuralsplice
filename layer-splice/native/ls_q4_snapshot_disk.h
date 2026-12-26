// Exact bytes in an unlinked process-private snapshot, not a durable cache.
#pragma once

#include <algorithm>
#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <fcntl.h>
#include <limits>
#include <string>
#include <unistd.h>
#include <utility>

class LsQ4SnapshotDisk {
    int fd_ = -1;

    void reset() {
        if (fd_ >= 0) ::close(std::exchange(fd_, -1));
    }

    template<class Byte, class Fn>
    bool io(size_t offset, Byte* data, size_t length, Fn call) const {
        constexpr auto max_offset = static_cast<uintmax_t>(std::numeric_limits<off_t>::max());
        constexpr auto max_io = static_cast<size_t>(std::numeric_limits<ssize_t>::max());
        if (fd_ < 0 || offset > max_offset || length > max_offset - offset) return false;
        while (length) {
            const ssize_t n = call(fd_, data, std::min(length, max_io), static_cast<off_t>(offset));
            if (n < 0 && errno == EINTR) continue;
            if (n <= 0) return false; // error or unexpected EOF/short write with no progress
            data += n;
            offset += n;
            length -= n;
        }
        return true;
    }

public:
    LsQ4SnapshotDisk() = default;
    ~LsQ4SnapshotDisk() { reset(); }
    LsQ4SnapshotDisk(const LsQ4SnapshotDisk&) = delete;
    LsQ4SnapshotDisk& operator=(const LsQ4SnapshotDisk&) = delete;
    LsQ4SnapshotDisk(LsQ4SnapshotDisk&& other) noexcept : fd_(std::exchange(other.fd_, -1)) {}
    LsQ4SnapshotDisk& operator=(LsQ4SnapshotDisk&& other) noexcept {
        if (this != &other) {
            reset();
            fd_ = std::exchange(other.fd_, -1);
        }
        return *this;
    }
    explicit operator bool() const { return fd_ >= 0; }

    bool open(const char* directory) {
        reset();
        if (!directory || !*directory) return false;
        std::string path = std::string(directory) + "/.lsq4-snapshot-XXXXXX";
#if defined(__linux__)
        fd_ = ::mkostemp(path.data(), O_CLOEXEC);
#else
        fd_ = ::mkstemp(path.data());
#endif
        if (fd_ < 0) return false;
        bool ok = ::unlink(path.c_str()) == 0;
#if !defined(__linux__)
        ok = ok && ::fcntl(fd_, F_SETFD, FD_CLOEXEC) != -1;
#endif
#if defined(F_NOCACHE)
        ok = ok && ::fcntl(fd_, F_NOCACHE, 1) != -1;
#endif
        if (!ok) reset();
        return ok;
    }
    bool write(size_t offset, const uint8_t* data, size_t length) {
        return io(offset, data, length, ::pwrite);
    }
    bool read(size_t offset, uint8_t* data, size_t length) const {
        return io(offset, data, length, ::pread);
    }
    void discard_cache() const {
#if defined(__linux__) && defined(POSIX_FADV_DONTNEED)
        // Advice for buffered I/O, not O_DIRECT.
        (void)::posix_fadvise(fd_, 0, 0, POSIX_FADV_DONTNEED);
#endif
    }
    bool finish() const {
        int rc;
        do {
#if defined(__APPLE__)
            rc = ::fsync(fd_);
#else
            rc = ::fdatasync(fd_);
#endif
        } while (rc < 0 && errno == EINTR);
        if (rc < 0) return false;
        discard_cache();
        return true;
    }
};
