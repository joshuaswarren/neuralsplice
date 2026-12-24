/* LSP1 - LayerSplice ABI v1 SPSC shared-memory mailbox. See lsp1.h.
 *
 * Ordering contract (matches layersplice/mailbox.py and splice-core mailbox.zig):
 * seq words are 32-bit acquire/release accesses (ldar/stlr on aarch64,
 * plain mov on x86_64 TSO). The producer releases write_seq AFTER the
 * payload is fully stored; the consumer acquire-loads write_seq before
 * touching the payload, then release-stores read_seq to ack.
 *
 * Cross-process park/wake:
 *   - Linux:   FUTEX_WAIT/FUTEX_WAKE without FUTEX_PRIVATE_FLAG.
 *   - macOS:   xnu __ulock_wait/__ulock_wake with UL_COMPARE_AND_WAIT_SHARED.
 *   - Windows: CreateFileW(FILE_SHARE_READ|WRITE|DELETE) + CreateFileMappingW +
 *              MapViewOfFile + Named Auto-Reset Events
 *              (Local\lsp1-<hash16>-w / Local\lsp1-<hash16>-r) gated by
 *              Dekker .seq_cst parked-waiter counters at offsets 48/52.
 *              NEVER uses WaitOnAddress/WakeByAddressSingle (intra-process only).
 */
#if !defined(__APPLE__) && !defined(_WIN32)
#define _GNU_SOURCE
#endif
#include "lsp1.h"

#include <errno.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#ifndef CREATE_WAITABLE_TIMER_HIGH_RESOLUTION
#define CREATE_WAITABLE_TIMER_HIGH_RESOLUTION 0x00000002u
#endif
#else
#include <fcntl.h>
#ifdef __APPLE__
#include <sys/syslimits.h>
#else
#include <linux/futex.h>
#endif
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <time.h>
#include <unistd.h>
#endif

/* Seq words are plain uint32_t cells inside the shared mapping (another
 * process reads the same layout), so only the ACCESS is atomic. ISO C11
 * <stdatomic.h> on GCC/Clang; MSVC's C mode has no <stdatomic.h>, where
 * the Interlocked intrinsics supply the same acquire/seq_cst ordering.
 * The shared cells carry the same layout and alignment as their _Atomic
 * forms on every ABI this builds for (x86_64, aarch64). */
#if defined(_MSC_VER)
#include <intrin.h>
#define LSP1_LOAD_ACQ(p)      ((uint32_t)_InterlockedCompareExchange((volatile long *)(p), 0, 0))
#define LSP1_STORE_REL(p, v)  ((void)_InterlockedExchange((volatile long *)(p), (long)(v)))
#define LSP1_LOAD_SC(p)       LSP1_LOAD_ACQ(p)
#define LSP1_STORE_SC(p, v)   LSP1_STORE_REL((p), (v))
#define LSP1_FETCH_ADD_SC(p, v) ((void)_InterlockedExchangeAdd((volatile long *)(p), (long)(v)))
#define LSP1_FETCH_SUB_SC(p, v) LSP1_FETCH_ADD_SC((p), (long)(0u - (v)))
#define LSP1_LOAD64_ACQ(p)    (_InterlockedCompareExchange64((volatile __int64 *)(p), 0, 0))
#define LSP1_STORE64_REL(p, v) ((void)_InterlockedExchange64((volatile __int64 *)(p), (__int64)(v)))
#else
#include <stdatomic.h>
#define LSP1_LOAD_ACQ(p)      atomic_load_explicit((const _Atomic uint32_t *)(const void *)(p), memory_order_acquire)
#define LSP1_STORE_REL(p, v)  atomic_store_explicit((_Atomic uint32_t *)(void *)(p), (v), memory_order_release)
#define LSP1_LOAD_SC(p)       atomic_load_explicit((const _Atomic uint32_t *)(const void *)(p), memory_order_seq_cst)
#define LSP1_STORE_SC(p, v)   atomic_store_explicit((_Atomic uint32_t *)(void *)(p), (v), memory_order_seq_cst)
#define LSP1_FETCH_ADD_SC(p, v) ((void)atomic_fetch_add_explicit((_Atomic uint32_t *)(void *)(p), (v), memory_order_seq_cst))
#define LSP1_FETCH_SUB_SC(p, v) ((void)atomic_fetch_sub_explicit((_Atomic uint32_t *)(void *)(p), (v), memory_order_seq_cst))
#define LSP1_LOAD64_ACQ(p)    ((int64_t)atomic_load_explicit((const _Atomic int64_t *)(const void *)(p), memory_order_acquire))
#define LSP1_STORE64_REL(p, v) atomic_store_explicit((_Atomic int64_t *)(void *)(p), (int64_t)(v), memory_order_release)
#endif

#ifdef __APPLE__
/* macOS futex equivalent: xnu __ulock_wait/__ulock_wake with the
 * UL_COMPARE_AND_WAIT_SHARED opcode keys on the SHARED page, so it works
 * across processes on MAP_SHARED memory. The private opcode
 * (UL_COMPARE_AND_WAIT, 1) keys on the calling task's address space and
 * cannot cross-process wake (probe on M1 Ultra/Darwin 25.6: wake returns
 * -2 with a live waiter on the shared page). Declared extern:
 * sys/ulock.h is not in the public SDK. Credit: lsp1-tensorfold
 * branch - the SHARED opcode was verified there at 2.00us RTT. */
extern int __ulock_wait(uint32_t operation, void *addr, uint64_t value,
                        uint32_t timeout_us);
extern int __ulock_wake(uint32_t operation, void *addr,
                        uint64_t wake_value);
#define LSP1_UL_WAIT_SHARED 3u           /* UL_COMPARE_AND_WAIT_SHARED  */
#define LSP1_UL_WAKE_ALL    0x00000100u  /* ULF_WAKE_ALL                */
#define FUTEX_WAIT 0 /* local op selector, translated in futex_op */
#define FUTEX_WAKE 1
#endif

/* Header field offsets */
#define OFF_MAGIC     0
#define OFF_ABI       4
#define OFF_DTYPE     8
#define OFF_NDIM      12
#define OFF_CAP       16
#define OFF_NAME      24
#define OFF_W_WAITERS 48
#define OFF_R_WAITERS 52
#define OFF_PROGRESS  56
#define OFF_WSEQ      64
#define OFF_RSEQ      128
#define OFF_SHAPE     192
#define OFF_FLAGS     204

/* ABI-layout assertions (Workbook #244). The offsets above are the frozen
 * ABI v1 contract in layer-splice/ABI.md: producers and consumers are separate
 * processes, often separate toolchains, so a struct-packing or field-order
 * change here must fail the build instead of corrupting shared memory at run
 * time. LSP1_STATIC_ASSERT is single-argument static_assert under C23 and the
 * message-carrying _Static_assert under the portable C11 floor. */
LSP1_STATIC_ASSERT(LSP1_HEADER_SIZE == 4096u);
LSP1_STATIC_ASSERT(OFF_MAGIC == 0);
LSP1_STATIC_ASSERT(OFF_ABI == 4);
LSP1_STATIC_ASSERT(OFF_DTYPE == 8);
LSP1_STATIC_ASSERT(OFF_NDIM == 12);
LSP1_STATIC_ASSERT(OFF_CAP == 16);
LSP1_STATIC_ASSERT(OFF_NAME == 24);
LSP1_STATIC_ASSERT(OFF_W_WAITERS == 48);
LSP1_STATIC_ASSERT(OFF_R_WAITERS == 52);
LSP1_STATIC_ASSERT(OFF_PROGRESS == 56);
LSP1_STATIC_ASSERT(OFF_WSEQ == 64);
LSP1_STATIC_ASSERT(OFF_RSEQ == 128);
LSP1_STATIC_ASSERT(OFF_SHAPE == 192);
LSP1_STATIC_ASSERT(OFF_FLAGS == 204);
LSP1_STATIC_ASSERT(OFF_FLAGS + 4u <= LSP1_HEADER_SIZE);
LSP1_STATIC_ASSERT(sizeof(lsp1_channel *) == sizeof(void *));

struct lsp1_channel {
    uint8_t *mm;
    size_t   size;
    uint64_t capacity;
    uint32_t seen; /* consumer's last-acked write_seq */
    char     name[25];
#ifdef _WIN32
    HANDLE   map_handle;
    HANDLE   w_event;
    HANDLE   r_event;
#endif
};

static uint32_t rd32(const lsp1_channel *ch, size_t off) {
    uint32_t v;
    memcpy(&v, ch->mm + off, sizeof v);
    return v;
}

static void wr32(lsp1_channel *ch, size_t off, uint32_t v) {
    memcpy(ch->mm + off, &v, sizeof v);
}

/* Acquire/release on the seq words. C11 atomics emit ldar/stlr on
 * aarch64, plain mov on x86_64 - the userspace spin path stays correctly
 * ordered without a syscall. */
static uint32_t load_acq(const lsp1_channel *ch, size_t off) {
    return LSP1_LOAD_ACQ(ch->mm + off);
}

static void store_rel(lsp1_channel *ch, size_t off, uint32_t v) {
    LSP1_STORE_REL(ch->mm + off, v);
}

#ifdef _WIN32

static int64_t qpc_freq_cached = 0;

static int64_t win_qpc_freq(void) {
    int64_t f = LSP1_LOAD64_ACQ(&qpc_freq_cached);
    if (f <= 0) {
        LARGE_INTEGER li;
        QueryPerformanceFrequency(&li);
        f = li.QuadPart > 0 ? (int64_t) li.QuadPart : 1;
        LSP1_STORE64_REL(&qpc_freq_cached, f);
    }
    return f;
}

static uint64_t now_ns(void) {
    LARGE_INTEGER li;
    QueryPerformanceCounter(&li);
    int64_t f = win_qpc_freq();
    uint64_t q = (uint64_t) li.QuadPart;
    uint64_t uf = (uint64_t) f;
    /* Split sec + remainder to avoid 64-bit overflow on long uptimes. */
    return (q / uf) * 1000000000ull + ((q % uf) * 1000000000ull) / uf;
}

static double now_s(void) {
    return (double) now_ns() * 1e-9;
}

static void sleep_ms_hi(uint32_t ms) {
    HANDLE timer = CreateWaitableTimerExW(
        NULL, NULL, CREATE_WAITABLE_TIMER_HIGH_RESOLUTION,
        SYNCHRONIZE | TIMER_MODIFY_STATE);
    if (timer) {
        LARGE_INTEGER due;
        due.QuadPart = -((LONGLONG) ms * 10000ll);
        if (SetWaitableTimer(timer, &due, 0, NULL, NULL, FALSE)) {
            WaitForSingleObject(timer, INFINITE);
            CloseHandle(timer);
            return;
        }
        CloseHandle(timer);
    }
    Sleep(ms);
}

static bool utf8_to_wide(const char *s, wchar_t *out, int out_cap) {
    int n = MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, s, -1, out, out_cap);
    return n > 0 && n <= out_cap;
}

static bool wide_to_utf8(const wchar_t *ws, int wlen, char *out, int out_cap) {
    if (out_cap <= 0)
        return false;
    int need = WideCharToMultiByte(CP_UTF8, WC_ERR_INVALID_CHARS, ws, wlen, NULL, 0, NULL, NULL);
    if (need <= 0)
        return false;
    int total = (wlen < 0) ? need : (need + 1);
    if (total > out_cap)
        return false;
    int wrote = WideCharToMultiByte(CP_UTF8, WC_ERR_INVALID_CHARS, ws, wlen, out, out_cap, NULL, NULL);
    if (wrote <= 0)
        return false;
    if (wlen >= 0)
        out[wrote] = '\0';
    return true;
}

static bool win_get_env_utf8(const wchar_t *name, char *out, int out_cap) {
    wchar_t wval[1024];
    DWORD n = GetEnvironmentVariableW(name, wval, (DWORD) (sizeof wval / sizeof wval[0]));
    if (n == 0 || n >= (DWORD) (sizeof wval / sizeof wval[0]))
        return false;
    return wide_to_utf8(wval, (int) n, out, out_cap) && out[0] != '\0';
}

static void trim_trailing_sep(char *s) {
    size_t n = strlen(s);
    while (n > 1 && (s[n - 1] == '\\' || s[n - 1] == '/')) {
        if (n == 3 && s[1] == ':')
            break;
        s[--n] = '\0';
    }
}

/* Deterministic FNV-1a 64-bit hash matching os_compat.zig and mailbox.py:
 *   - resolve full path via GetFullPathNameW
 *   - strip leading \\?\
 *   - map / -> \
 *   - strip trailing \ (except drive root x:\)
 *   - ASCII-lowercase A..Z -> a..z */
static uint64_t hash_normalized_path64(const char *path) {
    const char *s = path;
    if (strncmp(s, "\\\\?\\", 4) == 0)
        s += 4;
    size_t len = strlen(s);
    while (len > 1 && (s[len - 1] == '/' || s[len - 1] == '\\')) {
        if (len == 3 && s[1] == ':')
            break;
        len--;
    }
    uint64_t h = 0xcbf29ce484222325ull;
    for (size_t i = 0; i < len; i++) {
        unsigned char b = (unsigned char) s[i];
        if (b == '/')
            b = '\\';
        if (b >= 'A' && b <= 'Z')
            b = (unsigned char) (b + 32);
        h ^= (uint64_t) b;
        h *= 0x100000001b3ull;
    }
    return h;
}

static uint64_t canonical_path_hash64(const char *path) {
    wchar_t win_in[1024];
    wchar_t win_full[1024];
    char utf8_full[2048];
    if (utf8_to_wide(path, win_in, 1024)) {
        DWORD n = GetFullPathNameW(win_in, 1024, win_full, NULL);
        if (n > 0 && n < 1024 && wide_to_utf8(win_full, (int) n, utf8_full, (int) sizeof utf8_full)) {
            return hash_normalized_path64(utf8_full);
        }
    }
    return hash_normalized_path64(path);
}

static bool open_win_events(lsp1_channel *ch, const char *path) {
    uint64_t h = canonical_path_hash64(path);
    char name_utf8[64];
    wchar_t name_w[64];

    snprintf(name_utf8, sizeof name_utf8, "Local\\lsp1-%016llx-w",
             (unsigned long long) h);
    if (!utf8_to_wide(name_utf8, name_w, 64))
        return false;
    ch->w_event = CreateEventW(NULL, FALSE, FALSE, name_w);
    if (!ch->w_event)
        return false;

    snprintf(name_utf8, sizeof name_utf8, "Local\\lsp1-%016llx-r",
             (unsigned long long) h);
    if (!utf8_to_wide(name_utf8, name_w, 64)) {
        CloseHandle(ch->w_event);
        ch->w_event = NULL;
        return false;
    }
    ch->r_event = CreateEventW(NULL, FALSE, FALSE, name_w);
    if (!ch->r_event) {
        CloseHandle(ch->w_event);
        ch->w_event = NULL;
        return false;
    }
    return true;
}

static DWORD win_wait_ms(double left_s) {
    if (left_s <= 0.0)
        return 0;
    double ms_f = left_s * 1000.0;
    if (ms_f >= (double) (INFINITE - 1))
        return INFINITE - 1;
    DWORD ms = (DWORD) ms_f;
    if ((double) ms < ms_f)
        ms++;
    return ms == 0 ? 1u : ms;
}

static bool spin_or_park(lsp1_channel *ch, size_t off, uint32_t still_eq,
                         double deadline) {
    uint64_t t0 = now_ns();
    while (load_acq(ch, off) == still_eq) {
        if (now_ns() - t0 > LSP1_SPIN_NS)
            break;
        YieldProcessor();
    }
    if (load_acq(ch, off) != still_eq)
        return true;

    bool is_w = (off == OFF_WSEQ);
    volatile uint32_t *seq_ptr = (volatile uint32_t *)(ch->mm + off);
    volatile uint32_t *waiters_ptr = (volatile uint32_t *)(ch->mm + (is_w ? OFF_W_WAITERS : OFF_R_WAITERS));
    HANDLE ev = is_w ? ch->w_event : ch->r_event;

    for (;;) {
        DWORD wait_ms = INFINITE;
        if (deadline >= 0.0) {
            double left = deadline - now_s();
            if (left <= 0.0)
                return load_acq(ch, off) != still_eq;
            wait_ms = win_wait_ms(left);
        }
        /* Dekker step A: announce parked waiter with seq_cst RMW. */
        LSP1_FETCH_ADD_SC(waiters_ptr, 1u);
        /* Dekker step B: re-check seq word with seq_cst load. */
        if (LSP1_LOAD_SC(seq_ptr) != still_eq) {
            LSP1_FETCH_SUB_SC(waiters_ptr, 1u);
            return true;
        }
        WaitForSingleObject(ev, wait_ms);
        LSP1_FETCH_SUB_SC(waiters_ptr, 1u);
        if (load_acq(ch, off) != still_eq)
            return true;
        if (deadline >= 0.0 && now_s() >= deadline)
            return false;
    }
}

static void publish_and_wake(lsp1_channel *ch, size_t off, uint32_t new_seq) {
    bool is_w = (off == OFF_WSEQ);
    volatile uint32_t *seq_ptr = (volatile uint32_t *)(ch->mm + off);
    volatile uint32_t *waiters_ptr = (volatile uint32_t *)(ch->mm + (is_w ? OFF_W_WAITERS : OFF_R_WAITERS));
    LSP1_STORE_SC(seq_ptr, new_seq);
    if (LSP1_LOAD_SC(waiters_ptr) != 0) {
        HANDLE ev = is_w ? ch->w_event : ch->r_event;
        if (ev)
            SetEvent(ev);
    }
}

static lsp1_channel *map_file(const char *path, const char *name,
                              uint64_t capacity, bool create) {
    lsp1_channel *ch = calloc(1, sizeof *ch);
    if (!ch)
        return NULL;
    wchar_t wpath[1024];
    if (!utf8_to_wide(path, wpath, 1024)) {
        errno = EINVAL;
        free(ch);
        return NULL;
    }
    HANDLE fh = INVALID_HANDLE_VALUE;
    if (create) {
        if (capacity > INT64_MAX - LSP1_HEADER_SIZE) {
            errno = EOVERFLOW;
            goto fail;
        }
        size_t size = (size_t) (LSP1_HEADER_SIZE + (capacity ? capacity : 1));
        fh = CreateFileW(
            wpath,
            GENERIC_READ | GENERIC_WRITE,
            FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
            NULL,
            CREATE_ALWAYS,
            FILE_ATTRIBUTE_NORMAL,
            NULL);
        if (fh == INVALID_HANDLE_VALUE) {
            errno = EIO;
            goto fail;
        }
        LARGE_INTEGER li;
        li.QuadPart = (LONGLONG) size;
        if (!SetFilePointerEx(fh, li, NULL, FILE_BEGIN) || !SetEndOfFile(fh)) {
            errno = EIO;
            goto fail;
        }
        ch->size = size;
        ch->capacity = capacity;
    } else {
        fh = CreateFileW(
            wpath,
            GENERIC_READ | GENERIC_WRITE,
            FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
            NULL,
            OPEN_EXISTING,
            FILE_ATTRIBUTE_NORMAL,
            NULL);
        if (fh == INVALID_HANDLE_VALUE) {
            DWORD err = GetLastError();
            if (err == ERROR_FILE_NOT_FOUND || err == ERROR_PATH_NOT_FOUND)
                errno = ENOENT;
            else if (err == ERROR_SHARING_VIOLATION)
                errno = EAGAIN;
            else
                errno = EIO;
            goto fail;
        }
        LARGE_INTEGER fsz;
        if (!GetFileSizeEx(fh, &fsz)) {
            errno = EIO;
            goto fail;
        }
        if (fsz.QuadPart <= (LONGLONG) LSP1_HEADER_SIZE) {
            errno = EAGAIN;
            goto fail;
        }
        ch->size = (size_t) fsz.QuadPart;
        ch->capacity = ch->size - LSP1_HEADER_SIZE;
    }

    {
        uint64_t sz64 = (uint64_t) ch->size;
        ch->map_handle = CreateFileMappingW(
            fh,
            NULL,
            PAGE_READWRITE,
            (DWORD) (sz64 >> 32),
            (DWORD) (sz64 & 0xFFFFFFFFu),
            NULL);
    }
    CloseHandle(fh);
    fh = INVALID_HANDLE_VALUE;
    if (!ch->map_handle) {
        errno = EIO;
        goto fail;
    }
    ch->mm = (uint8_t *) MapViewOfFile(ch->map_handle, FILE_MAP_ALL_ACCESS, 0, 0, ch->size);
    if (!ch->mm) {
        errno = EIO;
        goto fail;
    }
    if (!open_win_events(ch, path)) {
        errno = EIO;
        goto fail;
    }
    snprintf(ch->name, sizeof ch->name, "%s", name ? name : "");
    if (!create && load_acq(ch, OFF_MAGIC) != LSP1_MAGIC) {
        lsp1_channel_close(ch);
        errno = EAGAIN;
        return NULL;
    }
    return ch;
fail: {
    int saved = errno;
    if (fh != INVALID_HANDLE_VALUE)
        CloseHandle(fh);
    if (ch->mm)
        UnmapViewOfFile(ch->mm);
    if (ch->map_handle)
        CloseHandle(ch->map_handle);
    if (ch->w_event)
        CloseHandle(ch->w_event);
    if (ch->r_event)
        CloseHandle(ch->r_event);
    free(ch);
    errno = saved;
    return NULL;
}
}

#else /* POSIX (Linux / macOS) */

/* Wait/wake primitives. On macOS these map to shared-ulock; on Linux to
 * futex. Both take the STALE observed seq as the expected value. */
static int futex_op(volatile uint32_t *uaddr, int op, uint32_t val,
                    const struct timespec *timeout) {
#ifdef __APPLE__
    int rc;
    if (op == FUTEX_WAKE) {
        rc = __ulock_wake(LSP1_UL_WAIT_SHARED | LSP1_UL_WAKE_ALL,
                          (void *)uaddr, 0);
    } else {
        uint32_t us = 0; /* 0 = wait forever */
        if (timeout) {
            uint64_t u = (uint64_t) timeout->tv_sec * 1000000ull +
                         (uint64_t) timeout->tv_nsec / 1000ull;
            us = u > UINT32_MAX ? UINT32_MAX
                 : u == 0 ? 1u : (uint32_t) u; /* 0 = forever: clamp floor 1us */
        }
        rc = __ulock_wait(LSP1_UL_WAIT_SHARED, (void *)uaddr,
                          (uint64_t) val, us);
    }
    if (rc < 0)
        return -errno;
    return rc;
#else
    int rc = (int) syscall(SYS_futex, uaddr, op, val, timeout, NULL, 0);
    if (rc < 0) {
        if (errno == EAGAIN || errno == ETIMEDOUT)
            return -errno;
        return -errno;
    }
    return rc;
#endif
}

static double now_s(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double) ts.tv_sec + (double) ts.tv_nsec * 1e-9;
}

static uint64_t now_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t) ts.tv_sec * 1000000000ull + (uint64_t) ts.tv_nsec;
}

/* Spin up to LSP1_SPIN_NS for the seq word at `off` to differ from
 * `still_eq`; then futex-sleep on the STALE observed value until deadline
 * (deadline<0 = forever). Returns true if the word moved. */
static bool spin_or_park(lsp1_channel *ch, size_t off, uint32_t still_eq,
                         double deadline) {
    uint64_t t0 = now_ns();
    while (load_acq(ch, off) == still_eq) {
        if (now_ns() - t0 > LSP1_SPIN_NS)
            break;
    }
    if (load_acq(ch, off) != still_eq)
        return true;
    volatile uint32_t *addr = (volatile uint32_t *)(ch->mm + off);
    for (;;) {
        struct timespec ts, *tsp = NULL;
        if (deadline >= 0) {
            double left = deadline - now_s();
            if (left <= 0)
                return load_acq(ch, off) != still_eq;
            ts.tv_sec = (time_t) left;
            ts.tv_nsec = (long) ((left - (double) ts.tv_sec) * 1e9);
            tsp = &ts;
        }
        futex_op(addr, FUTEX_WAIT, still_eq, tsp);
        if (load_acq(ch, off) != still_eq)
            return true;
        if (deadline >= 0 && now_s() >= deadline)
            return false;
    }
}

static void publish_and_wake(lsp1_channel *ch, size_t off, uint32_t new_seq) {
    store_rel(ch, off, new_seq);
    futex_op((volatile uint32_t *)(ch->mm + off), FUTEX_WAKE, 1, NULL);
}

static lsp1_channel *map_file(const char *path, const char *name,
                              uint64_t capacity, bool create) {
    lsp1_channel *ch = calloc(1, sizeof *ch);
    if (!ch)
        return NULL;
    int fd = -1;
    if (create) {
        if (capacity > INT64_MAX - LSP1_HEADER_SIZE) {
            errno = EOVERFLOW;
            goto fail;
        }
        size_t size = LSP1_HEADER_SIZE + (capacity ? capacity : 1);
        fd = open(path, O_RDWR | O_CREAT | O_TRUNC, 0600);
        if (fd < 0 || ftruncate(fd, (off_t) size) < 0)
            goto fail;
        ch->size = size;
        ch->capacity = capacity;
    } else {
        fd = open(path, O_RDWR);
        if (fd < 0)
            goto fail;
        struct stat st;
        if (fstat(fd, &st) < 0)
            goto fail;
        if (st.st_size <= (off_t) LSP1_HEADER_SIZE) {
            errno = EAGAIN;
            goto fail;
        }
        ch->size = (size_t) st.st_size;
        ch->capacity = ch->size - LSP1_HEADER_SIZE;
    }
    ch->mm = mmap(NULL, ch->size, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    if (ch->mm == MAP_FAILED)
        goto fail;
    close(fd);
    snprintf(ch->name, sizeof ch->name, "%s", name ? name : "");
    if (!create && load_acq(ch, OFF_MAGIC) != LSP1_MAGIC) {
        lsp1_channel_close(ch);
        errno = EAGAIN;
        return NULL;
    }
    return ch;
fail: {
    int saved = errno;
    if (fd >= 0)
        close(fd);
    free(ch);
    errno = saved;
    return NULL;
}
}

#endif /* _WIN32 */

lsp1_channel *lsp1_channel_create(const char *path, const char *name,
                                  uint64_t capacity, uint32_t dtype,
                                  uint32_t ndim) {
    lsp1_channel *ch = map_file(path, name, capacity, true);
    if (!ch)
        return NULL;
    /* dtype/cap/name/waiters before MAGIC so a racing opener never sees a
     * half-initialised header. */
    wr32(ch, OFF_DTYPE, dtype);
    wr32(ch, OFF_NDIM, ndim);
    memset(ch->mm + OFF_NAME, 0, 24);
    if (name)
        memcpy(ch->mm + OFF_NAME, name, strlen(name) < 23 ? strlen(name) : 23);
    wr32(ch, OFF_PROGRESS, 0);
    wr32(ch, OFF_W_WAITERS, 0);
    wr32(ch, OFF_R_WAITERS, 0);
    memcpy(ch->mm + OFF_CAP, &capacity, sizeof capacity);
    wr32(ch, OFF_ABI, LSP1_ABI_VERSION);
    store_rel(ch, OFF_MAGIC, LSP1_MAGIC); /* last: signals header complete */
#ifdef _WIN32
    FlushViewOfFile(ch->mm, LSP1_HEADER_SIZE);
#else
    msync(ch->mm, LSP1_HEADER_SIZE, MS_SYNC);
#endif
    return ch;
}

lsp1_channel *lsp1_channel_open(const char *path, bool skip_existing,
                                double timeout_s) {
    double deadline = now_s() + timeout_s;
    lsp1_channel *ch;
    while (!(ch = map_file(path, NULL, 0, false))) {
        if (errno != ENOENT && errno != EAGAIN)
            return NULL;
        if (now_s() >= deadline) {
            errno = ETIMEDOUT;
            return NULL;
        }
#ifdef _WIN32
        sleep_ms_hi(1);
#else
        usleep(1000);
#endif
    }
    /* A replacement must resume at the last ack, not replay a full old slot. */
    ch->seen = load_acq(ch, skip_existing ? OFF_WSEQ : OFF_RSEQ);
    return ch;
}

void lsp1_channel_close(lsp1_channel *ch) {
    if (!ch)
        return;
#ifdef _WIN32
    if (ch->w_event)
        CloseHandle(ch->w_event);
    if (ch->r_event)
        CloseHandle(ch->r_event);
    if (ch->mm)
        UnmapViewOfFile(ch->mm);
    if (ch->map_handle)
        CloseHandle(ch->map_handle);
#else
    munmap(ch->mm, ch->size);
#endif
    free(ch);
}

uint64_t lsp1_channel_capacity(const lsp1_channel *ch) { return ch->capacity; }

uint32_t lsp1_channel_dtype(const lsp1_channel *ch) {
    return rd32(ch, OFF_DTYPE);
}

size_t lsp1_channel_dtype_size(const lsp1_channel *ch) {
    switch (rd32(ch, OFF_DTYPE)) {
    case LSP1_DTYPE_FP16:
    case LSP1_DTYPE_BF16: return 2;
    case LSP1_DTYPE_FP32:
    case LSP1_DTYPE_U32:  return 4;
    default:              return 0;
    }
}

static uint32_t produce_until(lsp1_channel *ch, const void *payload, uint64_t nbytes,
                              const uint32_t shape[3], uint32_t flags, bool end,
                              double timeout_s) {
    if (nbytes > ch->capacity) {
        errno = E2BIG;
        return 0;
    }
    /* Wait for consumer ack of the previous slot. Sleep on the stale
     * observed read_seq, never a fresh re-read (lost wake). */
    double deadline = timeout_s < 0 ? -1.0 : now_s() + timeout_s;
    for (;;) {
        uint32_t w = load_acq(ch, OFF_WSEQ);
        uint32_t r = load_acq(ch, OFF_RSEQ);
        if (r == w)
            break;
        if (!spin_or_park(ch, OFF_RSEQ, r, deadline)) {
            errno = ETIMEDOUT;
            return 0;
        }
    }
    uint32_t seq = load_acq(ch, OFF_WSEQ) + 1;
    uint32_t s0 = shape ? shape[0] : 0, s1 = shape ? shape[1] : 0,
             s2 = shape ? shape[2] : 0;
    wr32(ch, OFF_SHAPE + 0, s0);
    wr32(ch, OFF_SHAPE + 4, s1);
    wr32(ch, OFF_SHAPE + 8, s2);
    /* per-record rank: index of last nonzero dim + 1 (rank <= 3) */
    wr32(ch, OFF_NDIM, s2 ? 3 : s1 ? 2 : s0 ? 1 : 0);
    wr32(ch, OFF_FLAGS, flags | (end ? LSP1_END_OF_SESSION : 0));
    if (nbytes > 0)
        memcpy(ch->mm + LSP1_HEADER_SIZE, payload, (size_t) nbytes);
    publish_and_wake(ch, OFF_WSEQ, seq); /* release: payload visible before seq */
    return timeout_s < 0 ? seq : 1;
}

uint32_t lsp1_produce(lsp1_channel *ch, const void *payload, uint64_t nbytes,
                      const uint32_t shape[3], uint32_t flags, bool end) {
    return produce_until(ch, payload, nbytes, shape, flags, end, -1.0);
}

uint32_t lsp1_produce_timeout(lsp1_channel *ch, const void *payload, uint64_t nbytes,
                              const uint32_t shape[3], uint32_t flags, bool end,
                              double timeout_s) {
    return produce_until(ch, payload, nbytes, shape, flags, end, timeout_s);
}

int lsp1_wait(lsp1_channel *ch, double timeout_s) {
    double deadline = now_s() + timeout_s;
    if (!spin_or_park(ch, OFF_WSEQ, ch->seen, deadline))
        return 0;
    uint32_t seq = load_acq(ch, OFF_WSEQ);
    ch->seen = seq;
    return 1;
}

const void *lsp1_peek(lsp1_channel *ch, uint32_t shape[3], uint32_t *flags,
                      uint64_t *nbytes) {
    if (shape) {
        shape[0] = rd32(ch, OFF_SHAPE + 0);
        shape[1] = rd32(ch, OFF_SHAPE + 4);
        shape[2] = rd32(ch, OFF_SHAPE + 8);
    }
    if (flags)
        *flags = rd32(ch, OFF_FLAGS);
    if (nbytes) {
        uint64_t n = 1;
        for (int i = 0; i < 3; i++) {
            uint32_t d = rd32(ch, OFF_SHAPE + 4 * i);
            if (d) {
                /* Corrupt shape words can overflow u64; nbytes clamps to
                 * capacity anyway, so saturate instead of wrapping. */
                if (n > UINT64_MAX / d) { n = UINT64_MAX; break; }
                n *= d;
            }
        }
        uint64_t dsz = lsp1_channel_dtype_size(ch);
        uint64_t nb = (dsz && n > UINT64_MAX / dsz) ? UINT64_MAX : n * dsz;
        *nbytes = nb > ch->capacity ? ch->capacity : nb;
    }
    return ch->mm + LSP1_HEADER_SIZE;
}

int lsp1_consume(lsp1_channel *ch, void *dst, uint64_t dst_cap,
                 uint32_t shape[3], uint32_t *flags, double timeout_s) {
    int rc = lsp1_wait(ch, timeout_s);
    if (rc <= 0)
        return rc;
    uint64_t n;
    const void *src = lsp1_peek(ch, shape, flags, &n);
    if (n > dst_cap) {
        errno = E2BIG;
        return -1;
    }
    memcpy(dst, src, (size_t) n);
    lsp1_ack(ch);
    return 1;
}

void lsp1_ack(lsp1_channel *ch) {
    publish_and_wake(ch, OFF_RSEQ, ch->seen); /* release: producer may reuse slot */
}

void lsp1_progress(lsp1_channel *ch) {
    store_rel(ch, OFF_PROGRESS, load_acq(ch, OFF_PROGRESS) + 1);
}

char *lsp1_session_dir(char *buf, const char *session_id) {
    /* LSP1_SHM_DIR overrides the platform default on every OS — same
     * mapping as mailbox.py / mailbox.zig. */
#ifdef _WIN32
    char base_buf[LSP1_PATH_MAX];
    bool have_base = win_get_env_utf8(L"LSP1_SHM_DIR", base_buf, (int) sizeof base_buf);
    if (!have_base)
        have_base = win_get_env_utf8(L"TEMP", base_buf, (int) sizeof base_buf);
    if (!have_base)
        have_base = win_get_env_utf8(L"TMP", base_buf, (int) sizeof base_buf);
    if (!have_base) {
        wchar_t wtmp[1024];
        DWORD n = GetTempPathW((DWORD) (sizeof wtmp / sizeof wtmp[0]), wtmp);
        if (n > 0 && n < (DWORD) (sizeof wtmp / sizeof wtmp[0]))
            have_base = wide_to_utf8(wtmp, (int) n, base_buf, (int) sizeof base_buf) && base_buf[0] != '\0';
    }
    if (!have_base)
        snprintf(base_buf, sizeof base_buf, "C:\\Windows\\Temp");
    trim_trailing_sep(base_buf);
    if (snprintf(buf, LSP1_PATH_MAX, "%s/layersplice-%s",
                 base_buf, session_id) >= LSP1_PATH_MAX)
        return NULL;
    wchar_t wdir[LSP1_PATH_MAX];
    if (!utf8_to_wide(buf, wdir, LSP1_PATH_MAX))
        return NULL;
    CreateDirectoryW(wdir, NULL);
    return buf;
#else
    const char *base = getenv("LSP1_SHM_DIR");
#ifdef __APPLE__
    const char *def = "/tmp";
#else
    const char *def = "/dev/shm";
#endif
    if (snprintf(buf, LSP1_PATH_MAX, "%s/layersplice-%s",
                 (base && *base) ? base : def, session_id) >= LSP1_PATH_MAX)
        return NULL;
    mkdir(buf, 0700);
    return buf;
#endif
}

char *lsp1_channel_path(char *buf, const char *session_id, const char *name) {
    char d[LSP1_PATH_MAX];
    if (!lsp1_session_dir(d, session_id))
        return NULL;
    if (snprintf(buf, LSP1_PATH_MAX, "%s/%s.shm", d, name) >= LSP1_PATH_MAX)
        return NULL;
    return buf;
}
