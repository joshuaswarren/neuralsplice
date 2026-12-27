/* OECP-1.0 Non-Coherent Shared-Memory Fabric (`cxl_shm`) C99 + POSIX.1-2008 implementation. */
#ifndef _POSIX_C_SOURCE
#define _POSIX_C_SOURCE 200809L
#endif
#if defined(__APPLE__) && !defined(_DARWIN_C_SOURCE)
#define _DARWIN_C_SOURCE 1  /* Darwin hides O_NOFOLLOW in strict POSIX mode. */
#endif

#include "oecp_shm.h"

#include <errno.h>
#include <fcntl.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#if defined(_WIN32)
#error "oecp_shm.c is the POSIX cxl_shm fabric (mmap, flock, msync). Windows maps with CreateFileMappingW in layer-splice; do not compile this file for Win32."
#endif

/* Header cache-line offsets */
#define OFF_MAGIC          0u
#define OFF_VERSION        4u
#define OFF_CACHE_LINE     8u
#define OFF_MAX_SLOTS      12u
#define OFF_REGION_SIZE    16u
#define OFF_DIR_OFFSET     24u
#define OFF_DATA_OFFSET    32u
#define OFF_DATA_CAPACITY  40u
#define OFF_HEADER_CRC32   48u

#define OFF_PUBLISH_EPOCH  64u
#define OFF_LEASE_OWNER    72u
#define OFF_LEASE_SEQ      80u
#define OFF_WRITE_CURSOR   88u
#define OFF_ACTIVE_SLOTS   96u

#define OFF_LAST_READ_EP   128u
#define OFF_FLUSH_COUNT    136u
#define OFF_INVAL_COUNT    144u

/* Slot offsets (64 bytes per slot) */
#define SLOT_OFF_ID        0u
#define SLOT_OFF_PREFIX    8u
#define SLOT_OFF_OFFSET    16u
#define SLOT_OFF_LEN       24u
#define SLOT_OFF_EPOCH     32u
#define SLOT_OFF_PCRC      40u
#define SLOT_OFF_FLAGS     44u
#define SLOT_OFF_LAYER     48u
#define SLOT_OFF_TOKENS    52u
#define SLOT_OFF_ECRC      56u

struct oecp_cxl_region {
    int      fd;
    uint8_t *mm;
    uint64_t region_size;
    uint64_t dir_offset;
    uint64_t data_offset;
    uint64_t data_capacity;
    uint32_t max_slots;
};

static uint32_t rd_le32(const uint8_t *p) {
    return (uint32_t)p[0]
         | ((uint32_t)p[1] << 8)
         | ((uint32_t)p[2] << 16)
         | ((uint32_t)p[3] << 24);
}

static uint64_t rd_le64(const uint8_t *p) {
    return (uint64_t)rd_le32(p) | ((uint64_t)rd_le32(p + 4) << 32);
}

static void wr_le32(uint8_t *p, uint32_t v) {
    p[0] = (uint8_t)(v & 0xFFu);
    p[1] = (uint8_t)((v >> 8) & 0xFFu);
    p[2] = (uint8_t)((v >> 16) & 0xFFu);
    p[3] = (uint8_t)((v >> 24) & 0xFFu);
}

static void wr_le64(uint8_t *p, uint64_t v) {
    wr_le32(p, (uint32_t)(v & 0xFFFFFFFFu));
    wr_le32(p + 4, (uint32_t)((v >> 32) & 0xFFFFFFFFu));
}

static uint64_t align_up(uint64_t v, uint64_t align) {
    return (v + (align - 1u)) & ~(align - 1u);
}

static uint64_t host_page_bytes(void) {
    long ps = sysconf(_SC_PAGESIZE);
    if (ps > (long)OECP_CXL_PAGE_BYTES) {
        uint64_t ups = (uint64_t)ps;
        if ((ups & (ups - 1u)) == 0u) {
            return ups;
        }
    }
    return (uint64_t)OECP_CXL_PAGE_BYTES;
}

/* Portable C99 + POSIX visibility barrier: flush modified range to backing
 * mapping via msync(MS_SYNC) on host OS page-aligned boundaries (supports
 * 16 KiB pages on Apple Silicon Linux/macOS while keeping 4 KiB wire layout). */
static oecp_status_t visibility_flush(oecp_cxl_region_t *r, uint64_t offset, uint64_t len) {
    uint64_t os_page;
    uint64_t page_start;
    uint64_t page_end;
    size_t sync_len;

    if (!r || !r->mm) {
        return OECP_ERR_INVALID_ARG;
    }
    if (len == 0u) {
        return OECP_OK;
    }
    if (offset > r->region_size || len > r->region_size - offset) {
        return OECP_ERR_INTEGRITY;
    }
    os_page    = host_page_bytes();
    page_start = offset & ~(os_page - 1u);
    page_end   = align_up(offset + len, os_page);
    if (page_end > r->region_size) {
        page_end = r->region_size;
    }
    sync_len = (size_t)(page_end - page_start);
    if (msync(r->mm + page_start, sync_len, MS_SYNC) != 0) {
        return OECP_ERR_INTERNAL;
    }
    return OECP_OK;
}

static oecp_status_t visibility_invalidate(oecp_cxl_region_t *r) {
    if (!r || !r->mm) {
        return OECP_ERR_INVALID_ARG;
    }
    if (msync(r->mm, (size_t)r->region_size, MS_INVALIDATE) != 0) {
        /* Some tmpfs/kernel builds reject MS_INVALIDATE when dirty pages exist;
         * fall back to MS_SYNC which still enforces host visibility. */
        if (msync(r->mm, (size_t)r->region_size, MS_SYNC) != 0) {
            return OECP_ERR_INTERNAL;
        }
    }
    return OECP_OK;
}

/* POSIX file-record lock (F_SETLK) for coarse cross-process fabric lease. */
static oecp_status_t fcntl_lock(int fd, short lock_type) {
    struct flock fl;
    memset(&fl, 0, sizeof(fl));
    fl.l_type   = lock_type;
    fl.l_whence = SEEK_SET;
    fl.l_start  = 0;
    fl.l_len    = (off_t)OECP_CXL_PAGE_BYTES;
    if (fcntl(fd, F_SETLK, &fl) != 0) {
        if (errno == EACCES || errno == EAGAIN) {
            return OECP_ERR_BUSY;
        }
        return OECP_ERR_INTERNAL;
    }
    return OECP_OK;
}

static oecp_status_t validate_mapped_header(const uint8_t *mm, uint64_t file_size,
                                            uint32_t *out_max_slots,
                                            uint64_t *out_region_size,
                                            uint64_t *out_dir_offset,
                                            uint64_t *out_data_offset,
                                            uint64_t *out_data_cap) {
    uint32_t magic;
    uint32_t version;
    uint32_t cline;
    uint32_t max_slots;
    uint64_t region_size;
    uint64_t dir_offset;
    uint64_t data_offset;
    uint64_t data_cap;
    uint32_t stored_crc;
    uint32_t calc_crc;
    uint64_t dir_bytes;

    if (file_size < OECP_CXL_PAGE_BYTES) {
        return OECP_ERR_INTEGRITY;
    }
    magic       = rd_le32(mm + OFF_MAGIC);
    version     = rd_le32(mm + OFF_VERSION);
    cline       = rd_le32(mm + OFF_CACHE_LINE);
    max_slots   = rd_le32(mm + OFF_MAX_SLOTS);
    region_size = rd_le64(mm + OFF_REGION_SIZE);
    dir_offset  = rd_le64(mm + OFF_DIR_OFFSET);
    data_offset = rd_le64(mm + OFF_DATA_OFFSET);
    data_cap    = rd_le64(mm + OFF_DATA_CAPACITY);
    stored_crc  = rd_le32(mm + OFF_HEADER_CRC32);

    if (magic != OECP_CXL_MAGIC) {
        return OECP_ERR_INTEGRITY;
    }
    if (version != OECP_CXL_VERSION) {
        return OECP_ERR_STATE_FORMAT;
    }
    if (cline != OECP_CXL_CACHE_LINE) {
        return OECP_ERR_STATE_FORMAT;
    }
    calc_crc = oecp_crc32(0u, mm, OFF_HEADER_CRC32);
    if (calc_crc != stored_crc) {
        return OECP_ERR_INTEGRITY;
    }
    if (max_slots == 0u || max_slots > OECP_CXL_MAX_SLOTS ||
        region_size > file_size || region_size < OECP_CXL_PAGE_BYTES) {
        return OECP_ERR_INTEGRITY;
    }
    if ((dir_offset % OECP_CXL_CACHE_LINE) != 0u || dir_offset < OECP_CXL_DIR_OFFSET) {
        return OECP_ERR_STATE_FORMAT;
    }
    if ((data_offset % OECP_CXL_PAGE_BYTES) != 0u || data_offset < OECP_CXL_PAGE_BYTES) {
        return OECP_ERR_STATE_FORMAT;
    }
    if (data_offset > region_size || dir_offset > data_offset) {
        return OECP_ERR_INTEGRITY;
    }
    dir_bytes = (uint64_t)max_slots * (uint64_t)OECP_CXL_SLOT_BYTES;
    if (dir_bytes > data_offset - dir_offset || data_cap != region_size - data_offset) {
        return OECP_ERR_INTEGRITY;
    }
    *out_max_slots   = max_slots;
    *out_region_size = region_size;
    *out_dir_offset  = dir_offset;
    *out_data_offset = data_offset;
    *out_data_cap    = data_cap;
    return OECP_OK;
}

oecp_status_t oecp_cxl_shm_create(const char *path,
                                  uint64_t data_capacity,
                                  uint32_t max_slots,
                                  bool unlink_existing,
                                  oecp_cxl_region_t **out_region) {
    struct stat st;
    static const char suffix[] = ".oecp-XXXXXX";
    const char *slash;
    size_t dir_len;
    char *pending;
    oecp_status_t status = OECP_ERR_INTERNAL;
    int fd;
    uint64_t dir_bytes;
    uint64_t data_offset;
    uint64_t aligned_cap;
    uint64_t region_size;
    uint8_t *mm = NULL;
    oecp_cxl_region_t *reg = NULL;
    uint8_t header[OECP_CXL_CACHE_LINE] = {0};

    if (!path || path[0] == '\0' || !out_region || data_capacity == 0u) {
        return OECP_ERR_INVALID_ARG;
    }
    if (max_slots == 0u) {
        max_slots = OECP_CXL_DEFAULT_SLOTS;
    }
    if (max_slots > OECP_CXL_MAX_SLOTS) {
        return OECP_ERR_CAPACITY;
    }
    if (data_capacity > UINT64_MAX - (OECP_CXL_PAGE_BYTES - 1u)) {
        return OECP_ERR_CAPACITY;
    }

    dir_bytes   = (uint64_t)OECP_CXL_DIR_OFFSET + (uint64_t)max_slots * (uint64_t)OECP_CXL_SLOT_BYTES;
    data_offset = align_up(dir_bytes, OECP_CXL_PAGE_BYTES);
    aligned_cap = align_up(data_capacity, OECP_CXL_PAGE_BYTES);
    if (aligned_cap > UINT64_MAX - data_offset) {
        return OECP_ERR_CAPACITY;
    }
    region_size = data_offset + aligned_cap;
    /* Win32 off_t is 32-bit unless large-file macros are set. A truncating
     * cast would ftruncate a short file and then mmap the caller's size. */
    if (region_size > (uint64_t)SIZE_MAX
        || (off_t)region_size < 0
        || (uint64_t)(off_t)region_size != region_size) {
        return OECP_ERR_CAPACITY;
    }

    slash = strrchr(path, '/');
    dir_len = slash ? (size_t)(slash - path) + 1u : 0u;
    pending = malloc(dir_len + sizeof(suffix));
    if (!pending) {
        return OECP_ERR_CAPACITY;
    }
    memcpy(pending, path, dir_len);
    memcpy(pending + dir_len, suffix, sizeof(suffix));
    fd = mkstemp(pending);
    if (fd < 0) {
        free(pending);
        return OECP_ERR_INTERNAL;
    }
    if (fchmod(fd, 0600) != 0 || ftruncate(fd, (off_t)region_size) != 0) {
        goto fail;
    }
    if (fstat(fd, &st) != 0 || (st.st_mode & 0777) != 0600) {
        status = OECP_ERR_INTEGRITY;
        goto fail;
    }

    wr_le32(header + OFF_MAGIC, OECP_CXL_MAGIC);
    wr_le32(header + OFF_VERSION, OECP_CXL_VERSION);
    wr_le32(header + OFF_CACHE_LINE, OECP_CXL_CACHE_LINE);
    wr_le32(header + OFF_MAX_SLOTS, max_slots);
    wr_le64(header + OFF_REGION_SIZE, region_size);
    wr_le64(header + OFF_DIR_OFFSET, OECP_CXL_DIR_OFFSET);
    wr_le64(header + OFF_DATA_OFFSET, data_offset);
    wr_le64(header + OFF_DATA_CAPACITY, aligned_cap);
    wr_le32(header + OFF_HEADER_CRC32, oecp_crc32(0u, header, OFF_HEADER_CRC32));
    if (pwrite(fd, header, sizeof(header), 0) != (ssize_t)sizeof(header) || fsync(fd) != 0) {
        if (errno == ENOSPC || errno == EDQUOT) {
            status = OECP_ERR_CAPACITY;
        }
        goto fail;
    }

    mm = mmap(NULL, (size_t)region_size, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    if (mm == MAP_FAILED) {
        status = OECP_ERR_CAPACITY;
        goto fail;
    }

    reg = calloc(1u, sizeof(*reg));
    if (!reg) {
        status = OECP_ERR_CAPACITY;
        goto fail;
    }
    if (link(pending, path) == 0) {
        unlink(pending);
    } else {
        int existing;
        if (errno != EEXIST) {
            goto fail;
        }
        existing = open(path, O_RDONLY | O_NONBLOCK | O_NOFOLLOW);
        if (existing < 0) {
            status = errno == ELOOP || unlink_existing ? OECP_ERR_INVALID_ARG : OECP_ERR_BUSY;
            goto fail;
        }
        if (!unlink_existing) {
            status = OECP_ERR_BUSY;
        } else if (fstat(existing, &st) != 0 || !S_ISREG(st.st_mode)) {
            status = OECP_ERR_INVALID_ARG;
        } else if (rename(pending, path) == 0) {
            status = OECP_OK;
        }
        close(existing);
        if (status != OECP_OK) {
            goto fail;
        }
    }
    free(pending);
    reg->fd            = fd;
    reg->mm            = mm;
    reg->region_size   = region_size;
    reg->dir_offset    = OECP_CXL_DIR_OFFSET;
    reg->data_offset   = data_offset;
    reg->data_capacity = aligned_cap;
    reg->max_slots     = max_slots;
    *out_region        = reg;
    return OECP_OK;

fail:
    free(reg);
    if (mm && mm != MAP_FAILED) {
        munmap(mm, (size_t)region_size);
    }
    close(fd);
    unlink(pending);
    free(pending);
    return status;
}

oecp_status_t oecp_cxl_shm_open(const char *path,
                                bool require_private_mode,
                                oecp_cxl_region_t **out_region) {
    struct stat st;
    int fd;
    uint8_t *mm;
    oecp_status_t vst;
    uint32_t max_slots = 0;
    uint64_t region_size = 0;
    uint64_t dir_offset = 0;
    uint64_t data_offset = 0;
    uint64_t data_cap = 0;
    oecp_cxl_region_t *reg;

    if (!path || path[0] == '\0' || !out_region) {
        return OECP_ERR_INVALID_ARG;
    }
    if (lstat(path, &st) != 0) {
        return OECP_ERR_INVALID_ARG;
    }
    if (S_ISLNK(st.st_mode) || !S_ISREG(st.st_mode)) {
        return OECP_ERR_INVALID_ARG;
    }
    if (require_private_mode && (st.st_mode & 0777) != 0600) {
        return OECP_ERR_INTEGRITY;
    }
    if (st.st_size < (off_t)OECP_CXL_PAGE_BYTES) {
        return OECP_ERR_INTEGRITY;
    }

    fd = open(path, O_RDWR);
    if (fd < 0) {
        return OECP_ERR_INVALID_ARG;
    }
    if (fstat(fd, &st) != 0 || st.st_size < (off_t)OECP_CXL_PAGE_BYTES) {
        close(fd);
        return OECP_ERR_INTEGRITY;
    }
    if (require_private_mode && (st.st_mode & 0777) != 0600) {
        close(fd);
        return OECP_ERR_INTEGRITY;
    }

    mm = (uint8_t *)mmap(NULL, (size_t)st.st_size, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    if (mm == MAP_FAILED) {
        close(fd);
        return OECP_ERR_INTERNAL;
    }

    vst = validate_mapped_header(mm, (uint64_t)st.st_size,
                                 &max_slots, &region_size, &dir_offset, &data_offset, &data_cap);
    if (vst != OECP_OK) {
        munmap(mm, (size_t)st.st_size);
        close(fd);
        return vst;
    }

    reg = (oecp_cxl_region_t *)calloc(1u, sizeof(oecp_cxl_region_t));
    if (!reg) {
        munmap(mm, (size_t)st.st_size);
        close(fd);
        return OECP_ERR_CAPACITY;
    }
    reg->fd            = fd;
    reg->mm            = mm;
    reg->region_size   = region_size;
    reg->dir_offset    = dir_offset;
    reg->data_offset   = data_offset;
    reg->data_capacity = data_cap;
    reg->max_slots     = max_slots;
    *out_region        = reg;
    return OECP_OK;
}

void oecp_cxl_shm_close(oecp_cxl_region_t *region) {
    if (!region) {
        return;
    }
    if (region->mm) {
        munmap(region->mm, (size_t)region->region_size);
    }
    if (region->fd >= 0) {
        close(region->fd);
    }
    free(region);
}

oecp_status_t oecp_cxl_shm_header(oecp_cxl_region_t *region,
                                  oecp_cxl_header_info_t *out_info) {
    oecp_status_t st;

    if (!region || !out_info) {
        return OECP_ERR_INVALID_ARG;
    }
    st = visibility_invalidate(region);
    if (st != OECP_OK) {
        return st;
    }
    out_info->version            = rd_le32(region->mm + OFF_VERSION);
    out_info->cache_line_bytes   = rd_le32(region->mm + OFF_CACHE_LINE);
    out_info->max_slots          = rd_le32(region->mm + OFF_MAX_SLOTS);
    out_info->region_size        = rd_le64(region->mm + OFF_REGION_SIZE);
    out_info->dir_offset         = rd_le64(region->mm + OFF_DIR_OFFSET);
    out_info->data_offset        = rd_le64(region->mm + OFF_DATA_OFFSET);
    out_info->data_capacity      = rd_le64(region->mm + OFF_DATA_CAPACITY);
    out_info->publish_epoch      = rd_le64(region->mm + OFF_PUBLISH_EPOCH);
    out_info->fabric_lease_owner = rd_le64(region->mm + OFF_LEASE_OWNER);
    out_info->write_cursor       = rd_le64(region->mm + OFF_WRITE_CURSOR);
    out_info->active_slots       = rd_le64(region->mm + OFF_ACTIVE_SLOTS);
    return OECP_OK;
}

oecp_status_t oecp_cxl_shm_lease_acquire(oecp_cxl_region_t *region, uint64_t owner_id) {
    oecp_status_t st;
    uint64_t cur_owner;
    uint64_t seq;

    if (!region || owner_id == 0u) {
        return OECP_ERR_INVALID_ARG;
    }
    st = fcntl_lock(region->fd, F_WRLCK);
    if (st != OECP_OK) {
        return st;
    }
    cur_owner = rd_le64(region->mm + OFF_LEASE_OWNER);
    if (cur_owner != 0u && cur_owner != owner_id) {
        (void)fcntl_lock(region->fd, F_UNLCK);
        return OECP_ERR_BUSY;
    }
    seq = rd_le64(region->mm + OFF_LEASE_SEQ) + 1u;
    wr_le64(region->mm + OFF_LEASE_OWNER, owner_id);
    wr_le64(region->mm + OFF_LEASE_SEQ, seq);
    st = visibility_flush(region, 0u, OECP_CXL_PAGE_BYTES);
    (void)fcntl_lock(region->fd, F_UNLCK);
    return st;
}

oecp_status_t oecp_cxl_shm_lease_release(oecp_cxl_region_t *region, uint64_t owner_id) {
    oecp_status_t st;
    uint64_t cur_owner;

    if (!region || owner_id == 0u) {
        return OECP_ERR_INVALID_ARG;
    }
    st = fcntl_lock(region->fd, F_WRLCK);
    if (st != OECP_OK) {
        return st;
    }
    cur_owner = rd_le64(region->mm + OFF_LEASE_OWNER);
    if (cur_owner != 0u && cur_owner != owner_id) {
        (void)fcntl_lock(region->fd, F_UNLCK);
        return OECP_ERR_BUSY;
    }
    wr_le64(region->mm + OFF_LEASE_OWNER, 0u);
    st = visibility_flush(region, 0u, OECP_CXL_PAGE_BYTES);
    (void)fcntl_lock(region->fd, F_UNLCK);
    return st;
}

oecp_status_t oecp_cxl_shm_publish(oecp_cxl_region_t *region,
                                   uint64_t owner_id,
                                   uint64_t slot_id,
                                   uint64_t prefix_hash_lo,
                                   uint32_t layer_index,
                                   uint32_t token_count,
                                   const uint8_t *payload,
                                   size_t payload_len,
                                   oecp_cxl_slot_info_t *out_slot) {
    oecp_status_t st;
    uint64_t cur_owner;
    uint64_t cursor;
    uint64_t aligned_len;
    uint64_t data_pos;
    uint64_t new_epoch;
    uint32_t free_idx = UINT32_MAX;
    uint32_t i;
    uint8_t *slot_ptr;
    uint32_t pcrc;
    uint32_t ecrc;
    bool had_lease;

    if (!region || owner_id == 0u || slot_id == 0u || (!payload && payload_len > 0u)) {
        return OECP_ERR_INVALID_ARG;
    }
    st = fcntl_lock(region->fd, F_WRLCK);
    if (st != OECP_OK) {
        return st;
    }
    cur_owner = rd_le64(region->mm + OFF_LEASE_OWNER);
    if (cur_owner != 0u && cur_owner != owner_id) {
        (void)fcntl_lock(region->fd, F_UNLCK);
        return OECP_ERR_BUSY;
    }
    had_lease = (cur_owner == owner_id);
    if (!had_lease) {
        wr_le64(region->mm + OFF_LEASE_OWNER, owner_id);
        wr_le64(region->mm + OFF_LEASE_SEQ, rd_le64(region->mm + OFF_LEASE_SEQ) + 1u);
    }

    for (i = 0; i < region->max_slots; i++) {
        uint8_t *p = region->mm + region->dir_offset + (uint64_t)i * OECP_CXL_SLOT_BYTES;
        uint64_t existing_id = rd_le64(p + SLOT_OFF_ID);
        if (existing_id == slot_id) {
            /* Duplicate slot_id requires explicit reset or distinct id. */
            if (!had_lease) {
                wr_le64(region->mm + OFF_LEASE_OWNER, 0u);
            }
            (void)fcntl_lock(region->fd, F_UNLCK);
            return OECP_ERR_BUSY;
        }
        if (existing_id == 0u && free_idx == UINT32_MAX) {
            free_idx = i;
        }
    }
    if (free_idx == UINT32_MAX) {
        if (!had_lease) {
            wr_le64(region->mm + OFF_LEASE_OWNER, 0u);
        }
        (void)fcntl_lock(region->fd, F_UNLCK);
        return OECP_ERR_CAPACITY;
    }

    cursor = rd_le64(region->mm + OFF_WRITE_CURSOR);
    if ((uint64_t)payload_len > region->data_capacity ||
        (uint64_t)payload_len > UINT64_MAX - (OECP_CXL_CACHE_LINE - 1u)) {
        if (!had_lease) {
            wr_le64(region->mm + OFF_LEASE_OWNER, 0u);
        }
        (void)fcntl_lock(region->fd, F_UNLCK);
        return OECP_ERR_CAPACITY;
    }
    aligned_len = align_up((uint64_t)payload_len, OECP_CXL_CACHE_LINE);
    if (aligned_len == 0u) {
        aligned_len = OECP_CXL_CACHE_LINE;
    }
    if ((cursor % OECP_CXL_CACHE_LINE) != 0u || cursor > region->data_capacity ||
        aligned_len > region->data_capacity - cursor) {
        if (!had_lease) {
            wr_le64(region->mm + OFF_LEASE_OWNER, 0u);
        }
        (void)fcntl_lock(region->fd, F_UNLCK);
        return OECP_ERR_CAPACITY;
    }

    data_pos = region->data_offset + cursor;
    if (payload_len > 0u) {
        memcpy(region->mm + data_pos, payload, payload_len);
    }
    if (aligned_len > (uint64_t)payload_len) {
        memset(region->mm + data_pos + payload_len, 0, (size_t)(aligned_len - (uint64_t)payload_len));
    }
    pcrc = oecp_crc32(0u, payload, payload_len);

    /* Software visibility barrier step 1: flush payload before directory metadata. */
    st = visibility_flush(region, data_pos, aligned_len);
    if (st != OECP_OK) {
        if (!had_lease) {
            wr_le64(region->mm + OFF_LEASE_OWNER, 0u);
        }
        (void)fcntl_lock(region->fd, F_UNLCK);
        return st;
    }

    new_epoch = rd_le64(region->mm + OFF_PUBLISH_EPOCH) + 1u;
    slot_ptr  = region->mm + region->dir_offset + (uint64_t)free_idx * OECP_CXL_SLOT_BYTES;
    memset(slot_ptr, 0, OECP_CXL_SLOT_BYTES);
    wr_le64(slot_ptr + SLOT_OFF_ID, slot_id);
    wr_le64(slot_ptr + SLOT_OFF_PREFIX, prefix_hash_lo);
    wr_le64(slot_ptr + SLOT_OFF_OFFSET, data_pos);
    wr_le64(slot_ptr + SLOT_OFF_LEN, (uint64_t)payload_len);
    wr_le64(slot_ptr + SLOT_OFF_EPOCH, new_epoch);
    wr_le32(slot_ptr + SLOT_OFF_PCRC, pcrc);
    wr_le32(slot_ptr + SLOT_OFF_FLAGS, OECP_CXL_SLOT_VALID | OECP_CXL_SLOT_SEALED);
    wr_le32(slot_ptr + SLOT_OFF_LAYER, layer_index);
    wr_le32(slot_ptr + SLOT_OFF_TOKENS, token_count);
    ecrc = oecp_crc32(0u, slot_ptr, SLOT_OFF_ECRC);
    wr_le32(slot_ptr + SLOT_OFF_ECRC, ecrc);

    /* Flush directory slot before advancing publish_epoch. */
    st = visibility_flush(region, region->dir_offset + (uint64_t)free_idx * OECP_CXL_SLOT_BYTES,
                          OECP_CXL_SLOT_BYTES);
    if (st != OECP_OK) {
        if (!had_lease) {
            wr_le64(region->mm + OFF_LEASE_OWNER, 0u);
        }
        (void)fcntl_lock(region->fd, F_UNLCK);
        return st;
    }

    wr_le64(region->mm + OFF_WRITE_CURSOR, cursor + aligned_len);
    wr_le64(region->mm + OFF_ACTIVE_SLOTS, rd_le64(region->mm + OFF_ACTIVE_SLOTS) + 1u);
    wr_le64(region->mm + OFF_FLUSH_COUNT, rd_le64(region->mm + OFF_FLUSH_COUNT) + 1u);
    wr_le64(region->mm + OFF_PUBLISH_EPOCH, new_epoch);
    if (!had_lease) {
        wr_le64(region->mm + OFF_LEASE_OWNER, 0u);
    }
    st = visibility_flush(region, 0u, OECP_CXL_PAGE_BYTES);
    (void)fcntl_lock(region->fd, F_UNLCK);
    if (st != OECP_OK) {
        return st;
    }

    if (out_slot) {
        out_slot->slot_id        = slot_id;
        out_slot->prefix_hash_lo = prefix_hash_lo;
        out_slot->data_offset    = data_pos;
        out_slot->payload_len    = (uint64_t)payload_len;
        out_slot->epoch          = new_epoch;
        out_slot->payload_crc32  = pcrc;
        out_slot->state_flags    = OECP_CXL_SLOT_VALID | OECP_CXL_SLOT_SEALED;
        out_slot->layer_index    = layer_index;
        out_slot->token_count    = token_count;
    }
    return OECP_OK;
}

oecp_status_t oecp_cxl_shm_read_view(oecp_cxl_region_t *region,
                                     uint64_t slot_id,
                                     oecp_cxl_slot_info_t *out_slot,
                                     const uint8_t **out_ptr) {
    oecp_status_t st;
    uint32_t i;

    if (!region || slot_id == 0u || !out_slot || !out_ptr) {
        return OECP_ERR_INVALID_ARG;
    }
    st = visibility_invalidate(region);
    if (st != OECP_OK) {
        return st;
    }

    for (i = 0; i < region->max_slots; i++) {
        const uint8_t *p = region->mm + region->dir_offset + (uint64_t)i * OECP_CXL_SLOT_BYTES;
        uint64_t id = rd_le64(p + SLOT_OFF_ID);
        if (id != slot_id) {
            continue;
        }
        uint32_t stored_ecrc = rd_le32(p + SLOT_OFF_ECRC);
        uint32_t calc_ecrc   = oecp_crc32(0u, p, SLOT_OFF_ECRC);
        uint64_t data_off;
        uint64_t plen;
        uint32_t stored_pcrc;
        uint32_t calc_pcrc;
        uint32_t flags;

        if (stored_ecrc != calc_ecrc) {
            return OECP_ERR_INTEGRITY;
        }
        flags    = rd_le32(p + SLOT_OFF_FLAGS);
        data_off = rd_le64(p + SLOT_OFF_OFFSET);
        plen     = rd_le64(p + SLOT_OFF_LEN);
        if ((flags & OECP_CXL_SLOT_VALID) == 0u) {
            return OECP_ERR_INTEGRITY;
        }
        if (data_off < region->data_offset || (data_off % OECP_CXL_CACHE_LINE) != 0u) {
            return OECP_ERR_INTEGRITY;
        }
        if (data_off > region->region_size || plen > region->region_size - data_off) {
            return OECP_ERR_INTEGRITY;
        }
        stored_pcrc = rd_le32(p + SLOT_OFF_PCRC);
        calc_pcrc   = oecp_crc32(0u, region->mm + data_off, (size_t)plen);
        if (stored_pcrc != calc_pcrc) {
            return OECP_ERR_INTEGRITY;
        }

        out_slot->slot_id        = id;
        out_slot->prefix_hash_lo = rd_le64(p + SLOT_OFF_PREFIX);
        out_slot->data_offset    = data_off;
        out_slot->payload_len    = plen;
        out_slot->epoch          = rd_le64(p + SLOT_OFF_EPOCH);
        out_slot->payload_crc32  = stored_pcrc;
        out_slot->state_flags    = flags;
        out_slot->layer_index    = rd_le32(p + SLOT_OFF_LAYER);
        out_slot->token_count    = rd_le32(p + SLOT_OFF_TOKENS);
        *out_ptr                 = region->mm + data_off;

        wr_le64(region->mm + OFF_LAST_READ_EP, rd_le64(region->mm + OFF_PUBLISH_EPOCH));
        wr_le64(region->mm + OFF_INVAL_COUNT, rd_le64(region->mm + OFF_INVAL_COUNT) + 1u);
        return OECP_OK;
    }

    return OECP_ERR_INVALID_ARG;
}

oecp_status_t oecp_cxl_shm_reset(oecp_cxl_region_t *region, uint64_t owner_id) {
    oecp_status_t st;
    uint64_t cur_owner;
    uint64_t dir_bytes;

    if (!region || owner_id == 0u) {
        return OECP_ERR_INVALID_ARG;
    }
    st = fcntl_lock(region->fd, F_WRLCK);
    if (st != OECP_OK) {
        return st;
    }
    cur_owner = rd_le64(region->mm + OFF_LEASE_OWNER);
    if (cur_owner != 0u && cur_owner != owner_id) {
        (void)fcntl_lock(region->fd, F_UNLCK);
        return OECP_ERR_BUSY;
    }

    dir_bytes = (uint64_t)region->max_slots * (uint64_t)OECP_CXL_SLOT_BYTES;
    memset(region->mm + region->dir_offset, 0, (size_t)dir_bytes);
    memset(region->mm + region->data_offset, 0, (size_t)region->data_capacity);
    wr_le64(region->mm + OFF_WRITE_CURSOR, 0u);
    wr_le64(region->mm + OFF_ACTIVE_SLOTS, 0u);
    wr_le64(region->mm + OFF_PUBLISH_EPOCH, rd_le64(region->mm + OFF_PUBLISH_EPOCH) + 1u);
    st = visibility_flush(region, 0u, region->region_size);
    (void)fcntl_lock(region->fd, F_UNLCK);
    return st;
}
