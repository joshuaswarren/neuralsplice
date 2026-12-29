/* LSP1 - LayerSplice ABI v1 SPSC shared-memory mailbox.
 *
 * Header-clean C11: linkable from C, C++, Zig (@cImport) with no deps beyond
 * libc + Linux futex. Implements the frozen ABI in layer-splice/ABI.md:
 * one producer writes payloads, one consumer reads; seq words are
 * release/acquire ordered; bounded spin then futex wait.
 *
 * Memory layout (little-endian):
 *   0    u32  magic 0x4C535031 ("LSP1")
 *   4    u32  abi_version = 1
 *   8    u32  dtype: 1=fp16, 2=bf16, 3=fp32, 4=u32
 *   12   u32  ndim (2 or 3)
 *   16   u64  capacity (payload bytes)
 *   24   u8[24] channel name (NUL-padded)
 *   48   u32  w_waiters, 52 u32 r_waiters (Windows only; 0 on POSIX)
 *   56   u32  progress (prompt batches the producer finished before its reply)
 *   60   4B   reserved
 *   64   u32  write_seq (producer futex word, own cache line)
 *   128  u32  read_seq  (consumer futex word, own cache line)
 *   192  u32  shape[0..2]
 *   204  u32  flags (bit0 = END_OF_SESSION, bit1 = SEND_LOGITS, bit2 = EXPORT_KV, bit4 = COMMIT)
 *   4096 payload, contiguous row-major
 */
#ifndef LSP1_H
#define LSP1_H

#include <stdint.h>
#include <stdbool.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

/* C23 detection. C23 is __STDC_VERSION__ 202311L. GCC <= 13 spells the mode
 * -std=c2x and reports 202000, so a `>= 202000L` test would claim C23 and then
 * fail on single-argument static_assert (a C23-only spelling). Keep the
 * threshold at the real C23 value; anything older takes the C11 path. */
#if defined(__cplusplus)
#define LSP1_C23 0
#elif defined(__STDC_VERSION__) && __STDC_VERSION__ >= 202311L
#define LSP1_C23 1
#else
#define LSP1_C23 0
#endif

/* [[nodiscard]]: standard in C23 and C++17. Under the portable C11 floor it
 * falls back to the GNU/Clang attribute where available and to nothing
 * otherwise, so a C11 toolchain compiles this header warning-free.
 *
 * The C++17 threshold is load-bearing, not decoration. GCC accepts
 * `[[nodiscard]]` as an extension under -std=c++11/-std=c++14, but strict Clang
 * diagnostics it there and -Werror turns that into a build failure, so C++11/14
 * must take the GNU attribute instead. Do not lower this guard to "any C++":
 * that compiles on GCC and breaks Clang.
 *
 * What silences a dropped result depends on the branch, and the two are NOT
 * interchangeable:
 *
 *   [[nodiscard]]                       -> a `(void)` cast silences it (GCC, Clang)
 *   __attribute__((warn_unused_result)) -> a `(void)` cast does NOT silence it
 *                                          under GCC
 *
 * So under the C11 floor / C++11-14 a call site that means to drop a result must
 * bind it (or test it), never `(void)`-cast it. */
#if LSP1_C23 || (defined(__cplusplus) && __cplusplus >= 201703L)
#define LSP1_NODISCARD [[nodiscard]]
#elif defined(__GNUC__) || defined(__clang__)
#define LSP1_NODISCARD __attribute__((warn_unused_result))
#else
#define LSP1_NODISCARD
#endif

/* static_assert for both languages, one call shape at every site.
 *
 * `_Static_assert` is a C keyword that C++ does not have, so a bare
 * `_Static_assert(cond, msg)` is a hard error in EVERY C++ mode — including
 * C++17/20, where `static_assert` (single-argument allowed since C++17) is the
 * right spelling. The message-carrying form is valid in both languages, so it
 * is the portable default; single-argument is taken only where the language
 * actually supports it (C23, C++17+). */
#if defined(__cplusplus)
#if __cplusplus >= 201703L
#define LSP1_STATIC_ASSERT(cond) static_assert(cond)
#else
#define LSP1_STATIC_ASSERT(cond) static_assert(cond, #cond)
#endif
#elif LSP1_C23
#define LSP1_STATIC_ASSERT(cond) static_assert(cond)
#else
#define LSP1_STATIC_ASSERT(cond) _Static_assert(cond, #cond)
#endif

#define LSP1_MAGIC       0x4C535031u
#define LSP1_ABI_VERSION 1u
#define LSP1_HEADER_SIZE 4096u

#define LSP1_DTYPE_FP16 1u
#define LSP1_DTYPE_BF16 2u
#define LSP1_DTYPE_FP32 3u
#define LSP1_DTYPE_U32  4u

#define LSP1_END_OF_SESSION 1u
#define LSP1_SEND_LOGITS    2u
#define LSP1_EXPORT_KV      4u
#define LSP1_VERIFY          8u
#define LSP1_COMMIT         16u
#define LSP1_DRAFT          32u
#define LSP1_NEXT_COMPANION 64u
/* Pair RESET with legacy COMMIT(UINT32_MAX). */
#define LSP1_RESET         128u
/* A distinct reply flag lets legacy workers echo the request unchanged. */
#define LSP1_WANT_PIECES   256u
#define LSP1_HAS_PIECES    512u
/* DRAFT only. A legacy worker may echo the request bit, never the ack. */
#define LSP1_DRAFT_PENALTY 1024u
#define LSP1_PENALTY_APPLIED 2048u
/* Opt-in whole-target MoE: VERIFY requests one anchor-routing record
 * after any gap record. Only HAS_EXPERTS authorizes a subsequent plan. */
#define LSP1_WANT_EXPERTS   4096u
#define LSP1_HAS_EXPERTS    8192u
#define LSP1_EXPERT_PLAN   16384u
/* DRAFT reply advertises support for {anchor,K,prior} on the next request. */
#define LSP1_DRAFT_PAIR    32768u
/* Root-fork control ops (mechanism M1): SNAP freezes an owned host image of the
 * seq at a legal boundary, RESTORE puts the live seq back on it, DROP frees
 * it. Control records carry one u32 arg; replies are {status, pos} u32 pairs. */
/* Control bits 17-19: bits 0-15 are spoken for, bit 16 is the legacy
 * draft-adaptive alias and also the low bit of reply-side EOG index
 * packing (EOG_SHIFT); bits 29-31 are verify/draft flags. */
#define LSP1_ROOT_SNAP     0x20000u
#define LSP1_ROOT_RESTORE  0x40000u
#define LSP1_ROOT_DROP     0x80000u
/* Managed decode round: one request, one reply. The u32 payload is
 * {anchor, K}; the worker proposes up to K tokens with a drafter it runs in
 * process, verifies [anchor, proposals] as a VERIFY and trims the rejected
 * rows as a COMMIT. Only MANAGED_DONE on the reply signals support. A u32
 * [1,LSP1_MANAGED_STATS,1] record follows: offered, accepted, verified rows,
 * then draft, verify and commit microseconds. A repaired DFlash2 round
 * appends one u32: the one-based index of the interior repair token.
 * That target token is additional to the ordinary terminal target draw;
 * neither target token is included in `accepted`. */
#define LSP1_MANAGED       0x100000u
#define LSP1_SAMPLE_MANAGED 0x200000u
#define LSP1_RESET_OWNER    0x400000u
/* Only on a SEND_LOGITS prefill reply, never a DRAFT reply. */
#define LSP1_CAN_SAMPLE_MANAGED LSP1_DRAFT_PAIR
#define LSP1_MANAGED_DONE  (LSP1_DRAFT | LSP1_VERIFY | LSP1_COMMIT)
#define LSP1_MANAGED_STATS 6u
/* Request-only hints. Argmax responders replace the entire upper halfword. */
#define LSP1_VERIFY_PREFIX  0x20000000u
#define LSP1_VERIFY_STABLE  0x40000000u
#define LSP1_DRAFT_ADAPTIVE 0x80000000u
#define LSP1_PIECE_BYTES    64u
/* Argmax replies only: first model EOG position, one-based (0 = absent). */
#define LSP1_EOG_SHIFT      16u

/* Bounded spin before futex wait, per ABI section 3 (150 us covers one Linux
 * futex wakeup so back-to-back managed token+stats handoffs avoid extra parks). */
#define LSP1_SPIN_NS 150000u

typedef struct lsp1_channel lsp1_channel;

/* Create a new channel file (producer side): truncates/creates `path`,
 * writes the header, maps capacity+header bytes. Returns NULL on error. */
LSP1_NODISCARD lsp1_channel *lsp1_channel_create(const char *path, const char *name,
                                                 uint64_t capacity, uint32_t dtype,
                                                 uint32_t ndim);

/* Open an existing channel (consumer side): waits up to timeout_s for the
 * file to appear and be ftruncated past the header. If skip_existing, only
 * records produced AFTER this open are visible to consume (repatriation
 * mid-stream attach). Returns NULL on timeout/error. */
LSP1_NODISCARD lsp1_channel *lsp1_channel_open(const char *path, bool skip_existing,
                                               double timeout_s);

void lsp1_channel_close(lsp1_channel *ch);

LSP1_NODISCARD uint64_t lsp1_channel_capacity(const lsp1_channel *ch);
LSP1_NODISCARD uint32_t lsp1_channel_dtype(const lsp1_channel *ch);   /* LSP1_DTYPE_* */
LSP1_NODISCARD size_t   lsp1_channel_dtype_size(const lsp1_channel *ch);

/* Publish one payload. Blocks (single-slot backpressure) until the consumer
 * acked the previous write. shape has up to 3 dims (extra dims must be 0).
 * flags OR-ed with END_OF_SESSION when end=true. Returns the write_seq. */
uint32_t lsp1_produce(lsp1_channel *ch, const void *payload, uint64_t nbytes,
                      const uint32_t shape[3], uint32_t flags, bool end);
/* Returns 1 on publication, 0 on timeout (ETIMEDOUT) or oversize (E2BIG). */
LSP1_NODISCARD uint32_t lsp1_produce_timeout(lsp1_channel *ch, const void *payload,
                                             uint64_t nbytes, const uint32_t shape[3],
                                             uint32_t flags, bool end, double timeout_s);

/* Wait for the next record. Returns:
 *   1  record ready (peek/ack now valid)
 *   0  timeout
 *  -1  error
 * After this returns 1, call lsp1_peek() for a zero-copy view, then
 * lsp1_ack() when done reading. The view is valid until ack. */
LSP1_NODISCARD int lsp1_wait(lsp1_channel *ch, double timeout_s);

/* Zero-copy view of the current record (valid between lsp1_wait()==1 and
 * lsp1_ack()). Fills shape[3], flags, and returns a pointer into the shm. */
LSP1_NODISCARD const void *lsp1_peek(lsp1_channel *ch, uint32_t shape[3], uint32_t *flags,
                                     uint64_t *nbytes);

/* Copy the current record into dst (capacity dst_cap) then ack in one step.
 * Convenience = lsp1_peek + memcpy + lsp1_ack; safe default. */
int lsp1_consume(lsp1_channel *ch, void *dst, uint64_t dst_cap,
                 uint32_t shape[3], uint32_t *flags, double timeout_s);

/* Release the current slot; producer may reuse it after this. */
void lsp1_ack(lsp1_channel *ch);

/* Producer side: say that a long prompt is still being read. Wakes nobody; the
 * consumer looks at the word only when its own wait has run out. */
void lsp1_progress(lsp1_channel *ch);

/* Session helpers. buf must hold LSP1_PATH_MAX bytes. Returns buf or NULL. */
#define LSP1_PATH_MAX 256
char *lsp1_session_dir(char *buf, const char *session_id);
char *lsp1_channel_path(char *buf, const char *session_id, const char *name);

#ifdef __cplusplus
}
#endif
#endif /* LSP1_H */
