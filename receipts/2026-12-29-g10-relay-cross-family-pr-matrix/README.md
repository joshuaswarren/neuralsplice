# G10 cross-family relay-decode parity matrix across PRs #352, #355, #356, #357, #358

**Verdict: all five PR head snapshots FAIL the four-family relay-decode parity matrix.**
Every failure traces to one of three named gaps in the router generation those heads carry — none of the five PRs
touches the relay decode path in its own diff. The control tree (the harness's home branch, with the PR #598 greedy
handoff fix) passes all four families in the same matrix.

## What was measured

For each PR head snapshot, the canonical relay-decode parity harness ran the full matrix on GitHub-hosted CPU
runners (`ubuntu-24.04`):

- four model families — **qwen3** (Qwen3-0.6B-Q8_0), **llama** (SmolLM2-135M-Instruct-Q8_0), **gemma3**
  (gemma-3-270m-it-Q8_0, `--swa-full`), **lfm2** (LFM2-350M-Q8_0);
- both KV cache types — **f16** and **q8_0**;
- both transports — **relay** (prefill KV slot file crosses the composer slot relay over loopback HTTP) and
  **shared** (both servers share one slot-save directory);
- prompts of 8/16/48 records (~150/~260/~800 tokens, straddling Gemma 3's 512-token sliding window), 4 prompts per
  size, 48 greedy output tokens, token-ID parity of the relay arm against the decode server's own greedy decode.

The harness is `tools/relay_decode_family_parity.py` + `tools/relay_decode_bench.py` **byte-identical** to
`g10/relay-decode-throughput` @ `b9cc954f` (git blob `f9dc60dd` / `0d719289`, verified identical in every graft
branch), llama.cpp **b13791** (sha256 `231c2c3a…`), models sha256-pinned. The harness contains no skip or xfail;
every cell must be token-exact for the family to pass.

Each PR was measured at its head commit by grafting the harness and a `workflow_dispatch`/`push`-triggered copy of
the matrix workflow onto it — **no production code was changed**:

| Probe branch | Graft commit | Parent = PR head |
|---|---|---|
| `g10-matrix/pr352` | `5d0b11d6` | `dd6cf660` (PR #352 head) |
| `g10-matrix/pr355` | `5a399e7f` | `5e2c584c` (PR #355 head) |
| `g10-matrix/pr356` | `cb48e91e` | `54b1a62e` (PR #356 head) |
| `g10-matrix/pr357` | `c72b85ee` | `22abb09d` (PR #357 head) |
| `g10-matrix/pr358` | `89b38a42` | `87f9cb50` (PR #358 head) |

CI runs: [pr352](https://github.com/joshuaswarren/neuralsplice/actions/runs/52560184646) ·
[pr355](https://github.com/joshuaswarren/neuralsplice/actions/runs/52560199287) ·
[pr356](https://github.com/joshuaswarren/neuralsplice/actions/runs/52560211582) ·
[pr357](https://github.com/joshuaswarren/neuralsplice/actions/runs/52560217468) ·
[pr358](https://github.com/joshuaswarren/neuralsplice/actions/runs/52560225469).
Control (harness home branch `g10/relay-decode-throughput` @ `83b1aaf5`, all four families pass):
[run 52549208982](https://github.com/joshuaswarren/neuralsplice/actions/runs/52549208982).

Per-cell counts are `exact/12` token-exact prompts out of 12 (4 prompts × 3 sizes). Raw per-cell `result.json`
files with full token IDs are in [`cells/`](cells/).

## Matrix

| PR | qwen3 | llama | gemma3 | lfm2 |
|---|---|---|---|---|
| [#352](https://github.com/joshuaswarren/neuralsplice/pull/352) | **FAIL** f16/relay 9/12 · f16/shared 9/12 · q8_0/relay 7/12 · q8_0/shared 7/12<br>gap: greedy-resume-handoff | **FAIL** f16/relay 9/12 · f16/shared 9/12 · q8_0/relay 5/12 · q8_0/shared 5/12<br>gap: greedy-resume-handoff | **FAIL** f16/relay 10/12 · f16/shared 10/12 · q8_0/relay 7/12 · q8_0/shared 7/12<br>gap: greedy-resume-handoff | **FAIL** f16/relay ERR · f16/shared ERR · q8_0/relay ERR · q8_0/shared ERR<br>gap: recurrent-checkpoint-rollback |
| [#355](https://github.com/joshuaswarren/neuralsplice/pull/355) | **FAIL** f16/relay ERR · f16/shared ERR · q8_0/relay ERR · q8_0/shared ERR<br>gap: native-reply-usage-parsing | **FAIL** f16/relay ERR · f16/shared ERR · q8_0/relay ERR · q8_0/shared ERR<br>gap: native-reply-usage-parsing | **FAIL** f16/relay ERR · f16/shared ERR · q8_0/relay ERR · q8_0/shared ERR<br>gap: native-reply-usage-parsing | **FAIL** f16/relay ERR · f16/shared ERR · q8_0/relay ERR · q8_0/shared ERR<br>gap: native-reply-usage-parsing |
| [#356](https://github.com/joshuaswarren/neuralsplice/pull/356) | **FAIL** f16/relay 11/12 · f16/shared 11/12 · q8_0/relay 7/12 · q8_0/shared 7/12<br>gap: greedy-resume-handoff | **FAIL** f16/relay 9/12 · f16/shared 9/12 · q8_0/relay 5/12 · q8_0/shared 5/12<br>gap: greedy-resume-handoff | **FAIL** f16/relay 10/12 · f16/shared 10/12 · q8_0/relay 7/12 · q8_0/shared 7/12<br>gap: greedy-resume-handoff | **FAIL** f16/relay ERR · f16/shared ERR · q8_0/relay ERR · q8_0/shared ERR<br>gap: recurrent-checkpoint-rollback |
| [#357](https://github.com/joshuaswarren/neuralsplice/pull/357) | **FAIL** f16/relay 9/12 · f16/shared 9/12 · q8_0/relay 7/12 · q8_0/shared 7/12<br>gap: greedy-resume-handoff | **FAIL** f16/relay 9/12 · f16/shared 9/12 · q8_0/relay 5/12 · q8_0/shared 5/12<br>gap: greedy-resume-handoff | **FAIL** f16/relay 10/12 · f16/shared 10/12 · q8_0/relay 7/12 · q8_0/shared 7/12<br>gap: greedy-resume-handoff | **FAIL** f16/relay ERR · f16/shared ERR · q8_0/relay ERR · q8_0/shared ERR<br>gap: recurrent-checkpoint-rollback |
| [#358](https://github.com/joshuaswarren/neuralsplice/pull/358) | **FAIL** f16/relay 9/12 · f16/shared 9/12 · q8_0/relay 7/12 · q8_0/shared 7/12<br>gap: greedy-resume-handoff | **FAIL** f16/relay 9/12 · f16/shared 9/12 · q8_0/relay 5/12 · q8_0/shared 5/12<br>gap: greedy-resume-handoff | **FAIL** f16/relay 10/12 · f16/shared 10/12 · q8_0/relay 7/12 · q8_0/shared 7/12<br>gap: greedy-resume-handoff | **FAIL** f16/relay ERR · f16/shared ERR · q8_0/relay ERR · q8_0/shared ERR<br>gap: recurrent-checkpoint-rollback |

## Named gaps

### 1. `greedy-resume-handoff` — qwen3, llama, gemma3 on PRs #352/#356/#357/#358

The pre-#598 router sends the decode server the **bare prompt** and throws away the prefill server's first token.
llama-server must compute at least one token, so it drops the last restored KV cell and computes that token in a
batch of its own; one server computes it inside the prompt's batch, whose kernels round differently, so greedy
output diverges. Measured exactly as PR #598's analysis predicted: relay and shared transports fail **identically**
(the transport is innocent — the counts match cell for cell), first divergence within the first few output tokens.
Fixed by PR #598 (commit `6b474be8`, greedy resume keeps the prefill server's first token), which is in none of the
five heads.

### 2. `recurrent-checkpoint-rollback` — lfm2 on all five PRs

LFM2's recurrent cache cannot drop one cell: it rolls back to a checkpoint, so the decode reuses fewer than
`prompt - 1` restored cells and the router refuses the split before any token is produced:

```
ValueError: the decode reused 131 of its 135 prompt tokens from the restored slot
```

All four cells (f16/q8_0 × relay/shared) fail the same way. Same root fix as gap 1 — the resume handoff lets the
decode server continue from prompt+token, so no cell ever needs to drop. Fixed by PR #598, absent here.

### 3. `native-reply-usage-parsing` — PR #355 only, all four families

PR #355's head is stacked on `fix/lease-every-worker`, an older router generation than the other four snapshots:
it reads the prompt size only from an OpenAI-style `usage` block, but llama.cpp's native `/completion` reply (the
surface the slot handoff uses) carries `tokens_evaluated` and no `usage` block. Every handoff errors before the
first token:

```
ValueError: the reply has no positive prompt_tokens: {}
```

The `_prompt_size` parser (present in #352/#356/#357/#358 and in main) fixed this. On top of it, #355 would still
hit gaps 1–2 like the others.

## Per-PR notes

- **None of the five PRs modifies `composer/src/hccomposer/router.py` in its own diff.** #352 and #358 touch
  `cli.py`/autosplit/recommend only; #355 touches `splice_cli`/native workers; #356/#357 touch native verify and
  vLLM test logging. The failures above are inherited from the router generation each head carries, not introduced
  by the PRs — the matrix is a measure of which generation each open PR sat on when the goal was written.
- PR bases are not all main: #352 is stacked on `17082/generation-from-isa`, #358 on `17082/auto-split`, #355 on
  `fix/lease-every-worker`; #356/#357 target main.
- As of this run all five PRs are closed (#352/#356/#357 merged, #355/#358 closed unmerged). The goal's "open PRs"
  list is a stale snapshot; the matrix was run at the recorded head commits regardless.
- q8_0 diverges more often on b13791 than PR #598's b13001 table showed for the later pre-fix main (12/12 there vs
  5/12–7/12 here): the exact-count difference is llama.cpp-build-dependent rounding, while the pass/fail verdict is
  stable. Exact counts can also move by ±1 prompt run to run (CPU batch rounding is thread-schedule dependent);
  no cell ever came back exact on these heads.
- The two stacked-base PRs (#352/#358) share the same router blob as #357 (`95d031d3`); #356 is `bbf3cb6d`, #355 is
  the older `fc91a8da` — the parity outcomes group exactly by router generation, not by PR topic.

## Reproduce

```sh
git fetch origin g10-matrix/pr352   # or pr355/pr356/pr357/pr358 — each is the PR head plus the measurement graft
git switch g10-matrix/pr352
# .github/workflows/relay-decode-matrix.yaml runs on push/workflow_dispatch, or locally:
python3 -m pytest -q tools/relay_decode_family_parity.py   # needs llama.cpp b13791 + the four pinned GGUFs
```
