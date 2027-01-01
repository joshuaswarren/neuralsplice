# RTX 3090 retest suite: pass on main at 0847d79d, zero failing checks

2027-01-01 · G33 receipt

## Result

**PASS.** The full RTX 3090 external retest suite executed against `main` at
`0847d79d8fea12b269a1a269a7c50c1ebefaac1e` with **zero failing checks** and
exit 0. That commit is newer than `b7d047b62`, the commit this run was
requested against (`b7d047b62` is an ancestor of the run head). Exit codes are
read literally: 0 passed.

## What ran

The suite is `.github/workflows/rtx-3090-retest.yaml` ("RTX 3090 external
retest"), the suite this repository runs on every push to `main`, on every
pull request, and on a schedule. `tools/rtx3090_retest_local.py` ran the same
jobs locally from the current main head and wrote this receipt:

```sh
GITHUB_TOKEN=$(gh auth token) python3 tools/rtx3090_retest_local.py \
  --out receipts/2027-01-01-rtx3090-retest-suite/receipt.json
```

- Schema `rtx3090-retest-local/1`, started 2027-01-01T03:32:41Z, status
  `pass`, `error: null`.
- Job `no-open-retest` (`tools/ci_rtx3090_retest.py`): exit code 0, status
  `pass`. The REST list and the search index agree that no open issue or
  pull request carries the `rtx-3090-retest` label (`open: []`, saved in
  `no-open-retest.report.json`), and the clean answer was re-checked after
  the 15 s settle before the gate passed.
- The runner reads the workflow and every job script from the main head
  commit into a fresh tree, so nothing from the local checkout could pass or
  fail the checks. (The GPU matrix of `docs/rtx3090-retest.md`,
  `tools/verify_rtx3090_matrix.py`, needs the physical 3090 card; the suite
  this repo defines for main and PRs is the workflow above.)

## Build SHAs

| artefact | SHA |
|---|---|
| repo commit (main head, the build the suite ran against) | `0847d79d8fea12b269a1a269a7c50c1ebefaac1e` |
| suite workflow blob at that commit | `3d947566905804d288844c7b8430c662c8814a6f` |
| `tools/ci_rtx3090_retest.py` blob at that commit | `57a4b2addba10875f94e7054d8d069c67d9ea110` |
| `tools/rtx3090_retest_local.py` blob (identical at run head and in the checkout that invoked it) | `7fb02b95e0e0ec56d3f4e64d141c2b6a0384f957` |

## CI corroboration

The same suite ran green on the same commit in the merge push that carried
it: run [53081656543](https://github.com/joshuaswarren/neuralsplice/actions/runs/53081656543)
(`completed/success`, 2027-01-01T03:22:21Z, head `0847d79d`).

## What this receipt does not show

The suite's scope is the open-work gate on `main`. The external report
itself (gist `wjarka/2b59912554fb0513dc6a6a2a01677413`, revision
`889b0aff`) still reads **FAIL** and is not closed or re-baselined by this
receipt:

- the regression monitor (`rtx-3090-retest-monitor.yaml`) exits 1 on every
  poll: revision `889b0aff` has no open fix PR (last run
  2027-01-01T00:52:33Z);
- the escalation workflow (`rtx-3090-retest-escalate.yaml`, merged in #609)
  opened no tracker: its merge-push run
  [53081656596](https://github.com/joshuaswarren/neuralsplice/actions/runs/53081656596)
  failed with `Cannot verify RTX 3090 retest: HTTP 403 reading gist
  2b59912554fb0513dc6a6a2a01677413` (exit 2, nothing written). The gist is
  publicly readable from an unauthenticated client, so the 403 looks
  transient rather than a permission problem;
- correspondingly, no open issue or PR carries `rtx-3090-retest`, which is
  exactly the state the passing gate above reports.

Per `docs/rtx3090-retest.md` the external report stays open with its
evidence until a fix lands and a clean retest closes it. This receipt
records only that the suite itself was executed on `main` with zero failing
checks.

## Files

- `receipt.json` — the structured receipt (schema `rtx3090-retest-local/1`),
  verbatim output of the runner.
- `no-open-retest.report.json` — the gate's own verdict, as passed with
  `--report` inside the run.
