#!/usr/bin/env bash
# Lay out receipts/2026-12-29-g24-sparse-spec-cpu from the sparse-spec-bench artifacts of one CI run.
#   RUN=<id> tools/collect_g24_receipt.sh <dir-with-sparse-spec-bench-* />
# Each artifact dir holds bench/ from the job: report.json, door-stats.json, worker.log, stock-server.log.
set -euo pipefail
run=$1; src=$2
here=$(cd "$(dirname "$0")/.." && pwd)
out="$here/receipts/2026-12-29-g24-sparse-spec-cpu"
for mode in combined lease-only; do
  for fam in qwen3 lfm3 gemma4; do
    from="$src/sparse-spec-bench-$mode-$fam"
    [ -f "$from/report.json" ] || { echo "skip $mode/$fam (no report)"; continue; }
    mkdir -p "$out/$mode/$fam"
    cp "$from/report.json" "$out/$mode/$fam/report.json"
    [ -f "$from/door-stats.json" ] && cp "$from/door-stats.json" "$out/$mode/$fam/door-stats.json"
    grep -E 'ls-worker-llamacpp: (model=|verify_limit|in-worker drafter|managed economics)' "$from/worker.log" \
      | sed 's/^.*ls-worker-llamacpp: /ls-worker-llamacpp: /' | sort -u > "$out/$mode/$fam/worker-lines.log" || true
  done
done
cat > "$out/run.json" <<EOF
{"workflow": "sparse-spec-bench", "run_id": $run,
 "url": "https://github.com/joshuaswarren/neuralsplice/actions/runs/$run",
 "llama_commit": "fb8774a79f7138415cb6d48d5fc85c632bfcdc0f",
 "corpus": "docs/BENCHMARKS.md", "gen": 64, "requests": 4, "superblocks": 2,
 "combined_worker_env": {"LS_VERIFY_LIMIT": "1", "LS_ECON_OFF": "1"},
 "prefix": {"qwen3": 2048, "lfm3": 2048, "gemma4": 4096}}
EOF
python3 "$here/tools/render_sparse_spec.py" "$out"/combined/*/report.json
