#!/usr/bin/env bash
# Collect a separate receipt for each sparse-spec-bench CI run without overwriting earlier evidence.
#   RUN=<id> tools/collect_g24_receipt.sh <dir-with-sparse-spec-bench-* />
# Each artifact dir holds bench/ from the job: report.json, door-stats.json, worker.log, stock-server.log.
set -euo pipefail
run=${RUN:?set RUN to the Actions run ID}; src=${1:?pass the downloaded artifacts directory}
[[ $run =~ ^[0-9]+$ ]] || { echo "invalid run ID" >&2; exit 1; }
here=$(cd "$(dirname "$0")/.." && pwd)
out="$here/receipts/g24-sparse-spec-cpu-$run"
for mode in combined lease-only; do
  for fam in qwen3 lfm3 gemma4; do
    from="$src/sparse-spec-bench-$mode-$fam"
    [ -f "$from/report.json" ] || { echo "missing report: $mode/$fam" >&2; exit 1; }
    mkdir -p "$out/$mode/$fam"
    cp "$from/report.json" "$out/$mode/$fam/report.json"
    [ -f "$from/door-stats.json" ] && cp "$from/door-stats.json" "$out/$mode/$fam/door-stats.json"
    grep -E 'ls-worker-llamacpp: (model=|cpu_prefill_logits|verify_limit|in-worker drafter|managed economics)' "$from/worker.log" \
      | sed 's/^.*ls-worker-llamacpp: /ls-worker-llamacpp: /' | sort -u > "$out/$mode/$fam/worker-lines.log" || true
  done
done
python3 - "$out" "$run" <<'PY'
import json
import sys
from pathlib import Path

out, run = Path(sys.argv[1]), int(sys.argv[2])
workloads = {p.parent.name: json.loads(p.read_text())["workload"] for p in (out / "combined").glob("*/report.json")}
meta = {"workflow": "sparse-spec-bench", "run_id": run,
        "url": f"https://github.com/joshuaswarren/neuralsplice/actions/runs/{run}",
        "llama_commit": "fb8774a79f7138415cb6d48d5fc85c632bfcdc0f",
        "combined_worker_env": {"LS_VERIFY_LIMIT": "1", "LS_ECON_OFF": "1"},
        "combined_workloads": workloads}
(out / "run.json").write_text(json.dumps(meta, indent=2, sort_keys=True) + "\n")
PY
python3 "$here/tools/render_sparse_spec.py" "$out"/combined/*/report.json
