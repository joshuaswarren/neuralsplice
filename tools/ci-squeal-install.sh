#!/usr/bin/env bash
# Unpack the pinned Squeal CLI for CI. Headless install: install.sh exits 1
# when no harness CLI is on the PATH, so CI uses the plugin bundle from the
# pinned source archive directly (same approach as darkhorse/remnic).
# Checksum first; all artifacts live under the per-run RUNNER_TEMP dir.
# SQUEAL_CACHE_DIR (set by the workflow, backed by actions/cache keyed on the
# pin) skips the ~35s download+extract on warm runners; .ci-ok marks a fully
# verified unpack so a partial cache never passes.
set -euo pipefail

: "${SQUEAL_PIN_SHA256:?set the pin in the workflow env}"
: "${GITHUB_RUN_ID:?}"

work="${SQUEAL_CACHE_DIR:-${RUNNER_TEMP:?}/squeal-$GITHUB_RUN_ID}"
squeal_dir="$work/squeal-squeal-v0.2.0-beta.265"
cli="$squeal_dir/plugins/claude-code/dist/cli/squeal.mjs"

if [ ! -f "$squeal_dir/.ci-ok" ] || [ ! -f "$cli" ]; then
  mkdir -p "$work"
  curl -fsSL -o "$work/squeal.tar.gz" \
    "https://github.com/hearsay-tools/squeal/archive/refs/tags/squeal--v0.2.0-beta.265.tar.gz"
  (cd "$work" && printf '%s *%s\n' "$SQUEAL_PIN_SHA256" squeal.tar.gz | sha256sum -c)
  tar -xzf "$work/squeal.tar.gz" -C "$work"
  node "$cli" --version | grep -Fx "0.2.0-beta.265"
  touch "$squeal_dir/.ci-ok"
else
  node "$cli" --version | grep -Fx "0.2.0-beta.265"
fi

echo "SQUEAL_DIR=$squeal_dir" >> "$GITHUB_ENV"
echo "SQUEAL_CLI=$cli" >> "$GITHUB_ENV"
