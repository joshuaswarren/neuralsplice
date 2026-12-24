"""CPU-only checks for the Strata SDK patch; no Strata checkout or CUDA needed."""

import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
PATCH = "layer-splice/native/strata-q4-qualia-gdn.patch"
HEADER = "engine/src/q4lite/q4_gdn_qualia.cuh"


def test_qualia_patch_is_installed_and_wired_to_the_existing_prefill_build():
    installer = (ROOT / "composer/src/hccomposer/strata_sdk.py").read_text()
    assert f'("{PATCH}",' in installer
    patch = (ROOT / PATCH).read_text()
    assert f"+++ b/{HEADER}" in patch
    assert "+++ b/engine/src/q4lite/q4_gdn.cu" in patch
    assert '#include "q4_gdn_qualia.cuh"' in patch
    assert "qualia_gdn::split<<<s.hv, qualia_gdn::kThreads, qualia_gdn::kSharedBytes, stream>>>" in patch
    assert "out_norm_kernel<<<N * s.hv, S, 0, stream>>>" in patch
    assert "qualia_gdn::setup_route(setup, cudaSuccess, cudaErrorInvalidValue, cudaErrorNotSupported)" in patch


@pytest.mark.parametrize("compiler_flags", [[], ["-DSTRATA_USE_HIP", "-D__CUDACC__"]], ids=["host", "hip-guard"])
def test_qualia_cpu_dispatch_and_four_lane_layout(tmp_path, compiler_flags):
    cxx = shutil.which("c++")
    if cxx is None:
        pytest.skip("C++ compiler unavailable")
        return
    subprocess.run(["git", "apply", f"--include={HEADER}", str(ROOT / PATCH)], cwd=tmp_path, check=True)
    source = tmp_path / "layout.cpp"
    source.write_text(f'#include "{HEADER}"\n' + r'''
#include <array>
#include <cassert>
#include <cmath>
using namespace strata::q4lite::qualia_gdn;

int main() {
    static_assert(kThreads == 512 && kSharedBytes == 81920);
    static_assert(eligible(true, 8, 0, 128, 8, 16, 64, false, kSharedBytes));
    static_assert(!eligible(false, 8, 0, 128, 8, 16, 64, false, kSharedBytes));
    static_assert(!eligible(true, 8, 6, 128, 8, 16, 64, false, kSharedBytes));
    static_assert(!eligible(true, 9, 0, 128, 8, 16, 64, false, kSharedBytes));
    static_assert(!eligible(true, 8, 0, 128, 8, 16, 63, false, kSharedBytes));
    static_assert(!eligible(true, 8, 0, 128, 8, 16, 64, true, kSharedBytes));
    static_assert(!eligible(true, 8, 0, 64, 8, 16, 64, false, kSharedBytes));
    static_assert(!eligible(true, 8, 0, 128, 0, 16, 64, false, kSharedBytes));
    static_assert(!eligible(true, 8, 0, 128, 7, 16, 64, false, kSharedBytes));
    static_assert(!eligible(true, 8, 0, 128, 8, 16, 64, false, kSharedBytes - 1));
    static_assert(!eligible(true, 8, 0, 128, 8, 16, INT_MAX, false, kSharedBytes));
    static_assert(setup_route(0, 0, 1, 2) == SetupRoute::split);
    static_assert(setup_route(1, 0, 1, 2) == SetupRoute::baseline);
    static_assert(setup_route(2, 0, 1, 2) == SetupRoute::baseline);
    static_assert(setup_route(3, 0, 1, 2) == SetupRoute::error);

    std::array<bool, 128 * 128> seen{};
    for (int t = 0; t < kThreads; ++t) {
        assert(row(t ^ 8) == row(t) && row(t ^ 16) == row(t));
        assert(quarter(t ^ 8) == (quarter(t) ^ 1));
        assert(quarter(t ^ 16) == (quarter(t) ^ 2));
        for (int j = 0; j < kSlice; ++j) {
            const int col = quarter(t) * kSlice + j;
            const auto idx = state_index(col, 0, 1, row(t));
            assert(idx < seen.size() && !seen[idx]);
            seen[idx] = true;
            assert(state_index(col, 2, 3, row(t)) == static_cast<std::size_t>((col * 3 + 2) * 128 + row(t)));
            assert(staged_index(col) == j * 4 + quarter(t));
        }
    }
    for (bool visited : seen) assert(visited);
    assert(advance(2.0f, 0.5f, -0.75f, 0.25f) == 0.8125f);
}
''')
    exe = tmp_path / "layout"
    subprocess.run([cxx, "-std=c++17", "-Wall", "-Wextra", "-Werror", *compiler_flags, str(source), "-o", str(exe)],
                   check=True, timeout=120)
    subprocess.run([str(exe)], check=True, timeout=30)


@pytest.mark.skipif(shutil.which("c++") is None, reason="C++ compiler unavailable")
def test_split_recurrence_cpu_reference_and_resumed_tail(tmp_path):
    subprocess.run(["git", "apply", f"--include={HEADER}", str(ROOT / PATCH)], cwd=tmp_path, check=True, timeout=30)
    exe = tmp_path / "recurrence"
    source = ROOT / "tools/qualia_gdn_cpu_reference.cpp"
    subprocess.run(["c++", "-std=c++17", "-O2", "-Wall", "-Wextra", "-Werror", "-I", str(tmp_path), str(source), "-o", str(exe)],
                   check=True, timeout=120)
    subprocess.run([str(exe)], check=True, timeout=30)
