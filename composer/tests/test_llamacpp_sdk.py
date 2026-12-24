"""Tests for hccomposer.llamacpp_sdk — `splice install llamacpp`."""

import io
import subprocess
from pathlib import Path

import pytest

from hccomposer import llamacpp_sdk


def make_llama(tmp_path: Path) -> Path:
    """A minimal fake llama.cpp checkout at the pinned layout."""
    llama = tmp_path / "llama.cpp"
    (llama / "include").mkdir(parents=True)
    (llama / "include/llama.h").write_text("old\n")
    subprocess.run(["git", "init", "-q"], cwd=llama, check=True)
    subprocess.run(["git", "add", "-A"], cwd=llama, check=True)
    subprocess.run(
        ["git", "-c", "core.hooksPath=/dev/null", "-c", "commit.gpgsign=false",
         "-c", "user.email=t@t", "-c", "user.name=t",
         "commit", "-qm", "init"], cwd=llama, check=True)
    return llama


def make_root(tmp_path: Path, patch_text: str) -> Path:
    """A fake NeuralSplice checkout root carrying the llamacpp patch."""
    root = tmp_path / "repo"
    (root / "layer-splice/native").mkdir(parents=True)
    (root / "composer").mkdir()
    (root / llamacpp_sdk.PATCH).write_text(patch_text)
    return root


PATCH = """\
diff --git a/include/llama.h b/include/llama.h
--- a/include/llama.h
+++ b/include/llama.h
@@ -1 +1 @@
-old
+new
"""


def test_plan_reports_patch_state_and_commands(tmp_path):
    llama = make_llama(tmp_path)
    root = make_root(tmp_path, PATCH)
    plan = llamacpp_sdk.plan(llama, root, build=llama / "build-ls",
                             cuda=True, cuda_arch="86", jobs=4)
    assert plan["patch_state"] == "clean"
    assert plan["already_applied"] is False
    assert plan["patch"] == llamacpp_sdk.PATCH
    configure, build, make = plan["commands"]
    assert configure[:2] == ["cmake", "-S"] and "-DGGML_CUDA=ON" in configure
    assert "-DCMAKE_CUDA_ARCHITECTURES=86" in configure
    assert build[1:3] == ["--build", str(llama / "build-ls")]
    assert "llama-common" in build and "llama-server" in build
    assert make[0] == "make" and "ls-worker-llamacpp" in make and "ls-tokenizer" in make
    assert f"LLAMA_SRC={llama}" in make and f"LLAMA_BUILD={llama / 'build-ls'}" in make


def test_install_dry_run_reports_without_applying(tmp_path):
    llama = make_llama(tmp_path)
    root = make_root(tmp_path, PATCH)
    plan, rc = llamacpp_sdk.install(llama, root=root, dry_run=True)
    assert rc == 0 and plan["dry_run"] is True
    assert plan["patch_state"] == "clean"
    assert any("not the verified" in n for n in plan["notes"])  # unpinned HEAD
    assert (llama / "include/llama.h").read_text() == "old\n"


def test_install_applies_patch_and_builds(tmp_path):
    llama = make_llama(tmp_path)
    root = make_root(tmp_path, PATCH)
    ran = []
    plan, rc = llamacpp_sdk.install(
        llama, root=root, cuda_arch_arg="86",
        run=lambda argv, cwd, t: ran.append(list(map(str, argv))))
    assert rc == 0
    assert (llama / "include/llama.h").read_text() == "new\n"
    assert plan["applied"] == [llamacpp_sdk.PATCH]
    kinds = [a[0] for a in ran]
    assert kinds == ["cmake", "cmake", "make"]
    assert "llama-server" in ran[1] and "ls-worker-llamacpp" in ran[2]


def test_install_reports_a_build_tool_that_cannot_start(tmp_path):
    def run(argv, cwd, timeout_s):
        raise PermissionError(13, "Permission denied", argv[0])

    err = io.StringIO()
    _plan, rc = llamacpp_sdk.install(
        make_llama(tmp_path), root=make_root(tmp_path, PATCH), cuda_arch_arg="86", run=run, err=err)
    assert rc == 4
    assert "Permission denied: 'cmake'" in err.getvalue()


def test_install_is_idempotent(tmp_path):
    llama = make_llama(tmp_path)
    root = make_root(tmp_path, PATCH)
    llamacpp_sdk.install(llama, root=root, no_build=True)
    plan, rc = llamacpp_sdk.install(llama, root=root, run=lambda *a: None)
    assert rc == 0
    assert plan["applied"] == []
    assert plan["already_applied"] is True


def test_install_conflict_refuses(tmp_path):
    llama = make_llama(tmp_path)
    root = make_root(tmp_path, PATCH)
    (llama / "include/llama.h").write_text("changed\n")
    plan, rc = llamacpp_sdk.install(
        llama, root=root,
        run=lambda *a: pytest.fail("no build on conflict"))
    assert rc == 3 and plan["applied"] == []


def test_install_rejects_non_checkout(tmp_path):
    not_llama = tmp_path / "elsewhere"
    not_llama.mkdir()
    plan, rc = llamacpp_sdk.install(not_llama, root=tmp_path)
    assert rc == 2 and plan is None


def test_install_rejects_missing_patch(tmp_path):
    llama = make_llama(tmp_path)
    root = tmp_path / "repo"
    (root / "layer-splice/native").mkdir(parents=True)
    (root / "composer").mkdir()
    plan, rc = llamacpp_sdk.install(llama, root=root)
    assert rc == 2 and plan is None


def test_no_build_skips_commands(tmp_path):
    llama = make_llama(tmp_path)
    root = make_root(tmp_path, PATCH)
    plan, rc = llamacpp_sdk.install(
        llama, root=root, no_build=True,
        run=lambda *a: pytest.fail("no build with --no-build"))
    assert rc == 0
    assert plan["applied"] == [llamacpp_sdk.PATCH]


def test_with_nvcc_and_no_gpu_to_ask_llamacpp_picks_its_own_architectures(tmp_path, monkeypatch):
    monkeypatch.setattr(llamacpp_sdk.shutil, "which", lambda name: "/x/nvcc" if name == "nvcc" else None)
    cuda, arch = llamacpp_sdk.cuda_enabled(None)
    assert (cuda, arch) == (True, "")
    configure = llamacpp_sdk.plan(make_llama(tmp_path), tmp_path, build=tmp_path / "b",
                                  cuda=cuda, cuda_arch=arch, jobs=1)["commands"][0]
    assert "-DGGML_CUDA=ON" in configure and "-UCMAKE_CUDA_ARCHITECTURES" in configure
    assert not any(a.startswith("-DCMAKE_CUDA_ARCHITECTURES") for a in configure)


def test_cuda_enabled_values(monkeypatch):
    assert llamacpp_sdk.cuda_enabled("off") == (False, "")
    assert llamacpp_sdk.cuda_enabled("none") == (False, "")
    assert llamacpp_sdk.cuda_enabled("86") == (True, "86")
    assert llamacpp_sdk.cuda_enabled("12.0") == (True, "120")
    monkeypatch.setattr(llamacpp_sdk.shutil, "which", lambda _n: None)
    assert llamacpp_sdk.cuda_enabled(None) == (False, "")


def test_cli_dry_run(tmp_path, capsys, monkeypatch):
    llama = make_llama(tmp_path)
    from hccomposer import cli
    monkeypatch.setattr(llamacpp_sdk, "install",
                        lambda src, **kw: ({"llama": str(src), "dry_run": True}, 0))
    rc = cli.main(["install", "llamacpp", "--llamacpp-src", str(llama), "--dry-run"])
    assert rc == 0
    assert "llama" in capsys.readouterr().out


def test_cli_requires_src(tmp_path, monkeypatch, capsys):
    from hccomposer import cli
    monkeypatch.delenv("LLAMA_SRC", raising=False)
    rc = cli.main(["install", "llamacpp"])
    assert rc == 2
    assert "LLAMA_SRC" in capsys.readouterr().err


def test_plan_cuda_off_disables_ggml_cuda_explicitly(tmp_path):
    """A reused build dir keeps GGML_CUDA=ON in CMakeCache.txt; --cuda-arch
    off must pass -DGGML_CUDA=OFF or the "CPU" build still compiles CUDA."""
    llama = make_llama(tmp_path)
    root = make_root(tmp_path, PATCH)
    plan = llamacpp_sdk.plan(llama, root, build=llama / "build-ls",
                             cuda=False, cuda_arch="", jobs=4)
    configure = plan["commands"][0]
    assert "-DGGML_CUDA=OFF" in configure
    assert "-DGGML_CUDA=ON" not in configure
    assert not any("CUDA_ARCHITECTURES" in str(a) for a in configure)
