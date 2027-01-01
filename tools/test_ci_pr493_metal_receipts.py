"""Offline tests for the PR #493 Metal split-K profiling receipt gate (G49)."""

from __future__ import annotations

import base64
import io
import json
import zipfile
from datetime import UTC, datetime, timedelta
from pathlib import Path
from urllib.request import Request

import pytest

import ci_pr493_metal_receipts as gate

ROOT = Path(__file__).resolve().parents[1]
WORKFLOW = ROOT / ".github/workflows/pr493-metal-receipts.yaml"

HEAD_SHA = "89ddbf8d70ca0385d9fa63a49930e5aed260ff72"
MERGE_SHA = "08409f548944055fd3114177023dad76c0ce7710"
OLD_SHA = "1e28ec2f90f4d87be84f131230dd33f015fe9a19"
NOW = datetime(2027, 1, 1, 19, 30, 0, tzinfo=UTC)

DECODE_METAL = """
#include <metal_stdlib>
// DECODE("commented_out_kernel", 128, 128, false)
#define DECODE(NAME, DK, DV, MLA) \\
    template [[host_name(NAME)]] kernel void decode_q8<DK, DV, MLA, false>();
DECODE("q8_gqa_serial", 128, 128, false)
DECODE("q8_mla_serial", 576, 512, true)
"""

VALID_CSV = (
    "kind,tokens,heads,kv_heads,baseline_gpu_ms,max_abs\n"
    "gqa,65536,8,2,17.298583,5.19587209e-08\n"
    "gqa,131072,8,2,31.580792,5.19587209e-08\n"
    "gqa,245760,8,2,56.443500,5.19587209e-08\n"
    "mla,65536,8,1,24.882875,1.03342851e-06\n"
    "mla,131072,8,1,50.085917,1.03342851e-06\n"
    "mla,245760,8,1,83.303250,1.03342851e-06\n"
)


def make_air(kernel: str, *, compile_error=None) -> str:
    return json.dumps({
        "backend": "local_xcrun_air",
        "chip": "m1_mini_8c",
        "compile_error": compile_error,
        "air_profile": {"function_name": kernel},
    })


def make_xray(kernel: str, *, schema: str = "coreglass/xray-report/v2") -> str:
    return json.dumps({
        "schema": schema,
        "tools": ["metal-xray:analyze"],
        "sources": [f"/tmp/{kernel}.air.json"],
        "attribution": [
            {"component": "gpu", "kernel": kernel, "src": f"/tmp/{kernel}.air.json", "value": 53}
        ],
    })


def make_artifact_zip(
    *,
    commit: str = HEAD_SHA,
    device: str = "device=Apple Paravirtual device\n",
    csv_text: str = VALID_CSV,
    kernels: tuple[str, ...] = ("q8_gqa_serial", "q8_mla_serial"),
    extra_files: dict[str, str] | None = None,
    air_overrides: dict[str, str] | None = None,
    xray_overrides: dict[str, str] | None = None,
) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("commit.txt", commit + "\n")
        zf.writestr("device.txt", device)
        zf.writestr("baseline.csv", csv_text)
        for kernel in kernels:
            zf.writestr(f"{kernel}.air.json", (air_overrides or {}).get(kernel, make_air(kernel)))
            zf.writestr(
                f"{kernel}.coreglass-xray.json",
                (xray_overrides or {}).get(kernel, make_xray(kernel)),
            )
        for name, content in (extra_files or {}).items():
            zf.writestr(name, content)
    return buf.getvalue()


class FakeAPI:
    def __init__(
        self,
        *,
        created_at: datetime | None = None,
        expired: bool = False,
        zip_bytes: bytes | None = None,
        decode_metal: str = DECODE_METAL,
        head_sha: str = HEAD_SHA,
        merge_parents: list[str] | None = None,
        run_head_sha: str | None = None,
        pr_files: list[str] | None = None,
    ) -> None:
        self.head_sha = head_sha
        self.run_head_sha = run_head_sha or head_sha
        self.created_at = created_at or (NOW - timedelta(hours=2))
        self.expired = expired
        self.zip_bytes = zip_bytes if zip_bytes is not None else make_artifact_zip(commit=head_sha)
        self.decode_metal = decode_metal
        self.merge_parents = merge_parents if merge_parents is not None else [OLD_SHA, head_sha]
        self.pr_files = pr_files if pr_files is not None else list(gate.REQUIRED_PR_FILES)

    def get_json(self, path: str):
        repo = gate.DEFAULT_REPO
        if path == f"/repos/{repo}/pulls/493":
            return {
                "number": 493,
                "state": "open",
                "head": {"sha": self.head_sha, "ref": "codex/metal-quantized-splitk"},
            }
        if path == f"/repos/{repo}/pulls/493/files?per_page=100":
            return [{"filename": name} for name in self.pr_files]
        if path == f"/repos/{repo}/contents/{gate.DECODE_METAL_PATH}?ref={self.head_sha}":
            return {"content": base64.b64encode(self.decode_metal.encode()).decode()}
        if path == (
            f"/repos/{repo}/actions/workflows/{gate.DEFAULT_WORKFLOW}"
            f"/runs?head_sha={self.head_sha}&status=success&per_page=20"
        ):
            return {
                "workflow_runs": [
                    {
                        "id": 53190000001,
                        "head_sha": self.run_head_sha,
                        "conclusion": "success",
                        "created_at": self.created_at.strftime("%Y-%m-%dT%H:%M:%SZ"),
                        "html_url": f"https://github.com/{repo}/actions/runs/53190000001",
                    }
                ]
            }
        if path == f"/repos/{repo}/actions/runs/53190000001/artifacts?per_page=100":
            return {
                "artifacts": [
                    {
                        "id": 18200000001,
                        "name": gate.DEFAULT_ARTIFACT,
                        "expired": self.expired,
                        "created_at": self.created_at.strftime("%Y-%m-%dT%H:%M:%SZ"),
                    }
                ]
            }
        if path == f"/repos/{repo}/commits/{MERGE_SHA}":
            return {"sha": MERGE_SHA, "parents": [{"sha": sha} for sha in self.merge_parents]}
        if path == f"/repos/{repo}/commits/{OLD_SHA}":
            return {"sha": OLD_SHA, "parents": [{"sha": "0" * 40}]}
        raise AssertionError(f"unexpected API path: {path}")

    def get_bytes(self, path: str) -> bytes:
        assert path == f"/repos/{gate.DEFAULT_REPO}/actions/artifacts/18200000001/zip"
        return self.zip_bytes


def test_fresh_exact_head_receipt_passes():
    api = FakeAPI(created_at=NOW - timedelta(hours=1, minutes=30))
    result = gate.verify_pr_receipts(api, now=NOW)
    assert result["status"] == "fresh"
    assert result["head_sha"] == HEAD_SHA
    assert result["commit_match"] == "exact_head"
    assert result["kernels_verified"] == ["q8_gqa_serial", "q8_mla_serial"]
    assert result["baseline_rows"] == 6
    assert result["age_hours"] == 1.5


def test_fresh_merge_commit_with_pr_head_parent_passes():
    api = FakeAPI(
        created_at=NOW - timedelta(hours=12),
        zip_bytes=make_artifact_zip(commit=MERGE_SHA),
        merge_parents=["1" * 40, HEAD_SHA],
    )
    result = gate.verify_pr_receipts(api, now=NOW)
    assert result["status"] == "fresh"
    assert result["commit_match"] == "merge_parent"
    assert result["receipt_commit"] == MERGE_SHA


def test_stale_receipt_over_72_hours_fails():
    api = FakeAPI(created_at=NOW - timedelta(hours=72, minutes=1))
    with pytest.raises(gate.StaleReceipt, match="72"):
        gate.verify_pr_receipts(api, now=NOW)


def test_future_timestamp_fails():
    api = FakeAPI(created_at=NOW + timedelta(hours=1))
    with pytest.raises(gate.StaleReceipt, match="future"):
        gate.verify_pr_receipts(api, now=NOW)


def test_expired_artifact_fails():
    api = FakeAPI(expired=True)
    with pytest.raises(gate.StaleReceipt, match="expired|unexpired|artifact"):
        gate.verify_pr_receipts(api, now=NOW)


def test_unrelated_old_commit_in_receipt_fails():
    api = FakeAPI(zip_bytes=make_artifact_zip(commit=OLD_SHA))
    with pytest.raises(gate.StaleReceipt, match="does not reference PR #493 head"):
        gate.verify_pr_receipts(api, now=NOW)


def test_new_splitk_kernel_without_receipt_fails():
    updated_metal = DECODE_METAL + '\nDECODE("q8_gqa_splitk", 128, 128, false)\n'
    api = FakeAPI(decode_metal=updated_metal)
    with pytest.raises(gate.StaleReceipt, match="q8_gqa_splitk"):
        gate.verify_pr_receipts(api, now=NOW)


def test_air_compile_error_fails():
    bad_zip = make_artifact_zip(
        air_overrides={"q8_gqa_serial": make_air("q8_gqa_serial", compile_error="syntax error")}
    )
    api = FakeAPI(zip_bytes=bad_zip)
    with pytest.raises(gate.StaleReceipt, match="compile_error"):
        gate.verify_pr_receipts(api, now=NOW)


def test_invalid_baseline_csv_error_bound_fails():
    bad_csv = VALID_CSV.replace("5.19587209e-08", "0.5", 1)
    api = FakeAPI(zip_bytes=make_artifact_zip(csv_text=bad_csv))
    with pytest.raises(gate.StaleReceipt, match="max_abs"):
        gate.verify_pr_receipts(api, now=NOW)


def test_redirect_handler_strips_authorization_cross_host():
    handler = gate._NoCrossHostAuthRedirect()
    req = Request(
        "https://api.github.com/repos/joshuaswarren/neuralsplice/actions/artifacts/1/zip",
        headers={"Authorization": "Bearer secret-token", "Accept": "application/vnd.github+json"},
    )
    redirected = handler.redirect_request(
        req,
        None,
        302,
        "Found",
        {},
        "https://pipelinesghubeus1.actions.githubusercontent.com/blob?sig=abc",
    )
    assert redirected is not None
    assert redirected.get_header("Authorization") is None


def test_cli_returns_1_on_stale_and_0_on_fresh(monkeypatch, capsys):
    stale = FakeAPI(created_at=NOW - timedelta(hours=73))
    monkeypatch.setattr(gate, "_build_client", lambda: stale)
    monkeypatch.setattr(gate, "_utc_now", lambda: NOW)
    assert gate.main(["--pr", "493"]) == gate.STALE
    assert "stale" in capsys.readouterr().err.lower()

    fresh = FakeAPI(created_at=NOW - timedelta(hours=1))
    monkeypatch.setattr(gate, "_build_client", lambda: fresh)
    assert gate.main(["--pr", "493"]) == gate.OK
    payload = json.loads(capsys.readouterr().out)
    assert payload["status"] == "fresh"
    assert payload["pr"] == 493


def test_workflow_contract():
    text = WORKFLOW.read_text(encoding="utf-8")
    assert "tools/ci_pr493_metal_receipts.py" in text
    assert "actions: read" in text
    assert "pull-requests: read" in text
    assert "contents: read" in text
    assert "--pr 493" in text
    assert "--max-age-hours 72" in text
