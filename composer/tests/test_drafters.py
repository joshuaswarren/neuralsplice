"""Discover from real card shapes, without contacting the Hub or downloading weights."""

import io
import json
from urllib.parse import parse_qs, urlsplit

import pytest

from hccomposer import drafters

BASE = "thinkingmachines/Inkling-2-Mini"
DRAFT = "RedHatAI/Inkling-2-Mini-speculator.dflash2"
MIRROR = f"tags:\n- gguf\n- quantized\nbase_model:\n- {BASE}"
CARD = f"base_model_relation: drafter\nbase_model: {BASE}\ntags:\n  - dflash2"


@pytest.fixture(autouse=True)
def cache(tmp_path, monkeypatch):
    monkeypatch.setenv("HF_HUB_CACHE", str(tmp_path))
    monkeypatch.delenv("HF_HUB_OFFLINE", raising=False)
    monkeypatch.setattr(drafters.urllib.request, "urlopen", lambda *_a, **_k: pytest.fail("unexpected Hub call"))


def _snapshot(root, repo, fields, rev="pin"):
    folder = root / ("models--" + repo.replace("/", "--")) / "snapshots" / rev
    folder.mkdir(parents=True)
    if fields:
        (folder / "README.md").write_text(f"---\n{fields}\n---\n")
    return folder


def test_pinned_mirror_and_quantized_child_with_blob_symlinks(tmp_path):
    mirror = _snapshot(tmp_path, "ggml-org/Inkling-2-Mini-GGUF", MIRROR)
    target = mirror / "target.gguf"
    blob = tmp_path / "blob"
    blob.touch()
    target.symlink_to(blob)
    primary = _snapshot(tmp_path, DRAFT, CARD) / "bf16.gguf"
    primary.symlink_to(blob)
    child = _snapshot(tmp_path, DRAFT + "-FP8", f"base_model_relation: quantized\nbase_model: {DRAFT}") / "fp8.gguf"
    child.touch()
    _snapshot(tmp_path, "owner/finetune", f"base_model: {DRAFT}\ntags: [fine-tune]").joinpath("bad.gguf").touch()
    paths = {row["gguf"] for row in drafters.discover(target)}
    assert paths == {str(primary), str(child)}


@pytest.mark.parametrize("revision, relation, matches", [
    ("a" * 40, "quantized", True),
    ("b" * 40, "quantized", False),
    ("a" * 40, "finetune", False),
])
def test_gguf_only_snapshot_requires_pinned_quantization(tmp_path, monkeypatch, revision, relation, matches):
    repo = "unsloth/Inkling-2-Mini-GGUF"
    target = _snapshot(tmp_path, repo, "", "a" * 40) / "target.gguf"
    target.touch()
    local = _snapshot(tmp_path, DRAFT, CARD) / "local.gguf"
    local.touch()

    def response(url, timeout):
        if "/revision/" in url:
            assert urlsplit(url).path == f"/api/models/{repo}/revision/" + "a" * 40
            data = {"id": repo, "sha": revision, "cardData": {"base_model": [BASE]},
                    "tags": ["gguf", f"base_model:{relation}:{BASE}"]}
            return io.BytesIO(json.dumps(data).encode())
        return io.BytesIO(b"[]")

    monkeypatch.setattr(drafters.urllib.request, "urlopen", response)
    assert [r["gguf"] for r in drafters.discover(target)] == ([str(local)] if matches else [])
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    assert drafters.discover(target) == []
    assert drafters.discover(target, hf_repo=BASE)[0]["gguf"] == str(local)


def test_conflicting_revision_does_not_inherit_a_matching_card(tmp_path):
    a = _snapshot(tmp_path, DRAFT, CARD, "a") / "draft.gguf"
    b = _snapshot(tmp_path, DRAFT, CARD, "b") / "draft.gguf"
    wrong = _snapshot(tmp_path, DRAFT, CARD.replace(BASE, "other/model"), "c") / "wrong.gguf"
    for p in (a, b, wrong):
        p.touch()
    assert {row["gguf"] for row in drafters.discover(BASE)} == {str(a), str(b)}


def test_live_list_shape_requires_relation_and_exact_base(tmp_path, monkeypatch):
    good = {"base_model_relation": "drafter", "base_model": [BASE], "tags": [None, "EAGLE-3"]}
    payload = [
        {"id": "a/eagle", "cardData": good, "sha": "pin"},
        {"id": DRAFT, "cardData": {**good, "tags": ["dflash2"]}},
        {"id": "a/lookalike", "cardData": {"base_model": BASE}, "tags": ["dflash2"]},
        {"id": "a/other", "cardData": {**good, "base_model": BASE + "-other"}},
        {"id": "a/spark", "cardData": {**good, "tags": ["speculative-decoding", "dspark"]}},
        {"id": "a/unknown", "cardData": {**good, "tags": ["medusa"]}},
        {"id": "../bad", "cardData": good}, {"cardData": good}, {"id": "a/b", "cardData": None}, 17,
    ]

    def response(url, timeout):
        assert parse_qs(urlsplit(url).query) == {
            "filter": ["base_model:drafter:" + BASE], "cardData": ["true"], "full": ["true"],
        }
        return io.BytesIO(json.dumps(payload).encode())

    monkeypatch.setattr(drafters.urllib.request, "urlopen", response)
    path = _snapshot(tmp_path, "a/eagle", "") / "local.gguf"
    path.touch()
    _snapshot(tmp_path, "a/eagle", "", "old").joinpath("stale.gguf").touch()
    assert [(r["repo"], r["spec"], r["gguf"]) for r in drafters.discover(BASE)] == [
        ("a/eagle", "draft-eagle3", str(path)), (DRAFT, "draft-dflash2", ""), ("a/spark", "draft-dspark", ""),
    ]


def test_cached_card_and_cardless_pinned_rival_both_reach_the_probe(tmp_path, monkeypatch):
    first = _snapshot(tmp_path, DRAFT, CARD) / "first.gguf"
    rival = _snapshot(tmp_path, "a/eagle", "") / "rival.gguf"
    first.touch()
    rival.touch()
    data = {"base_model_relation": "drafter", "base_model": BASE, "tags": ["eagle3"]}
    hits = [{"id": "a/eagle", "sha": "pin", "cardData": data}]
    monkeypatch.setattr(drafters.urllib.request, "urlopen", lambda *_a, **_k: io.BytesIO(json.dumps(hits).encode()))
    assert {r["gguf"] for r in drafters.discover(BASE)} == {str(first), str(rival)}


@pytest.mark.parametrize("response", [b"invalid JSON", b"{}", b"null", b"[]", None])
def test_hub_unavailable_preserves_plain_fallback(monkeypatch, response):
    def fetch(url, timeout):
        if response is None:
            raise TimeoutError
        return io.BytesIO(response)

    monkeypatch.setattr(drafters.urllib.request, "urlopen", fetch)
    assert drafters.discover(BASE) == []


def test_offline_loose_gguf_and_invalid_ids_do_not_make_requests(tmp_path, monkeypatch):
    model = tmp_path / "private.gguf"
    model.touch()
    assert drafters.discover(model) == []
    assert drafters.discover(model, hf_repo="../evil/repo") == []
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    assert drafters.discover(BASE) == []
    draft = _snapshot(tmp_path, DRAFT, CARD) / "weights.gguf"
    draft.touch()
    assert drafters.discover(model, hf_repo=BASE)[0]["gguf"] == str(draft)


GLM = "zai-org/GLM-5.4"
GLM_DRAFT = "Inferact/GLM-5.4-DFlash2"
SHA = "0d3d1fac54db32ef609e4f1c57f97fec4a4cf74a"
# The live Hub answer: the card names the target's old repo and no relation, the Hub's tags resolve both.
GLM_HIT = {"id": GLM_DRAFT, "sha": SHA, "tags": ["speculative-decoding", "dflash", "dflash2", "speculators", "vllm",
                                                 f"base_model:{GLM}", f"base_model:drafter:{GLM}"],
           "cardData": {"base_model": "zai-org/GLM-5.4-OPD-MXFP8",
                        "tags": ["speculative-decoding", "dflash", "dflash2", "speculators", "vllm"]}}
GLM_CONFIG = {"speculators_model_type": "dflash2",
              "speculators_config": {"proposal_methods": [{"proposal_type": "greedy", "speculative_tokens": 7}]}}


def _hub(monkeypatch, config, hit=GLM_HIT):
    seen = []

    def response(url, timeout):
        seen.append(url)
        return io.BytesIO(json.dumps([hit] if "/api/models?" in url else config).encode())

    monkeypatch.setattr(drafters.urllib.request, "urlopen", response)
    return seen


def test_glm_5_4_drafter_comes_with_its_vllm_flag(monkeypatch):
    seen = _hub(monkeypatch, GLM_CONFIG)
    [row] = drafters.discover(GLM)
    assert (row["repo"], row["spec"], row["gguf"]) == (GLM_DRAFT, "draft-dflash2", "")
    flag, _, value = row["state"].partition("--speculative-config ")
    assert flag == "vLLM: "
    assert json.loads(value.strip("'")) == {"method": "dflash", "model": GLM_DRAFT, "num_speculative_tokens": 7}
    assert seen[1:] == [f"https://huggingface.co/{GLM_DRAFT}/resolve/{SHA}/config.json"]  # pinned, metadata only


@pytest.mark.parametrize("config", [
    {}, [], {"speculators_model_type": "eagle3"}, {"speculators_model_type": "dflash2"},
    {"speculators_model_type": "dflash2", "speculators_config": {"proposal_methods": [{"speculative_tokens": 0}]}},
])
def test_an_unreadable_drafter_config_gives_no_flag(monkeypatch, config):
    _hub(monkeypatch, config)
    assert [r["state"] for r in drafters.discover(GLM)] == ["needs GGUF"]


def test_a_gguf_target_is_not_offered_a_vllm_drafter(tmp_path, monkeypatch):
    seen = _hub(monkeypatch, GLM_CONFIG)
    target = tmp_path / "GLM-5.4-Q2_K.gguf"
    target.touch()
    assert [r["state"] for r in drafters.discover(target, hf_repo=GLM)] == ["needs GGUF"]
    assert len(seen) == 1


def test_a_drafter_for_another_model_is_still_refused(monkeypatch):
    _hub(monkeypatch, GLM_CONFIG, {**GLM_HIT, "tags": ["dflash2", "base_model:drafter:zai-org/GLM-5.3"]})
    assert drafters.discover(GLM) == []
