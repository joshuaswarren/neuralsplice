"""Check every tracked filename, text file and Markdown receipt reference."""
import re
import subprocess
from pathlib import Path

from repo_files import tracked_files

ROOT = Path(__file__).resolve().parents[1]
PRIVATE = re.compile(
    r"^From:\s|"
    r"(?<![\d.])(?:10\.\d{1,3}|192\.168|172\.(?:1[6-9]|2\d|3[01])|100\.(?:6[4-9]|[7-9]\d|1[01]\d|12[0-7]))"
    r"(?:\.\d{1,3}){2}(?!\d)|"
    r"~/(?:\.?venvs|src|scratch)\b|/(?:home|Users)/[\w.-]+(?:/|\b)",
    re.IGNORECASE,
)
RECEIPT = re.compile(r"[\w./-]*receipts/[\w./-]+\.jsonl?\b")
# Internal fleet identifiers that must never re-enter tracked files: broker
# ticket numbers, lane tokens, lab hostnames/aliases, internal domains and
# agent-workstream names. Fragments keep the patterns themselves from
# matching this file.
_INTERNAL = "|".join(
    [
        r"#1" r"[0-9]{4}",  # broker ticket id range
        r"Joshua" r"\s+#",
        r"Wiktor" r"\s+#",
        r"\bw" r"[789]" r"[0-9a-z]\b",  # lane token family
        r"\bwg" r"[0-9]",  # workgroup tokens
        r"(?-i:\bw" r"[A-Z]" r"[0-9A-Z]{1,2}\b)",  # lettered lane tokens
        r"\bm1" r"max",  # lab host alias family
        r"gn100" r"-7f30",
        r"m2-" r"linux-" r"lan",
        r"jw1" r"6\w*",  # lab host prefix
        r"jarvis" r"-ml",
        r"mac" r"studio",
        r"16m1" r"mbp",
        r"jw14" r"m2",
        r"mbp1" r"6",
        r"jwm" r"1\b",
        r"lab" r"-ARCH",
        r"xami" r"r",
        r"fable" r"-ns",
        r"fable" r"-frontier",
    ]
)
INTERNAL = re.compile(_INTERNAL, re.IGNORECASE)


def test_launch_hygiene():
    names = tracked_files(ROOT)
    tracked = {ROOT / name for name in names if name}
    hits = []
    for path in sorted(tracked):
        name = path.relative_to(ROOT).as_posix()
        if PRIVATE.search(name):
            hits.append(name)
        data = path.read_bytes()
        if b"\0" in data:
            continue
        text = data.decode()
        if path.suffix == ".md":
            for link in RECEIPT.findall(text):
                base = path.parent
                if "receipts" in path.parts and link.startswith("receipts/"):
                    base = next(p.parent for p in path.parents if p.name == "receipts")
                assert (base / link).resolve() in tracked, f"Missing receipt: {name}: {link}"
        for i, line in enumerate(text.splitlines(), 1):
            if match := PRIVATE.search(line):
                hits.append(f"{name}:{i}: {match[0]}")
            if match := INTERNAL.search(line):
                hits.append(f"{name}:{i}: internal-id {match[0]}")
    assert not hits, '\n' + '\n'.join(hits)


def test_launch_links_and_managed_decode_figures():
    import json

    site = (ROOT / "docs/index.html").read_text()
    links = re.findall(r'href="([^"]+)"', site)
    assert any(link.endswith("/paper/neuralsplice.pdf") for link in links)
    assert not [link for link in links if ".md" in link and not link.startswith("https://")]
    pins = json.loads((ROOT / "paper/verified_receipts.json").read_text())
    run = json.loads((ROOT / pins["ENGSTRATA3090"]["path"]).read_text())
    stats = site.partition('<div class="stats">')[2].partition("<section")[0]
    assert f"{run['speedup']:.2f}×" in stats
    for text in (site, (ROOT / "README.md").read_text()):
        assert f"{run['managed_tok_s']:.2f}" in text
        assert f"{run['managed_wall_tok_s']:.2f}" in text
        assert f"{run['speedup']:.2f}x" in text.replace("×", "x")
        lookup = [line for line in text.splitlines() if "ngram-simple drafter" in line]
        assert len(lookup) == 2
        assert all("48/48 managed" in line and "84/84 total" in line for line in lookup)


def test_documented_installs_keep_layer_splice_editable():
    # splice-door looks for splice-core and the workers beside its own package
    # (splice_cli.py REPO_SPLICE_CORE, adapters.py NATIVE). A copied install
    # looks in site-packages and never finds what the reader just built.
    names = tracked_files(ROOT, "*.md")
    copied = [
        f"{name}:{i}"
        for name in names
        for i, line in enumerate((ROOT / name).read_text().splitlines(), 1)
        if "pip install" in line and "./layer-splice" in line and not re.search(r"-e\s+'?\./layer-splice", line)
    ]
    assert not copied, copied


def test_network_ranges():
    for subnet in ("10.0", "172.16", "172.31", "192.168", "100.64", "100.127"):
        assert PRIVATE.search(subnet + ".0.1:9000")
    for subnet in ("172.15", "172.32", "100.63", "100.128", "192.0"):
        assert not PRIVATE.search(subnet + ".0.1")


def test_receipt_heading_rejects_internal_ticket_but_allows_public_pr():
    heading = "# XKV aligned-tail spill and restore"
    ticket = "#" + "12345"
    assert INTERNAL.search(f"{heading} ({ticket})")
    assert not INTERNAL.search(f"{heading} (#534)")


def test_personal_paths_and_patch_headers():
    for root in ("home", "Users"):
        assert PRIVATE.search(f"/{root}/example/project")
    assert PRIVATE.search("~/" + "scratch/project")
    assert PRIVATE.search("From: Example <name@example.org>")


def test_external_patch_budget():
    # Budget each Q4Lite patch independently of the adapters.
    visitor = ROOT / "layer-splice/native/strata-q4-prefix.patch"
    prefill = ROOT / "layer-splice/native/strata-q4-prefill.patch"
    parity = ROOT / "layer-splice/native/strata-q4-parity.patch"
    winexact = ROOT / "layer-splice/native/strata-q4-sm86-win-exact.patch"
    kvint8 = ROOT / "layer-splice/native/strata-q4-prefix-int8.patch"
    plainstep = ROOT / "layer-splice/native/strata-q4-greedy-plain-step.patch"
    qualia_gdn = ROOT / "layer-splice/native/strata-q4-qualia-gdn.patch"
    assert len(visitor.read_bytes().splitlines()) <= 99
    assert len(prefill.read_bytes().splitlines()) <= 257
    assert len(parity.read_bytes().splitlines()) <= 42
    assert len(winexact.read_bytes().splitlines()) <= 260
    assert len(kvint8.read_bytes().splitlines()) <= 35
    assert len(plainstep.read_bytes().splitlines()) <= 12
    # Opt-in SM80 prefill: budget its single header and dispatch hunk separately, like the other Q4Lite patches.
    assert len(qualia_gdn.read_bytes().splitlines()) <= 162
    # Upstream the next adapter or retire equivalent patch surface first.
    # Count raised 16 -> 17 and budget 11418 -> 11703: llama-chonk-mtp2.patch
    # (+285) adds the NemoChonk MTP-2 overlay on top of the upstream
    # V3sr/chonk.cpp v1.1 patch at llama.cpp 80ca635e — moe_prefetch_active,
    # the GDP rollback oracle, and the worker gates. Measured adapter total
    # excluding the Q4Lite patches is 11703.
    # retired/ holds earlier revisions the Strata installer must still recognize; they are not adapters.
    patches = [ROOT / p for p in tracked_files(ROOT, "*.patch")
               if ROOT / p not in (visitor, prefill, parity, winexact, kvint8, plainstep, qualia_gdn)
               and "/retired/" not in str(p)]
    assert len(patches) <= 17
    # Budget raised 9700 -> 9932: #31's llama-cuda-verify.patch adds +72 plain
    # delta-net op for ubatches with nothing to replay, +54 a graph arena for
    # single-token decode, and +106 one replay-pending flag that every
    # recurrent graph reuse check reads.
    # Count raised 12 -> 13 and budget 9932 -> 9913: #23's tqllm-ls-overlay.patch
    # adds the tqLLM worker overlay on top of the merged #31/#55 surface.
    # Budget 9913 -> 9960: llama-cuda-verify.patch +47 closes two inexact
    # verify-width paths on Qwen4-exp MoE (mmq-few ids gate, per-column MMVQ).
    # Budget 9960 -> 9961: the splice_q4 proc gate narrows to NVIDIA cc
    # [BLACKWELL, RUBIN) so Rubin/HIP/MUSA never resolve it.
    # Budget 9961 -> 10207, the exact new total over every tracked patch
    # (git ls-files "*.patch"): nano-ls-partial.patch goes from 487 to 733
    # lines (+246) because it now carries the whole partial-forward shim
    # (forwardPartial, transactional rewind, validated KV) in place of the
    # KV-only wiring. Measured total at this commit is 10207.
    # Budget 10207 -> 10231: the per-column MMVQ split moves inside
    # switch_ncols_dst and gates on the actual launch-config divergence
    # (GB10 warp promotion, warp-count mismatch).
    # Budget 10231 -> 10358: the split becomes one fused launch that keeps the
    # ncols_dst==1 warp/rows-per-block/K-stride config per column (verify_cols),
    # plus its dispatcher and the small-K lambda fix. Measured total 10358.
    # Count raised 13 -> 14 and budget 10358 -> 10676: llama-spec-veto.patch
    # (+318) adds the env-gated tier-2 margin veto and per-round JSONL
    # logging to llama-server's spec decode loop for the specveto (#71)
    # coordination.
    # Budget 10676 -> 10699: the checkpoint-restore path now stashes the
    # rejecting verify's real offered/matched on the slot and the replay
    # round's record reports them (agent CHANGES on 2a366a53).
    # Measured total at this commit is 10699.
    # Count raised 14 -> 15 and budget 10699 -> 10868: llama-aldrise.patch
    # (+169) adds the opt-in GB10 singleton verify route (ggml_cuda_use_singleton_verify)
    # and the LS_DROP_WEIGHT_PAGE_CACHE posix_fadvise advice in the llama.cpp
    # loader (#83). Measured total at this commit is 10868.
    # Budget 10868 -> 10959: #7's sushi monolith forward grows sushi-ls.patch
    # from 685 to 776 lines (+91): +56 for the arena-leak, mailbox and
    # QSA/GDN rollback hunks, +26 for the worker-local exl3 module and the
    # dependOn(&...step) build-graph fix, and +9 re-syncing the vendored
    # src/ls/lsp1.h with main's LSP1_MANAGED op constants (#88). Measured
    # total at this commit is 10959.
    # Budget 10959 -> 10962: --capabilities writes its manifest to stdout
    # through sushi's own writerStreaming idiom instead of std.debug.print,
    # which went to stderr and failed the live test's stdout assert (agent
    # CHANGES on 870c619). Measured total at this commit is 10962.
    # Budget 10962 -> 10963: llama-cuda-verify.patch +1 widens the per-column
    # MMVQ split from the Qwen4 mode to dense verify on the GB10 table, where
    # dense Qwen3 rows otherwise fail the bit-identity calibration.
    # Measured total at this commit is 10963.
    # Budget 10963 -> 11256: llama-cuda-verify.patch +293 adds the Vulkan split
    # VERIFY mode for Qwen4 (per-query flash attention, per-row ADD+RMS partials,
    # MUL_MAT_ADD on verify rows, the conv token fold, one-column Q2_K/Q3_K) and
    # regenerates the diff, which also corrects the stale ggml-cuda.cu index line.
    # Measured total at this commit is 11256.
    # Budget 11256 -> 11272: llama-cuda-verify.patch +16 widens the Qwen4 split
    # VERIFY ring to 8 rows — MMVQ verify cases 5-8, the split-verify dispatch
    # override, mmq-few/rope/fattn width caps, physical_batch 8 — plus the two
    # reduction-order fixes that keep widths 5-8 bit-exact on sm_120a.
    # Measured total at this commit is 11272.
    # Budget 11272 -> 11285: llama-cuda-verify.patch +13 keeps MUL_MAT_ID on MMVQ at
    # every verify width up to 8 on Turing/Ampere (get_mmvq_mmid_max_batch returned its
    # per-type column caps, 5-7, so width 7-8 expert rows fell to MMQ and failed the
    # bit-identity calibration on an RTX 3090). Measured total at this commit is 11285.
    # Count raised 15 -> 16 and budget 11285 -> 11362: llama-ple-prewarm.patch
    # (+77) adds llama_model_params.ple_prewarm (MADV_WILLNEED /
    # MADV_POPULATE_READ over the lazy host PLE table at load), a candidate
    # for the RTX 3090 PLE first-touch stall pending the matched ABBA.
    # Measured total at this commit is 11362.
    # Budget 11362 -> 11418: llama-ple-prewarm.patch 77 -> 133 lines adds
    # ple_prewarm=3, MADV_POPULATE_READ on a joinable background thread
    # (cancelled and joined in ~llama_model::impl before mappings are freed;
    # readiness no longer waits on populate).
    # Measured total at this commit is 11418.
    # Budget 11703 -> 11886: llama-ls-partial.patch +183 adds the ON_DEVICE
    # seq-staging failure path — llama_io_write_device::finish() runs the
    # deferred device copy inside state_seq_get_data's try, null-buffer
    # guards precede ggml_backend_tensor_copy_n, and
    # llama_ls_seq_staging_failed() lets the worker skip dst growth and take
    # the host image instead of null-derefing or repeating the OOM alloc.
    # Measured total at this commit is 11886.
    # Budget 11886 -> 11999: llama-ls-partial.patch regenerated (+113, the diff
    # now carries explicit per-file headers) and its llama-kv-cache.cpp hunks
    # grow by LS_STATE_KEEP_MASKED — the state save keeps SWA-masked cells so a
    # lease restore reproduces a continuous run's used-cell presence; without
    # it the restored cache's padded KV length differs from the live one at
    # every position and hybrid lease restores flip greedy tokens.
    # Measured total at this commit is 11999.
    # Budget 11999 -> 12094: llama-ls-partial.patch (+95) makes a seq-state
    # restore replay the saved cell ranges and stream heads exactly. find_slot
    # placement depends on the ring's history, so a restored seq's rows sat at
    # other physical indices than a continuous prefill's; the padded attention
    # reductions then rounded differently and flipped greedy tokens at near-ties
    # (lfm3 12/16 lease, first divergent logit at the second post-restore
    # decode). The image now carries n_ranges + ranges + head per stream, the
    # reader rebuilds the slot layout from them (the mirrored-restore path
    # already validated this flow), LLAMA_STATE_SEQ_VERSION bumps 4 -> 5 for
    # the file format, and a 2564-row lfm3 snapshot/continuation probe went
    # 16/64 -> 64/64 greedy-exact with a byte-identical image round trip.
    # Measured total at this commit is 12094.
    # Budget 12094 -> 12116: the patch carries LLAMA_LS_STATE_SEQ_FLAGS_EXACT_KV
    # (ranges + head per stream on save, replayed on restore) and the worker's
    # LS_SNAP_EXACT_KV opt-in.
    assert sum(len(path.read_bytes().splitlines()) for path in patches) <= 12116
    for path in [*patches, visitor, prefill, parity, winexact]:
        assert subprocess.check_output(["git", "apply", "--numstat", str(path)], cwd=ROOT).strip(), path
