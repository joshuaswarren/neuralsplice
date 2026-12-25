"""Check the in-worker VERIFY replay seam without compiling or running a worker."""
from pathlib import Path

WORKER = Path(__file__).resolve().parents[2] / 'native' / 'ls_worker_llamacpp.cpp'


def test_top2_retry_publishes_each_submit_to_the_drafter_once():
    # A compact multi-row submit can be replayed with full logits after a
    # tie. Only the settled submit should pass its taps to the draft cache.
    before, submits = WORKER.read_text().split('uint32_t last_submit = 0;', 1)
    submit = submits.split('if (pad) {', 1)[0]
    # is_last denotes the model stage, not base/end within one VERIFY.
    # All VERIFY submits at that stage resolve top-2; hidden-only stages
    # and intermediate prompt chunks keep their original paths.
    assert 'const bool is_last = last && (!component || cursor == n_owned - 1);' in before
    assert 'const bool prefill = (!pos || lcp_tail || root_tail) && !verify' in before
    assert 'if (sampler && is_last && !(prefill && end < S))' in submit
    assert submit.count('drafter->observe(') == 1
    assert (submit.index('die("top-k replay failed")')
            < submit.index('drafter->observe(')
            < submit.index('lsp1_progress(out);'))
    assert 'end - base, pos + base' in submit.split('drafter->observe(', 1)[1].split(';', 1)[0]
    assert submit.index('die("top-k replay failed")') < submit.index('if (lcp_snap) lcp_capture')
