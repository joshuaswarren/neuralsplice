"""kprof_report fail-closed pins: a malformed or partial kprof capture names
itself instead of dying as a bare KeyError/ZeroDivisionError mid-aggregate,
and the two degenerate-but-real tables (a zero-launch family row, a capture
with no window) render honestly instead of dividing by zero.

Network and GPU are not exercised: table()/load() run on temp JSON only.
"""

import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

TOOLS = Path(__file__).resolve().parents[1] / "tools"


def _load(name: str):
    spec = importlib.util.spec_from_file_location(name, TOOLS / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


kprof = _load("kprof_report")


def _capture(kernels=None, **over):
    d = {"total_kernel_ns": 2_000_000, "total_kernels": 3,
         "window_ns": 4_000_000, "kernels": kernels or [
             {"name": "_ZN6ggml_mul_mat_vec_qIL9ggml_type14ELi8EEv...",
              "n": 12, "ns": 1_500_000, "reg": 40},
             {"name": "flash_attn_ext_f16Ii11ELi32ELi2E...",
              "n": 30, "ns": 500_000, "reg": 64}]}
    d.update(over)
    return d


class FamilyTests(unittest.TestCase):
    def test_mmvq_names_the_quant_and_ncols(self):
        self.assertEqual(kprof.family("mul_mat_vec_qIL9ggml_type14ELi8E"), "mmvq Q6_K ncols=8")

    def test_unknown_quant_ids_keep_the_number(self):
        self.assertEqual(kprof.family("mul_mat_vec_qIL9ggml_type99ELi4E"), "mmvq t99 ncols=4")

    def test_unmatched_names_are_other(self):
        self.assertEqual(kprof.family("_Z27some_new_kernelPKv"), "other")


class LoadRefusals(unittest.TestCase):
    def _run(self, doc_text=None, doc=None):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "kprof-A-1.json"
            p.write_text(doc_text if doc_text is not None else json.dumps(doc))
            return kprof.load([str(p)])

    def test_truncated_json_names_the_file(self):
        with self.assertRaises(kprof.ProfError) as cm:
            self._run(doc_text='{"total_kernel_ns": 1, "total_k')
        self.assertIn("unreadable kprof JSON", str(cm.exception))
        self.assertIn("kprof-A-1.json", str(cm.exception))

    def test_missing_total_names_file_and_field(self):
        doc = _capture()
        del doc["window_ns"]
        with self.assertRaises(kprof.ProfError) as cm:
            self._run(doc=doc)
        self.assertIn("window_ns", str(cm.exception))
        self.assertIn("kprof-A-1.json", str(cm.exception))

    def test_string_ns_refuses(self):
        doc = _capture(kernels=[{"name": "rms_norm", "n": 1, "ns": "500", "reg": 8}])
        with self.assertRaises(kprof.ProfError) as cm:
            self._run(doc=doc)
        self.assertIn("kernels[0].ns", str(cm.exception))

    def test_bool_launch_count_refuses(self):
        # bools pass isinstance(int): the #418 hole, refused by name here too
        doc = _capture(kernels=[{"name": "rms_norm", "n": True, "ns": 1.0, "reg": 8}])
        with self.assertRaises(kprof.ProfError) as cm:
            self._run(doc=doc)
        self.assertIn("kernels[0].n", str(cm.exception))

    def test_negative_reg_refuses(self):
        doc = _capture(kernels=[{"name": "rms_norm", "n": 1, "ns": 1.0, "reg": -3}])
        with self.assertRaises(kprof.ProfError) as cm:
            self._run(doc=doc)
        self.assertIn("kernels[0].reg", str(cm.exception))

    def test_kernels_not_a_list_refuses(self):
        with self.assertRaises(kprof.ProfError) as cm:
            self._run(doc=_capture(kernels={"name": "x"}))
        self.assertIn("kernels must be a list", str(cm.exception))


class TableDegenerateTests(unittest.TestCase):
    def test_header_kernel_count_is_an_int(self):
        # total_n is a count: accumulated onto a float it printed
        # "3.0 kernels" where the header used to say "3 kernels"
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "kprof-A-1.json"
            p.write_text(json.dumps(_capture()))
            out = kprof.table("A plain decode", [str(p)])
        self.assertIn("3 kernels", out)
        self.assertNotIn("3.0 kernels", out)

    def test_zero_launch_family_renders_dash_not_zero_division(self):
        # a kernel registered but never launched: n == 0 used to make the
        # us/launch cell raise ZeroDivisionError and kill the whole table
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "kprof-A-1.json"
            p.write_text(json.dumps(_capture(kernels=[
                {"name": "rms_norm", "n": 0, "ns": 0, "reg": 8},
                {"name": "rope_cache", "n": 10, "ns": 2_000_000, "reg": 32}],
                total_kernels=10)))
            out = kprof.table("A plain decode", [str(p)])
        self.assertIn("| rms_norm |", out)
        self.assertIn("| – |", out)
        self.assertIn("| 200.0 |", out)  # rope_cache: 2e6 ns / 10 launches / 1e3

    def test_zero_window_renders_unknown_not_zero_division(self):
        # a capture with no window: 100 * tot / win used to raise and the
        # whole report with it
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "kprof-B-1.json"
            p.write_text(json.dumps(_capture(window_ns=0)))
            out = kprof.table("B managed", [str(p)])
        self.assertIn("window unknown", out)
        self.assertNotIn("GPU-busy", out)

    def test_happy_path_shares_and_max_reg(self):
        with tempfile.TemporaryDirectory() as d:
            a = Path(d) / "kprof-A-1.json"
            b = Path(d) / "kprof-A-2.json"
            a.write_text(json.dumps(_capture()))
            b.write_text(json.dumps(_capture(kernels=[
                {"name": "rms_norm", "n": 5, "ns": 250_000, "reg": 80}])))
            out = kprof.table("A plain decode", [str(a), str(b)])
        # regs take the max across files; ns and n sum
        self.assertIn("| 80 |", out)
        self.assertIn("| 125.0 |", out)  # mmvq: (1.5e6 + 1.5e6) ns / (12 + 12) / 1e3
        self.assertIn("GPU-busy", out)


if __name__ == "__main__":
    unittest.main()
