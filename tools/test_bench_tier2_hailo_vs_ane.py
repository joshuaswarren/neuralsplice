"""CPU-only unit tests for tools/bench_tier2_hailo_vs_ane.py."""

from __future__ import annotations

import json
from pathlib import Path

import bench_tier2_hailo_vs_ane as bench


def test_load_recorded_ane_references_reads_committed_receipts():
    refs = bench.load_recorded_ane_references()
    assert len(refs) >= 3
    for ref in refs:
        assert ref['source'] == 'recorded_receipt'
        assert ref['p50_us'] > 0
        assert (bench.REPO_ROOT / ref['receipt']).is_file()


def test_mock_benchmark_end_to_end_and_json_output(tmp_path: Path, capsys):
    out = tmp_path / 'report.json'
    rc = bench.main([
        '--mock',
        '--iters', '24',
        '--warmup', '4',
        '--verify-budget-ms', '18.0',
        '--json-out', str(out),
    ])
    assert rc == 0
    table = capsys.readouterr().out
    assert 'SYNTHETIC MOCK' in table
    assert 'hailo-usb-mock' in table
    assert 'cpu-fp16' in table

    report = json.loads(out.read_text())
    assert report['synthetic'] is True
    hailo = report['arms']['hailo_usb']
    cpu = report['arms']['cpu']
    assert hailo['iters'] == 24 and cpu['iters'] == 24
    assert hailo['decision_agreement'] == 1.0
    assert hailo['max_abs_error'] == 0.0
    assert hailo['zero_ulp_verifier_parity'] is True
    assert cpu['zero_ulp_verifier_parity'] is True
    assert hailo['throughput_ops_s'] > 0
    assert '18ms' in hailo['overlap_margin_ms']
    assert hailo['deadline_hit_rate']['18ms'] == 1.0
    assert len(report['ane_recorded_references']) >= 3


def test_probe_environment_uses_sysfs_without_usb_io(tmp_path: Path):
    node = tmp_path / 'sys/bus/usb/devices/2-3'
    node.mkdir(parents=True)
    for k, v in dict(idVendor='0b05', idProduct='1d6f', busnum='2', devnum='5',
                     speed='10000', product='UGen300').items():
        (node / k).write_text(f'{v}\n')
    devnode = tmp_path / 'dev/bus/usb/002/005'
    devnode.parent.mkdir(parents=True)
    devnode.write_bytes(b'')
    (tmp_path / 'proc').mkdir()
    (tmp_path / 'proc/meminfo').write_text('CmaTotal:       65536 kB\nCmaFree:        32768 kB\n')

    info = bench.probe_environment(root=tmp_path, scan_runtime=False)
    assert info['cma_total_bytes'] == 65536 * 1024
    assert info['cma_free_bytes'] == 32768 * 1024
    assert len(info['sysfs_usb_devices']) == 1
    assert info['sysfs_usb_devices'][0]['device_id'] == 'usb/002:005'
    assert info['sysfs_usb_devices'][0]['speed_label'] == '10000M'
