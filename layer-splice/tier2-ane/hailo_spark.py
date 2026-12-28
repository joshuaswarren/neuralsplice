"""Read-only DGX Spark / ASUS UGen300 checks. No installs, permission changes or fallback."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import platform
import re
import subprocess


def usb_links(root: Path) -> tuple[dict, dict]:
    hubs, links = {}, {}
    for node in root.glob('*'):
        if not (node / 'idVendor').exists():
            continue
        try:
            speed = float((node / 'speed').read_text())
            if node.name.startswith('usb'):
                hubs[node.name] = speed
            elif ((node / 'idVendor').read_text().strip().lower() == '0b05'
                  and (node / 'idProduct').read_text().strip().lower() == '1d6f'):
                bus = int((node / 'busnum').read_text())
                address = int((node / 'devnum').read_text())
                links[f'usb/{bus:03d}:{address:03d}'] = dict(port=node.name, mbps=speed)
        except (OSError, ValueError):  # A USB device may disappear during enumeration.
            continue
    return hubs, links


def usb_rule(root: Path) -> str | None:
    # The first same-named file wins, including a mask in /etc.
    for directory in ('etc', 'run', 'usr/local/lib', 'usr/lib', 'lib'):
        path = root / directory / 'udev/rules.d/51-hailo-usb-udev.rules'
        if path.exists() or path.is_symlink():
            if path.is_file() and any('usb' in line.split('#')[0].lower()
                                      for line in path.read_text().splitlines()):
                return str(path)
            break
    return None


def check(root=Path('/')) -> dict:
    issues = []
    arch = platform.machine()
    system = platform.freedesktop_os_release().get('ID') if platform.system() == 'Linux' else None
    if system != 'ubuntu' or arch not in ('arm64', 'aarch64'):
        issues.append('expected Ubuntu AArch64')
    hubs, links = usb_links(root / 'sys/bus/usb/devices')
    if not any(speed >= 10000 for speed in hubs.values()):
        issues.append('no 10/20 Gbps USB root hub reported')
    if not links:
        issues.append('UGen300 0b05:1d6f not enumerated; check cable and USB loader')
    elif len(links) != 1:
        issues.append('connect exactly one UGen300 for this benchmark')
    elif next(iter(links.values()))['mbps'] not in (10000, 20000):
        issues.append('use a direct 10/20 Gbps USB port and Gen2 cable; check lsusb -t')
    for device_id in links:
        node = root / 'dev/bus/usb' / device_id.removeprefix('usb/').replace(':', '/')
        if not os.access(node, os.R_OK | os.W_OK):
            issues.append(f'need read/write access to {node}; check udev and reconnect')
    rule = usb_rule(root)
    if not rule:
        issues.append('missing or masked 51-hailo-usb-udev.rules')
    image = root / 'lib/firmware/hailo/hailo10h_usb/core-image-hailo-hailo10-usb-dongle.ext4'
    if not os.access(root / 'usr/bin/hailo_usb_loader', os.X_OK) or not image.is_file():
        issues.append('install the vendor USB loader and firmware bundle')
    cli = version = None
    devices = []
    try:
        output = subprocess.check_output(['hailortcli', '--version'], text=True,
                                         stderr=subprocess.STDOUT, timeout=5)
        match = re.search(r'CLI version (\d+\.\d+\.\d+)', output)
        cli = match[1] if match else None
        if not cli or not cli.startswith(('5.3.', '5.5.')):
            issues.append('expected hailortcli 5.3.x or 5.5.x')
    except (OSError, subprocess.SubprocessError) as exc:
        issues.append(f'check AArch64 hailortcli installation: {exc}')
    try:
        from tier2_ane.hailo import runtime, usb_devices
        version = runtime().__version__
        if cli and cli != version:
            issues.append('HailoRT Python wheel and CLI versions differ')
        devices = usb_devices()
        if links.keys() - set(devices):
            issues.append('UGen300 not visible to HailoRT; check USB support and user permissions')
    except (ImportError, RuntimeError) as exc:
        issues.append(str(exc))
    return dict(os=system, arch=arch, root_hubs_mbps=hubs, ugen300=links, udev=rule,
                hailortcli=cli, hailort_python=version, usb_devices=devices, issues=issues)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--benchmark', type=Path, metavar='PACK', help='measure a precompiled policy HEF')
    args = parser.parse_args()
    try:
        report = check()
        if report['issues']:
            print(json.dumps(dict(status='not-ready', **report)))
            return 2
        if args.benchmark:
            from hailo_policy import benchmark
            result = benchmark(args.benchmark, next(iter(report['ugen300'])))
            print(json.dumps(dict(status='measured', benchmark=result, **report)))
            return 0 if result['passed'] else 1
        print(json.dumps(dict(status='preflight-ok', **report)))
        return 0
    except Exception as exc:  # Vendor library, pack, or I/O failure: no partial timings.
        print(json.dumps(dict(status='error', error=str(exc))))
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
