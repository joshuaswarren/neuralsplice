"""Tests for tools/airgap_smoke.py. Nothing here reaches a real network."""

from __future__ import annotations

import json
import os
import socket
import struct
import subprocess
import sys
from pathlib import Path

import pytest

import airgap_smoke

TOOL = Path(airgap_smoke.__file__)
ROOT = TOOL.parents[1]


def _host_problem() -> str:
    try:
        airgap_smoke.check_host()
    except airgap_smoke.CannotCount as why:
        return str(why)
    return ""


HOST_PROBLEM = _host_problem()
needs_namespaces = pytest.mark.skipif(bool(HOST_PROBLEM), reason=HOST_PROBLEM or "supported")


def _run(tmp_path, *command, env=None):
    report = tmp_path / "report.json"
    done = subprocess.run([sys.executable, str(TOOL), "--json", str(report), *command],
                          capture_output=True, text=True, timeout=180, env={**os.environ, **(env or {})})
    return done, json.loads(report.read_text()) if report.exists() else None


def _python(tmp_path, code, **kwargs):
    return _run(tmp_path, "--", sys.executable, "-c", code, **kwargs)


def _ipv4(target, protocol, body, fragment=0):
    return struct.pack("!BBHHHBBH4s4s", 0x45, 0, 20 + len(body), 0, fragment, 64, protocol, 0,
                       socket.inet_aton("127.0.0.1"), socket.inet_aton(target)) + body


def _tcp(flags):
    return struct.pack("!HHIIBBHHH", 40000, 443, 0, 0, 0x50, flags, 0, 0, 0)


@pytest.mark.parametrize("packet, expected", [
    (_ipv4("192.0.2.1", 6, _tcp(0x02)), "tcp 192.0.2.1:443"),
    (_ipv4("192.0.2.1", 6, _tcp(0x14)), None),  # the kernel's RST reply
    (_ipv4("127.0.0.53", 6, _tcp(0x02)), None),
    (_ipv4("192.0.2.1", 17, struct.pack("!HHHH", 40000, 443, 8, 0)), "udp 192.0.2.1:443"),
    (_ipv4("192.0.2.1", 17, struct.pack("!HHHH", 40000, 443, 8, 0), fragment=1), None),
    (_ipv4("192.0.2.1", 1, b"\x08\x00"), "icmp 192.0.2.1"),
    (_ipv4("192.0.2.1", 1, b"\x03\x03"), None),  # port unreachable
    (_ipv4("192.0.2.1", 132, b""), "ip-protocol-132 192.0.2.1"),
])
def test_parse_attempt(packet, expected):
    attempt = airgap_smoke.parse_attempt(airgap_smoke.ETH_P_IP, packet)
    assert (str(attempt) if attempt else None) == expected


def test_a_host_that_cannot_count_is_an_error(monkeypatch, capsys):
    monkeypatch.setattr(airgap_smoke.shutil, "which", lambda _tool: None)
    monkeypatch.setattr(airgap_smoke.sys, "platform", "linux")
    assert airgap_smoke.main([]) == airgap_smoke.CANNOT_COUNT
    assert "cannot be counted" in capsys.readouterr().err


def test_a_blind_counter_is_an_error(monkeypatch):
    class Blind:
        def drain(self):
            return []

    def refused(*_args, **_kwargs):
        raise OSError

    monkeypatch.setattr(airgap_smoke.socket, "create_connection", refused)
    monkeypatch.setattr(airgap_smoke.socket, "getaddrinfo", refused)
    with pytest.raises(airgap_smoke.CannotCount, match="IPv4, IPv6, DNS"):
        airgap_smoke.self_check(Blind())


@needs_namespaces
def test_smoke_passes_with_no_outbound_attempt(tmp_path):
    done, report = _run(tmp_path)
    assert done.returncode == airgap_smoke.OK, done.stdout + done.stderr
    assert report["outbound_attempts"] == 0
    assert report["hf_hub_offline"] == "1"
    head = subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True).strip()
    assert report["commit"] == head
    assert isinstance(report["modified"], bool)
    assert [row["step"] for row in report["steps"]] == ["init", "router door", "native door"]


def test_checkout_returns_none_outside_a_git_repo(tmp_path):
    assert airgap_smoke._checkout(tmp_path) == {"commit": None, "modified": None}


SWALLOWED = "import socket\ntry: {}\nexcept OSError: pass\n"


@needs_namespaces
@pytest.mark.parametrize("call, expected", [
    ("socket.create_connection(('192.0.2.7', 443), 2)", "tcp 192.0.2.7:443"),
    ("socket.create_connection(('2001:db8::7', 443), 2)", "tcp [2001:db8::7]:443"),
    ("socket.getaddrinfo('telemetry.example', 443)", "udp DNS lookup of telemetry.example"),
    ("socket.socket(socket.AF_INET, socket.SOCK_DGRAM).sendto(b'x', ('224.0.0.251', 5353))", "udp 224.0.0.251:5353"),
])
def test_a_swallowed_attempt_fails_the_run(tmp_path, call, expected):
    done, report = _python(tmp_path, SWALLOWED.format(call))
    assert done.returncode == airgap_smoke.OUTBOUND, done.stdout + done.stderr
    assert expected in report["steps"][0]["outbound"]


@needs_namespaces
def test_a_grandchild_is_counted(tmp_path):
    child = SWALLOWED.format("socket.create_connection(('192.0.2.8', 80), 2)")
    done, _report = _python(tmp_path, f"import subprocess, sys; subprocess.run([sys.executable, '-c', {child!r}])")
    assert done.returncode == airgap_smoke.OUTBOUND
    assert "OUTBOUND tcp 192.0.2.8:80" in done.stdout


@needs_namespaces
def test_loopback_traffic_is_not_counted(tmp_path):
    code = ("import socket\nfor family, host in ((socket.AF_INET, '127.0.0.1'), (socket.AF_INET6, '::1')):\n"
            "    server = socket.create_server((host, 0), family=family)\n"
            "    client = socket.create_connection(server.getsockname()[:2])\n"
            "    peer = server.accept()[0]\n"
            "    for _ in range(2000): client.sendall(b'x' * 1024); peer.recv(1024, socket.MSG_WAITALL)\n")
    done, report = _python(tmp_path, code)
    assert done.returncode == airgap_smoke.OK, done.stdout + done.stderr
    assert report["outbound_attempts"] == 0


@needs_namespaces
def test_a_failed_command_without_traffic_is_a_step_failure(tmp_path):
    done, _report = _run(tmp_path, "--", "sh", "-c", "exit 7")
    assert done.returncode == airgap_smoke.STEP_FAILED


@needs_namespaces
def test_drafter_discovery_without_the_offline_flag_is_caught(tmp_path):
    """The Hub lookup swallows its own network error, so only the counter sees it."""
    code = "from hccomposer.drafters import discover; assert discover('airgap/base') == []"
    env = {"PYTHONPATH": str(ROOT / "composer/src"), "HF_HUB_CACHE": str(tmp_path)}
    done, report = _python(tmp_path, code, env={**env, "HF_HUB_OFFLINE": "0"})
    assert done.returncode == airgap_smoke.OUTBOUND, done.stdout + done.stderr
    assert report["steps"][0]["outbound"] == ["udp DNS lookup of huggingface.co"]
    assert report["hf_hub_offline"] == "0"
    done, report = _python(tmp_path, code, env={**env, "HF_HUB_OFFLINE": "1"})
    assert done.returncode == airgap_smoke.OK, done.stdout + done.stderr
    assert report["hf_hub_offline"] == "1"
