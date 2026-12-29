"""Linux usbmon bulk URB timing, scoped to the selected dongle. Never retain payloads."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import os
from threading import Event
from time import monotonic

import numpy as np


class Transfers:
    def __init__(self, device_id):
        self.address = tuple(map(int, device_id.removeprefix('usb/').split(':')))
        self.pending = {}
        self.durations = {'in': [], 'out': []}
        self.sizes = {'in': 0, 'out': 0}
        self.unpaired = 0

    def add(self, line):
        tag, timestamp, event, endpoint, status, length, *_ = line.split(maxsplit=6)
        kind, bus, address, ep = endpoint.split(':')
        if kind not in ('Bi', 'Bo') or (int(bus), int(address)) != self.address:
            return
        key = tag, kind, ep
        if event == 'S':
            if key in self.pending:
                raise ValueError('usbmon lost a completion')
            self.pending[key] = int(timestamp)
        elif event != 'C' or int(status):
            raise ValueError(f'USB transfer failed: {event} {status}')
        elif key not in self.pending:
            self.unpaired += 1
        else:
            direction = 'in' if kind == 'Bi' else 'out'
            self.sizes[direction] += int(length)
            elapsed = (int(timestamp) - self.pending.pop(key)) % 4_096_000_000
            self.durations[direction].append(elapsed)

    def summary(self):
        stats: dict = {'unpaired': self.unpaired + len(self.pending)}
        for direction, samples in self.durations.items():
            if not samples or not self.sizes[direction]:
                raise ValueError(f'usbmon: no complete bulk {direction} transfers')
            p50, p95 = np.percentile(samples, [50, 95])
            stats[direction] = dict(urbs=len(samples), bytes=self.sizes[direction], p50_us=float(p50), p95_us=float(p95))
        return stats

    def capture(self, fd, stop):
        deadline = None
        tail = b''
        while True:
            try:
                chunk = os.read(fd, 4096)
            except BlockingIOError:
                if stop.is_set():
                    if tail:
                        raise ValueError('incomplete usbmon record')
                    return
                stop.wait(.001)
                continue
            if not chunk:
                raise OSError('usbmon stopped')
            *lines, tail = (tail + chunk).split(b'\n')
            for line in lines:
                self.add(line.decode('ascii'))
            if stop.is_set():
                if deadline is None:
                    deadline = monotonic() + .1
                elif monotonic() >= deadline:
                    raise RuntimeError('usbmon reader could not drain the bus')


@contextmanager
def monitor(device_id):
    if device_id is None:
        yield None
        return
    trace = Transfers(device_id)
    fd = os.open(f'/sys/kernel/debug/usb/usbmon/{trace.address[0]}u', os.O_RDONLY | os.O_NONBLOCK)
    try:
        with ThreadPoolExecutor(max_workers=1) as pool:
            stop = Event()
            reader = pool.submit(trace.capture, fd, stop)
            try:
                yield trace
            finally:
                stop.set()
            reader.result()
    finally:
        os.close(fd)
