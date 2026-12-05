"""Reference client for the ESP32 HARNESS protocol (contract C3).

Works identically against the real board and tools/mock_esp32_server.py.
C may reuse it inside ai/detectors (ESP32Detector) or reimplement it from C3.

    from bench.c3_client import C3Client
    with C3Client("127.0.0.1", 3333) as c:
        c.cmd({"cmd": "set_model", "model": "pico_E"})
        result = c.frame(jpeg_bytes)   # {"model","dets","lat_ms","invoke_ms","heap_free"}
"""
from __future__ import annotations

import json
import socket
import struct
import time

FRAME, CMD, RESULT, ACK = 0x01, 0x02, 0x81, 0x82
HEADER = struct.Struct(">BI")


class C3Error(RuntimeError):
    pass


class C3Client:
    def __init__(self, host: str, port: int = 3333, timeout: float = 10.0):
        self.host, self.port, self.timeout = host, port, timeout
        self.sock: socket.socket | None = None

    def __enter__(self):
        self.connect()
        return self

    def __exit__(self, *exc):
        self.close()

    def connect(self):
        self.sock = socket.create_connection((self.host, self.port), timeout=self.timeout)
        self.sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)

    def close(self):
        if self.sock:
            self.sock.close()
            self.sock = None

    def _recv_exact(self, n: int) -> bytes:
        buf = bytearray()
        while len(buf) < n:
            chunk = self.sock.recv(n - len(buf))
            if not chunk:
                raise C3Error("connection closed by board")
            buf += chunk
        return bytes(buf)

    def _roundtrip(self, mtype: int, payload: bytes) -> tuple[int, dict]:
        self.sock.sendall(HEADER.pack(mtype, len(payload)) + payload)
        rtype, length = HEADER.unpack(self._recv_exact(HEADER.size))
        return rtype, json.loads(self._recv_exact(length))

    def cmd(self, obj: dict) -> dict:
        rtype, body = self._roundtrip(CMD, json.dumps(obj).encode())
        if rtype != ACK:
            raise C3Error(f"expected ACK, got 0x{rtype:02x}")
        return body

    def frame(self, jpeg: bytes) -> dict:
        """Send one 640x640 JPEG, return the RESULT dict (adds 'rtt_ms' measured on the PC)."""
        t0 = time.perf_counter()
        rtype, body = self._roundtrip(FRAME, jpeg)
        if rtype == ACK and not body.get("ok", True):
            raise C3Error(body.get("err", "board refused frame"))
        if rtype != RESULT:
            raise C3Error(f"expected RESULT, got 0x{rtype:02x}")
        body["rtt_ms"] = round((time.perf_counter() - t0) * 1000, 2)
        return body
