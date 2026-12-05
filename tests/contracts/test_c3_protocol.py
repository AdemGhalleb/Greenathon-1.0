"""Contract C3 — ESP32 HARNESS protocol. Owner: B.

Default: starts the PC mock (dummy backend) in-process on a free port.
Against a real board:   ESP32_HOST=192.168.137.50 pytest tests/contracts -k c3
Against a running mock: ESP32_HOST=127.0.0.1 ESP32_PORT=3333 pytest tests/contracts -k c3
"""
from __future__ import annotations

import io
import os
import socket
import struct
import sys
import threading
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from bench.c3_client import ACK, C3Client  # noqa: E402

RESULT_KEYS = {"model", "dets", "lat_ms", "invoke_ms", "heap_free"}


def _jpeg_640(seed: int = 0) -> bytes:
    from PIL import Image
    import numpy as np

    rng = np.random.default_rng(seed)
    arr = rng.integers(0, 255, (640, 640, 3), dtype=np.uint8)
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="JPEG", quality=85)
    return buf.getvalue()


@pytest.fixture(scope="module")
def endpoint():
    host = os.environ.get("ESP32_HOST")
    if host:
        port = int(os.environ.get("ESP32_PORT", "3333"))
        try:
            socket.create_connection((host, port), timeout=3).close()
        except OSError:
            pytest.skip(f"no C3 server reachable at {host}:{port}")
        yield host, port
        return
    from tools.mock_esp32_server import DummyBackend, make_server

    models = {"pico_A": DummyBackend("pico_A"), "pico_E": DummyBackend("pico_E")}
    srv = make_server("127.0.0.1", 0, models, "pico_A")
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    yield "127.0.0.1", srv.server_address[1]
    srv.shutdown()
    srv.server_close()


@pytest.fixture()
def client(endpoint):
    with C3Client(*endpoint, timeout=15) as c:
        yield c


def test_c3_ping(client):
    ack = client.cmd({"cmd": "ping"})
    assert ack["ok"] is True
    assert isinstance(ack["model"], str)


def test_c3_frame_result_schema(client):
    res = client.frame(_jpeg_640(1))
    assert RESULT_KEYS <= set(res), f"missing keys: {RESULT_KEYS - set(res)}"
    assert isinstance(res["dets"], list)
    assert res["lat_ms"] >= 0 and res["invoke_ms"] >= 0
    assert res["invoke_ms"] <= res["lat_ms"] + 1e-6
    for d in res["dets"]:
        x1, y1, x2, y2 = d["box"]
        assert 0 <= x1 <= x2 <= 640 and 0 <= y1 <= y2 <= 640, d
        assert 0.0 <= d["score"] <= 1.0
        assert isinstance(d["cls"], int) and d["cls"] >= 0


def test_c3_set_model_roundtrip(client):
    models = client.cmd({"cmd": "ping"}).get("models") or ["pico_A", "pico_E"]
    for m in ("pico_E", "pico_A"):
        if m not in models:
            pytest.skip(f"{m} not loaded on this server")
        ack = client.cmd({"cmd": "set_model", "model": m})
        assert ack == {**ack, "ok": True, "model": m}
        assert client.frame(_jpeg_640(2))["model"] == m


def test_c3_errors_are_acks_not_crashes(client):
    assert client.cmd({"cmd": "set_model", "model": "does_not_exist"})["ok"] is False
    assert client.cmd({"cmd": "set_conf", "value": 7})["ok"] is False
    assert client.cmd({"cmd": "no_such_cmd"})["ok"] is False
    # the connection is still usable afterwards
    assert client.cmd({"cmd": "ping"})["ok"] is True


def test_c3_set_conf_filters(client):
    assert client.cmd({"cmd": "set_conf", "value": 1.0})["ok"] is True
    res = client.frame(_jpeg_640(3))
    assert all(d["score"] >= 1.0 for d in res["dets"])
    assert client.cmd({"cmd": "set_conf", "value": 0.25})["ok"] is True


def test_c3_framing_is_big_endian(endpoint):
    """Raw-socket check of the header layout: 1 byte type + uint32 big-endian length."""
    s = socket.create_connection(endpoint, timeout=10)
    payload = b'{"cmd":"ping"}'
    s.sendall(bytes([0x02]) + struct.pack(">I", len(payload)) + payload)
    hdr = s.recv(5, socket.MSG_WAITALL)
    assert hdr[0] == ACK
    (length,) = struct.unpack(">I", hdr[1:5])
    assert 0 < length < 4096
    s.close()
