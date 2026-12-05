#!/usr/bin/env python3
"""PC stand-in for the ESP32 HARNESS mode (contract C3 in TEAM_TASKS.md).

Speaks exactly the board's TCP protocol so C (simulation, dashboard) and the
agent can integrate before the hardware exists.

Frame:  1 byte type | 4 bytes payload length (big-endian uint32) | payload
  0x01 FRAME   PC -> ESP32  640x640 JPEG
  0x02 CMD     PC -> ESP32  JSON {"cmd": "ping" | "set_model" | "set_conf", ...}
  0x81 RESULT  ESP32 -> PC  JSON {"model","dets":[{"box":[x1,y1,x2,y2],"score","cls"}],"lat_ms","invoke_ms","heap_free"}
  0x82 ACK     ESP32 -> PC  JSON {"ok": true, ...} | {"ok": false, "err": "..."}

Backends:
  --model NAME=path.tflite   (repeatable) real INT8 TFLite model run with the PC interpreter
  --dummy                    no model: deterministic fake detections (protocol testing only)

Examples:
  python tools/mock_esp32_server.py --dummy
  python tools/mock_esp32_server.py --model pico_A=artifacts/pico/FINAL_pico_A.tflite \
                                    --model pico_E=artifacts/pico/FINAL_pico_E.tflite
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import socket
import socketserver
import struct
import sys
import threading
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from ai.pico.pico_decode import detections as pico_detections  # noqa: E402 — reference of the firmware's C decode

FRAME, CMD, RESULT, ACK = 0x01, 0x02, 0x81, 0x82
HEADER = struct.Struct(">BI")
MAX_PAYLOAD = 4 * 1024 * 1024
CANVAS = 640  # contract: boxes are returned in 640x640 pixel coordinates


# --------------------------------------------------------------------------- framing
def recv_exact(sock: socket.socket, n: int) -> bytes:
    buf = bytearray()
    while len(buf) < n:
        chunk = sock.recv(n - len(buf))
        if not chunk:
            raise ConnectionError("peer closed")
        buf += chunk
    return bytes(buf)


def recv_msg(sock: socket.socket) -> tuple[int, bytes]:
    mtype, length = HEADER.unpack(recv_exact(sock, HEADER.size))
    if length > MAX_PAYLOAD:
        raise ValueError(f"payload too large: {length}")
    return mtype, recv_exact(sock, length)


def send_msg(sock: socket.socket, mtype: int, payload: bytes) -> None:
    sock.sendall(HEADER.pack(mtype, len(payload)) + payload)


def send_json(sock: socket.socket, mtype: int, obj: dict) -> None:
    send_msg(sock, mtype, json.dumps(obj).encode())


# --------------------------------------------------------------------------- preprocessing
def _fallback_pico_preprocess(jpeg_bytes: bytes, size: int) -> np.ndarray:
    """Mock of contract C2 pico_preprocess: DCT-domain 1/4 decode, then resize."""
    from PIL import Image

    img = Image.open(io.BytesIO(jpeg_bytes))
    img.draft("RGB", (img.width // 4, img.height // 4))  # libjpeg scaled decode, like TJpgDec 1/4
    img = img.convert("RGB").resize((size, size), Image.BILINEAR)
    return np.asarray(img, dtype=np.uint8)


def pico_preprocess(jpeg_bytes: bytes, size: int) -> np.ndarray:
    try:  # A's real implementation once it exists (contract C2)
        sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
        from ai.preprocessing.pico import pico_preprocess as real  # type: ignore

        return real(jpeg_bytes, size=size)
    except ImportError:
        return _fallback_pico_preprocess(jpeg_bytes, size)


# --------------------------------------------------------------------------- backends
class DummyBackend:
    """Deterministic fake detections derived from the frame bytes. Protocol tests only."""

    name_prefix = "dummy"

    def __init__(self, name: str):
        self.name = name

    def infer(self, jpeg: bytes, conf: float) -> tuple[list[dict], float]:
        t0 = time.perf_counter()
        h = hashlib.sha256(jpeg).digest()
        n = h[0] % 3
        dets = []
        for i in range(n):
            x1, y1 = h[1 + 4 * i] * 2, h[2 + 4 * i] * 2
            bw, bh = 20 + h[3 + 4 * i] % 100, 20 + h[4 + 4 * i] % 100
            score = 0.5 + (h[20 + i] % 50) / 100
            if score >= conf:
                dets.append({"box": [float(x1), float(y1), float(min(x1 + bw, CANVAS)), float(min(y1 + bh, CANVAS))],
                             "score": round(score, 3), "cls": int(h[25 + i] % 12)})
        return dets, (time.perf_counter() - t0) * 1000


def _load_interpreter(path: str):
    errors = []
    for mod, attr in (("ai_edge_litert.interpreter", "Interpreter"),
                      ("tflite_runtime.interpreter", "Interpreter"),
                      ("tensorflow.lite", "Interpreter")):
        try:
            module = __import__(mod, fromlist=[attr])
            return getattr(module, attr)(model_path=path)
        except Exception as e:  # noqa: BLE001
            errors.append(f"{mod}: {e}")
    raise RuntimeError("no TFLite interpreter available:\n  " + "\n  ".join(errors))


class TFLiteBackend:
    """Runs an exported Pico .tflite exactly like the board would (int8 in, int8 out)."""

    def __init__(self, name: str, path: str):
        self.name = name
        self.interp = _load_interpreter(path)
        self.interp.allocate_tensors()
        self.inp = self.interp.get_input_details()[0]
        self.outs = self.interp.get_output_details()
        side = int(self.inp["shape"][1])
        # odd side = "pre-padded stem" export (ai/pico/export_pico.py): the image is side-1 pixels and row 0 /
        # column 0 hold the padding (value 0.0 = int8 zero point), exactly what the firmware writes
        self.prepad = side % 2 == 1
        self.size = side - 1 if self.prepad else side

    def _quantize(self, img_u8: np.ndarray) -> np.ndarray:
        x = img_u8.astype(np.float32) / 255.0
        if self.inp["dtype"] in (np.int8, np.uint8):
            scale, zp = self.inp["quantization"]
            x = np.round(x / scale + zp)
            info = np.iinfo(self.inp["dtype"])
            x = np.clip(x, info.min, info.max).astype(self.inp["dtype"])
        else:
            x = x.astype(self.inp["dtype"])
        if self.prepad:
            pad = self.inp["quantization"][1] if self.inp["dtype"] in (np.int8, np.uint8) else 0
            x = np.pad(x, ((1, 0), (1, 0), (0, 0)), constant_values=pad)
        return x[None]

    def _dequant(self, det: dict) -> np.ndarray:
        y = self.interp.get_tensor(det["index"])
        if det["dtype"] in (np.int8, np.uint8):
            scale, zp = det["quantization"]
            y = (y.astype(np.float32) - zp) * scale
        return y.astype(np.float32)

    def infer(self, jpeg: bytes, conf: float) -> tuple[list[dict], float]:
        x = self._quantize(pico_preprocess(jpeg, self.size))
        self.interp.set_tensor(self.inp["index"], x)
        t0 = time.perf_counter()
        self.interp.invoke()
        invoke_ms = (time.perf_counter() - t0) * 1000
        if len(self.outs) == 2:  # Pico export (export_pico.py): dist (1,4,N) + scores (1,nc,N), decoded like the board
            by = {("dist" if d["shape"][1] == 4 else "scores"): self._dequant(d)[0] for d in self.outs}
            return pico_detections(by["dist"], by["scores"], self.size, conf, CANVAS), invoke_ms
        y = self._dequant(self.outs[0])[0]
        return decode(y, self.size, conf), invoke_ms


def decode(y: np.ndarray, size: int, conf: float) -> list[dict]:
    """Accepts two layouts:
    - end-to-end (YOLO26 NMS-free, Ultralytics):  (N, 6)  x1,y1,x2,y2,score,cls
    - Pico raw one-to-one head (export_pico.py):  (4+nc, N)  x1,y1,x2,y2 + class scores — threshold only, no NMS
    Coordinates may be normalized [0,1] or in model-input pixels; output is 640x640 pixels."""
    dets = []
    if y.ndim == 2 and y.shape[-1] == 6:
        boxes, scores, cls = y[:, :4], y[:, 4], y[:, 5].astype(int)
        xyxy = boxes
    else:
        if y.shape[0] > y.shape[1]:
            y = y.T
        boxes, cls_scores = y[:4].T, y[4:].T
        cls, scores = cls_scores.argmax(1), cls_scores.max(1)
        xyxy = boxes
    scale = CANVAS if float(np.abs(xyxy).max(initial=0)) <= 1.5 else CANVAS / size
    keep = scores >= conf
    for b, s, c in zip(xyxy[keep] * scale, scores[keep], cls[keep]):
        b = np.clip(b, 0, CANVAS)
        dets.append({"box": [round(float(v), 1) for v in b], "score": round(float(s), 4), "cls": int(c)})
    return dets


# --------------------------------------------------------------------------- server
class State:
    def __init__(self, models: dict, active: str, conf: float):
        self.models, self.active, self.conf = models, active, conf
        self.lock = threading.Lock()


class Handler(socketserver.BaseRequestHandler):
    state: State

    def handle(self):
        sock = self.request
        while True:
            try:
                mtype, payload = recv_msg(sock)
            except (ConnectionError, OSError):
                return
            except ValueError as e:
                send_json(sock, ACK, {"ok": False, "err": str(e)})
                return
            with self.state.lock:
                if mtype == FRAME:
                    self._frame(sock, payload)
                elif mtype == CMD:
                    self._cmd(sock, payload)
                else:
                    send_json(sock, ACK, {"ok": False, "err": f"unknown message type 0x{mtype:02x}"})

    def _frame(self, sock, jpeg: bytes):
        st = self.state
        t0 = time.perf_counter()
        try:
            dets, invoke_ms = st.models[st.active].infer(jpeg, st.conf)
        except Exception as e:  # noqa: BLE001  — a bad frame must not kill the server
            send_json(sock, ACK, {"ok": False, "err": f"inference failed: {e}"})
            return
        send_json(sock, RESULT, {"model": st.active, "dets": dets,
                                 "lat_ms": round((time.perf_counter() - t0) * 1000, 2),
                                 "invoke_ms": round(invoke_ms, 2),
                                 "heap_free": -1})  # -1 = not applicable on the PC mock

    def _cmd(self, sock, payload: bytes):
        st = self.state
        try:
            cmd = json.loads(payload)
            name = cmd["cmd"]
        except Exception:  # noqa: BLE001
            send_json(sock, ACK, {"ok": False, "err": "invalid CMD json"})
            return
        if name == "ping":
            send_json(sock, ACK, {"ok": True, "model": st.active, "models": sorted(st.models), "mock": True})
        elif name == "set_model":
            m = cmd.get("model")
            if m in st.models:
                st.active = m
                send_json(sock, ACK, {"ok": True, "model": m})
            else:
                send_json(sock, ACK, {"ok": False, "err": f"unknown model {m!r}", "models": sorted(st.models)})
        elif name == "set_conf":
            try:
                v = float(cmd["value"])
                if not 0.0 <= v <= 1.0:
                    raise ValueError(v)
            except Exception:  # noqa: BLE001
                send_json(sock, ACK, {"ok": False, "err": "value must be a float in [0,1]"})
                return
            st.conf = v
            send_json(sock, ACK, {"ok": True, "model": st.active, "conf": v})
        else:
            send_json(sock, ACK, {"ok": False, "err": f"unknown cmd {name!r}"})


class Server(socketserver.ThreadingTCPServer):
    allow_reuse_address = True
    daemon_threads = True


def make_server(host: str, port: int, models: dict, active: str, conf: float = 0.25) -> Server:
    handler = type("BoundHandler", (Handler,), {"state": State(models, active, conf)})
    return Server((host, port), handler)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=3333)
    ap.add_argument("--model", action="append", default=[], metavar="NAME=PATH")
    ap.add_argument("--dummy", action="store_true", help="fake detections, no model needed")
    ap.add_argument("--conf", type=float, default=0.25)
    a = ap.parse_args(argv)

    models = {}
    for spec in a.model:
        name, _, path = spec.partition("=")
        if not path:
            ap.error(f"--model expects NAME=PATH, got {spec!r}")
        models[name] = TFLiteBackend(name, path)
    if a.dummy or not models:
        models.setdefault("pico_A", DummyBackend("pico_A"))
        models.setdefault("pico_E", DummyBackend("pico_E"))
    active = next(iter(models))
    srv = make_server(a.host, a.port, models, active, a.conf)
    kind = "dummy" if all(isinstance(m, DummyBackend) for m in models.values()) else "tflite"
    print(f"mock ESP32 ({kind}) listening on {a.host}:{a.port} models={sorted(models)} active={active}", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()


if __name__ == "__main__":
    main()
