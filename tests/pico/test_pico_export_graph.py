"""Fast checks of the Pico export graph (no TensorFlow needed, ~10 s on CPU). Owner: B.

The full INT8 check (export → .tflite → compare) is ai/pico/verify_export.py; these tests pin the pieces it relies on:
  * pico_decode's anchor order is Ultralytics' order,
  * PyTorch model → (dist, scores) → pico_decode gives exactly Ultralytics' own decoded boxes (the C code's reference),
  * the "pre-padded stem" (161×161, padding 0) computes exactly the same as the normal stem (160×160, padding 1),
  * AquaGain is inserted as layer 0 only for variants D/E, with the head indices shifted.
"""
import sys
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("ultralytics")

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "ai" / "pico"))

IMGSZ = 160


@pytest.fixture(scope="module")
def checkpoint(tmp_path_factory):
    """Untrained ReLU Pico saved as a checkpoint, so every load gets the same weights."""
    import yaml
    from ultralytics import YOLO

    from model_stats import variant_cfg

    d = tmp_path_factory.mktemp("pico")
    cfg = d / "pico.yaml"
    cfg.write_text(yaml.safe_dump(variant_cfg(0.0625, True, "nn.ReLU()"), sort_keys=False))
    torch.manual_seed(0)
    m = YOLO(str(cfg))
    pt = d / "pico.pt"
    m.save(str(pt))
    return str(pt)


def test_anchor_order_matches_ultralytics():
    from ultralytics.utils.tal import make_anchors

    from pico_decode import anchors

    feats = [torch.zeros(1, 1, IMGSZ // s, IMGSZ // s) for s in (8, 16, 32)]
    ref_pts, ref_st = make_anchors(feats, torch.tensor([8.0, 16.0, 32.0]), 0.5)
    pts, st = anchors(IMGSZ)
    np.testing.assert_array_equal(pts, ref_pts.numpy())
    np.testing.assert_array_equal(st, ref_st.numpy().ravel())


def _reference(pt):
    from export_pico import load_model

    ref = load_model(pt)
    head = ref.model[-1]
    head.export = True
    head.postprocess = lambda y: y.permute(0, 2, 1)
    return ref


def test_export_outputs_plus_board_decode_equal_ultralytics(checkpoint):
    from export_pico import load_pico_export
    from pico_decode import decode_boxes

    x = torch.rand(1, 3, IMGSZ, IMGSZ, generator=torch.Generator().manual_seed(1))
    with torch.no_grad():
        y = _reference(checkpoint)(x)[0].numpy()  # (4+nc, N) boxes xyxy px + scores
        dist, scores = load_pico_export(checkpoint, IMGSZ, prepad=False)[0](x)
    assert dist.shape == (1, 4, 525) and scores.shape == (1, 12, 525)
    np.testing.assert_allclose(decode_boxes(dist[0].numpy(), IMGSZ).T, y[:4], atol=1e-3)
    np.testing.assert_allclose(scores[0].numpy(), y[4:], atol=1e-6)


def test_prepad_stem_is_exact(checkpoint):
    from export_pico import load_pico_export

    x = torch.rand(1, 3, IMGSZ, IMGSZ, generator=torch.Generator().manual_seed(2))
    with torch.no_grad():
        d0, s0 = load_pico_export(checkpoint, IMGSZ, prepad=False)[0](x)
        d1, s1 = load_pico_export(checkpoint, IMGSZ, prepad=True)[0](torch.nn.functional.pad(x, (1, 0, 1, 0)))
    assert torch.equal(d0, d1) and torch.equal(s0, s1)


def test_aquagain_only_in_d_and_e():
    from train_pico import build_cfg

    base, with_ag = build_cfg(0.0625, aquagain=False), build_cfg(0.0625, aquagain=True)
    assert with_ag["backbone"][0][2] == "AquaGain" and base["backbone"][0][2] == "Conv"
    assert base["head"][-1][0] == [16, 19, 22] and with_ag["head"][-1][0] == [17, 20, 23]
