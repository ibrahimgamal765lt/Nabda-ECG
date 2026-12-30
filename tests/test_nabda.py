import json
import subprocess
from pathlib import Path

import numpy as np
import pytest
import torch

from nabda.evaluate import conformal_threshold, ece, platt, sigmoid
from nabda.labels import CLASSES
from nabda.models import Encoder, MaskedAutoencoder, build, explain_record, predict_record
from nabda.train import masked_bce

ROOT = Path(__file__).resolve().parent.parent
HAS_MODEL = (ROOT / "models/nabda.int8.onnx").exists()
needs_model = pytest.mark.skipif(not HAS_MODEL, reason="run nabda.export first")


def sample(i=0):
    s = json.loads((ROOT / "web/samples.json").read_text())[i]
    return np.asarray(s["signal"], np.float32)


@pytest.mark.parametrize("name", ["cnn", "vit"])
def test_models_accept_missing_leads(name):
    m = build(name).eval()
    assert m(torch.randn(2, 8, 800) * 200).shape == (2, len(CLASSES))
    assert m(torch.randn(2, 1, 800) * 200, torch.tensor([0])).shape == (2, len(CLASSES))


def test_explanation_adds_up_to_the_score():
    m, x = build("vit").eval(), torch.randn(3, 4, 1000) * 200
    leads = torch.tensor([0, 1, 4, 7])
    s, h = explain_record(m, x, leads)
    assert h.shape == (3, 4, 20, len(CLASSES))
    assert torch.allclose(s, predict_record(m, x, leads), atol=1e-5)


def test_autoencoder_learns_one_batch():
    torch.manual_seed(0)
    m = MaskedAutoencoder(Encoder(d=48, depth=1, heads=4), d_dec=32, depth=1)
    t = torch.arange(800) / 100
    x = 300 * torch.sin(2 * torch.pi * t)[None, None].repeat(8, 8, 1)
    o = torch.optim.Adam(m.parameters(), 3e-3)
    first = m(x).item()
    for _ in range(60):
        loss = m(x); o.zero_grad(); loss.backward(); o.step()
    assert loss.item() < first * 0.5


def test_unknown_labels_do_not_change_the_loss():
    z = torch.zeros(1, 3); y = torch.tensor([[1.0, 0.0, -1.0]])
    z2 = z.clone(); z2[0, 2] = 50
    assert masked_bce(z, y) == masked_bce(z2, y)


def test_conformal_promise_holds_on_average():
    rng, missed = np.random.default_rng(0), []
    for _ in range(3000):
        t = conformal_threshold(rng.normal(size=50), 0.1)
        missed.append((rng.normal(size=200) < t).mean())
    assert 0.08 < np.mean(missed) <= 0.102


def test_calibration_fixes_overconfidence():
    rng = np.random.default_rng(0); z = rng.normal(size=20000)
    y = (rng.random(20000) < sigmoid(z)).astype(int); loud = 3 * z
    a, b = platt(y, loud)
    assert ece(y, sigmoid(a * loud + b)) < 0.02 < ece(y, sigmoid(loud))


@needs_model
def test_javascript_matches_onnx(tmp_path):
    import onnxruntime as ort
    s = ort.InferenceSession(str(ROOT / "models/nabda.onnx"))
    for leads in (list(range(8)), [0]):
        want = s.run(None, {"ecg": sample()[leads][None], "leads": np.array(leads)})
        js = f"""const fs=require('fs'),r={json.dumps(str(ROOT / 'web'))}+'/';const {{Nabda}}=require(r+'nabda.js');
        const j=f=>JSON.parse(fs.readFileSync(r+f)),b=Buffer.from(j('weights.json')[0],'base64');
        const m=new Nabda(j('nabda.index.json'),b.buffer.slice(b.byteOffset,b.byteOffset+b.length),j('config.json'));
        const L={leads};const o=m.run(L.map(l=>Float32Array.from(j('samples.json')[0].signal[l])),L);
        console.log(JSON.stringify([o.scores,Array.from(o.map)]))"""
        got = json.loads(subprocess.run(["node", "-e", js], capture_output=True, text=True, check=True).stdout)
        assert np.abs(np.array(got[0]) - want[0][0]).max() < 0.1
        assert np.abs(np.array(got[1]) - want[1][0].ravel()).max() < 0.6


@needs_model
def test_api():
    from fastapi.testclient import TestClient
    from nabda.api import CFG, app
    c, x = TestClient(app), sample() / 1000
    r = c.post("/api/predict", json={"signal": x.tolist(), "leads": CFG["leads"], "fs": 100}).json()
    assert len(r["findings"]) == len(CLASSES) and len(r["map"]) == 8 and not r["warnings"]
    # The same ECG at 500 Hz, in another lead order, gives nearly the same answer.
    from scipy.signal import resample_poly
    up = resample_poly(x, 5, 1, axis=1)[::-1]
    q = c.post("/api/predict", json={"signal": up.tolist(), "leads": CFG["leads"][::-1], "fs": 500}).json()
    assert all(abs(a["probability"] - b["probability"]) < 0.05 for a, b in zip(r["findings"], q["findings"]))
    one = c.post("/api/predict", json={"signal": x[:1].tolist(), "leads": ["I"], "fs": 100}).json()
    assert one["warnings"] and len(one["map"]) == 1
    for bad in ({"signal": x[:1, :500].tolist(), "leads": ["I"]}, {"signal": [[0.0] * 1000], "leads": ["I"]}, {"signal": x[:1].tolist(), "leads": ["X"]}):
        assert c.post("/api/predict", json=bad).status_code == 422
