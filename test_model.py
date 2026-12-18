import glob
import importlib.util
import sys
from pathlib import Path

import pytest
import torch

import model as m

HERE = Path(__file__).resolve().parent
# einops is not installed in .pilot-env; the upstream module only needs it for rearrange.
sys.path += glob.glob(str(HERE.parents[2] / ".uv-cache/archive-v0/*/"))


@pytest.fixture(scope="module")
def lewm():
    torch.manual_seed(0)
    return m.load()


def upstream():
    pytest.importorskip("einops")
    spec = importlib.util.spec_from_file_location("swm_lewm_module", HERE / "upstream/swm_lewm_module.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_strict_load_and_shapes(lewm):
    assert not lewm.training
    z = lewm.encode(torch.randn(4, 3, 224, 224))
    assert z.shape == (4, 192) and torch.isfinite(z).all()
    p = lewm.predict(torch.randn(2, 3, 192), torch.randn(2, 3, 10))
    assert p.shape == (2, 3, 192) and torch.isfinite(p).all()


def test_encode_is_per_sample(lewm):
    x = torch.randn(3, 3, 224, 224)
    torch.testing.assert_close(lewm.encode(x)[1:2], lewm.encode(x[1:2]), atol=1e-5, rtol=1e-5)


def test_predict_is_causal(lewm):
    z, a = torch.randn(1, 3, 192), torch.randn(1, 3, 10)
    z2, a2 = z.clone(), a.clone()
    z2[:, 2], a2[:, 2] = 5.0, 5.0
    torch.testing.assert_close(lewm.predict(z, a)[:, :2], lewm.predict(z2, a2)[:, :2])


def test_predictor_matches_upstream(lewm):
    up = upstream()
    cfg = {k: v for k, v in m.json.loads((HERE / "config.json").read_text())["predictor"].items()
           if k != "_target_"}
    ref_pred = up.Predictor(**cfg)
    ref_act = up.Embedder(input_dim=10, emb_dim=192)
    ref_proj = up.MLP(input_dim=192, hidden_dim=2048, output_dim=192, norm_fn=torch.nn.BatchNorm1d)
    ref_pred.load_state_dict(lewm.predictor.state_dict(), strict=True)
    ref_act.load_state_dict(lewm.action_encoder.state_dict(), strict=True)
    ref_proj.load_state_dict(lewm.pred_proj.state_dict(), strict=True)
    for mod in (ref_pred, ref_act, ref_proj):
        mod.eval()
    z, a = torch.randn(5, 3, 192), torch.randn(5, 3, 10)
    with torch.no_grad():
        h = ref_pred(z, ref_act(a))
        ref = ref_proj(h.reshape(15, 192)).reshape(5, 3, 192)
    torch.testing.assert_close(lewm.predict(z, a), ref, atol=1e-5, rtol=1e-5)


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="no MPS")
def test_mps_matches_cpu(lewm):
    x, z, a = torch.randn(2, 3, 224, 224), torch.randn(2, 3, 192), torch.randn(2, 3, 10)
    gpu = m.load(device="mps")
    torch.testing.assert_close(gpu.encode(x.to("mps")).cpu(), lewm.encode(x), atol=1e-3, rtol=1e-3)
    torch.testing.assert_close(gpu.predict(z.to("mps"), a.to("mps")).cpu(), lewm.predict(z, a),
                               atol=1e-3, rtol=1e-3)
