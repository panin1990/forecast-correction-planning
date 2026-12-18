import importlib.util
import sys
import types
from pathlib import Path

import pytest
import torch

import sadl_model as s

HERE = Path(__file__).resolve().parent


@pytest.fixture(scope="module")
def sadl():
    torch.manual_seed(0)
    return s.load()


def upstream_shared():
    # shared_model imports JEPA only to subclass it; SharedCore/SharedPredictor do not need it.
    sys.modules.setdefault("jepa", types.SimpleNamespace(JEPA=torch.nn.Module))
    spec = importlib.util.spec_from_file_location("sadl_shared_model", HERE / "upstream/sadl_shared_model.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_strict_load_and_shapes(sadl):
    assert not sadl.training
    z = sadl.encode(torch.randn(4, 3, 224, 224))
    assert z.shape == (4, 192) and torch.isfinite(z).all()
    p = sadl.predict(torch.randn(2, 3, 192), torch.randn(2, 3, 10))
    assert p.shape == (2, 3, 192) and torch.isfinite(p).all()


def test_action_stats_match_release():
    mean, std = s.action_stats()
    torch.testing.assert_close(mean, torch.tensor([0.003093412611633539, -0.05298233404755592]))
    torch.testing.assert_close(std, torch.tensor([0.8674762845039368, 0.8677660226821899]))


def test_predict_is_causal(sadl):
    z, a = torch.randn(1, 3, 192), torch.randn(1, 3, 10)
    z2, a2 = z.clone(), a.clone()
    z2[:, 2], a2[:, 2] = 5.0, 5.0
    torch.testing.assert_close(sadl.predict(z, a)[:, :2], sadl.predict(z2, a2)[:, :2])


@pytest.mark.parametrize("T", [1, 2, 3])
def test_predictor_matches_upstream(sadl, T):
    up = upstream_shared()
    core = up.SharedCore(192, 2, 4)
    core.load_state_dict(sadl.shared_core.state_dict(), strict=True)
    pred = up.SharedPredictor(192, core)
    pred.output.load_state_dict(sadl.predictor_output.state_dict())
    pred.eval(); core.eval()
    z, a = torch.randn(5, T, 192), torch.randn(5, T, 10)
    with torch.no_grad():
        h = pred(z, sadl.action_encoder(a))
        ref = sadl.pred_proj(h.reshape(5 * T, 192)).reshape(5, T, 192)
    torch.testing.assert_close(sadl.predict(z, a), ref, atol=1e-5, rtol=1e-5)


def test_differs_from_quentinll_lewm(sadl):
    import model
    x = torch.randn(2, 3, 224, 224)
    assert not torch.allclose(model.load().encode(x), sadl.encode(x), atol=1e-2)


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="no MPS")
def test_mps_matches_cpu(sadl):
    x, z, a = torch.randn(2, 3, 224, 224), torch.randn(2, 3, 192), torch.randn(2, 3, 10)
    gpu = s.load(device="mps")
    torch.testing.assert_close(gpu.encode(x.to("mps")).cpu(), sadl.encode(x), atol=1e-3, rtol=1e-3)
    torch.testing.assert_close(gpu.predict(z.to("mps"), a.to("mps")).cpu(), sadl.predict(z, a),
                               atol=1e-3, rtol=1e-3)
