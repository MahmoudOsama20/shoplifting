"""Shape and gradient checks of the Track A models (skipped where PyTorch is missing)."""

import pytest

torch = pytest.importorskip("torch")

from shoplift_core.models import build_model, count_parameters  # noqa: E402


@pytest.mark.parametrize("name,limit", [("r2plus1d", 5e6), ("cnn_rnn", 3e6), ("transformer", 5e6)])
@pytest.mark.parametrize("size", [(112, 112), (112, 136)])
def test_forward_backward(name, limit, size):
    torch.manual_seed(0)
    model = build_model(name)
    assert count_parameters(model) < limit
    x = torch.randn(2, 3, 16, *size)
    out = model(x)
    assert out.shape == (2,)
    out.sum().backward()
    assert all(p.grad is not None for p in model.parameters() if p.requires_grad)
    model.eval()
    with torch.no_grad():
        assert torch.isfinite(model(x[:1])).all()
