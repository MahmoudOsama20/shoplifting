"""Export the deployed model: the Phase 6 Track A finalist, its 3 seeds averaged, as one ONNX file.

    python tools/export_model.py --runs RUNS_DIR --cache-meta CACHE/meta.json --out webapp/models/current \
        [--stress reports/phase6/stress_results.csv]

RUNS_DIR holds r2plus1d-tube-gray-s{0,1,2}-f0/best.pt (Phase 6 output). The ONNX model takes
(batch, 3, 16, 112, 112) normalised frames and returns the mean logit of the seeds. model.json
stores everything the server needs to prepare a video exactly like training (shoplift_core.serve):
input variant, T, size, normalisation, threshold, and the stress-test result, so the web page can
say honestly what the model is worth. A parity check compares ONNX Runtime with PyTorch.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
from shoplift_core.models import build_model  # noqa: E402
from shoplift_core.serve import file_sha256  # noqa: E402

RUN = "r2plus1d-tube-gray-s{seed}-f0"


class SeedMean(nn.Module):
    def __init__(self, models):
        super().__init__()
        self.models = nn.ModuleList(models)

    def forward(self, x):
        return torch.stack([m(x).reshape(-1) for m in self.models], 0).mean(0)


def load_models(runs: Path, seeds, model_kwargs=None):
    models = []
    for s in seeds:
        f = runs / RUN.format(seed=s) / "best.pt"
        m = build_model("r2plus1d", **(model_kwargs or {}))
        m.load_state_dict(torch.load(f, map_location="cpu"))
        models.append(m.eval())
    return SeedMean(models).eval()


def export(model: nn.Module, out: Path, t: int = 16, size: int = 112) -> Path:
    out.mkdir(parents=True, exist_ok=True)
    x = torch.randn(2, 3, t, size, size)
    f = out / "model.onnx"
    torch.onnx.export(model, (x,), str(f), input_names=["frames"], output_names=["logit"],
                      dynamic_axes={"frames": {0: "batch"}, "logit": {0: "batch"}}, opset_version=17, dynamo=False)
    return f


def parity(model: nn.Module, onnx_file: Path, t: int = 16, size: int = 112) -> float:
    import onnxruntime as ort
    x = torch.randn(3, 3, t, size, size)
    with torch.no_grad():
        ref = model(x).numpy()
    got = ort.InferenceSession(str(onnx_file), providers=["CPUExecutionProvider"]).run(None, {"frames": x.numpy()})[0]
    return float(np.abs(ref - got.reshape(-1)).max())


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True)
    ap.add_argument("--cache-meta", required=True, help="meta.json of the Phase 3 cache (normalisation statistics)")
    ap.add_argument("--out", default=str(REPO / "webapp" / "models" / "current"))
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--stress", help="reports/phase6/stress_results.csv, to record the honest test result")
    a = ap.parse_args(argv)
    meta = json.loads(Path(a.cache_meta).read_text())
    norm = meta["normalisation"]["tube"]
    model = load_models(Path(a.runs), a.seeds)
    out = Path(a.out)
    f = export(model, out)
    err = parity(model, f)
    print(f"ONNX vs PyTorch: max |difference| {err:.2e}")
    if err > 1e-3:
        sys.exit("parity check failed")
    stress = None
    if a.stress:
        import pandas as pd
        s = pd.read_csv(a.stress).set_index("name").loc["track_a_r2plus1d_gray"]
        stress = {"roc_auc": float(s["roc_auc"]), "ci95": [float(s["ci95_low"]), float(s["ci95_high"])],
                  "note": "every model of this project scored below 0.5 on the locked stress test (Phase 6): "
                          "it follows the time of day and the actors, not theft"}
    info = {"name": "Track A R(2+1)D, grayscale person, 3 seeds", "version": "phase6-trackA-gray",
            "created": dt.date.today().isoformat(), "input": "gray", "t": 16, "size": 112,
            "mean": [float(v) for v in norm["mean"]], "std": [float(v) for v in norm["std"]],
            "threshold": 0.0, "seeds": a.seeds, "trained_on": "all 485 development clips (data/splits_final.json)",
            "stress_test": stress, "parity_max_abs_diff": err, "sha256": file_sha256(f)}
    (out / "model.json").write_text(json.dumps(info, indent=2))
    print("wrote", f, "and", out / "model.json")


if __name__ == "__main__":
    main()
