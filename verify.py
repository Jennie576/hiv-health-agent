"""Verify an experiment checkout. Optional weight replay uses a private data tree."""
import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PAIR = Path("outputs/站点标签修正与SHAP复算_20261120/paired")
REVIEW = Path("outputs/三项分析_训练上限复核")
MASKS = {"full": [], "drop_tcwv": [1], "drop_d2m": [6], "drop_both": [1, 6]}


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def require(ok, what):
    if not ok:
        raise ValueError(str(what))


def read_manifest(root, name):
    lines = (root / name).read_text(encoding="utf8").splitlines()
    for line in lines:
        expected, path = line.split("  ", 1)
        file = (root / path).resolve()
        require(file.is_relative_to(root.resolve()) and digest(file) == expected, path)
    print("Verified", len(lines), "entries in", name)


def run():
    arg = argparse.ArgumentParser(description=__doc__)
    arg.add_argument("--weights", action="store_true", help="Load and validate every state dictionary.")
    arg.add_argument("--private-root", type=Path, help="Directory containing private outputs/ for full replay.")
    arg.add_argument("--device", choices=["cpu", "cuda", "auto"], default="auto")
    arg.add_argument("--station-only", action="store_true", help="Replay just the 12 full station runs.")
    args = arg.parse_args()
    if (ROOT / "SHA256SUMS").exists():
        read_manifest(ROOT, "SHA256SUMS")
    with (ROOT / "index/runs.csv").open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    require(len(rows) == len({r["weights"] for r in rows}) == 192, "run count")
    for r in rows:
        require(digest(ROOT / r["weights"]) == r["sha256"], r["weights"])
        require((ROOT / r["design"]).is_file() and (ROOT / r["log"]).is_file(), r["log"])
    sub = [r for r in rows if r["target"] == "station" and r["mode"] == "full"]
    require(len(sub) == 12, "station count")
    for cap, direction, expected in [("42", "forward", .6282), ("42", "backcast", .6283),
                                     ("168", "forward", .6417), ("168", "backcast", .6300)]:
        group = [r for r in sub if r["cap"] == cap and r["direction"] == direction]
        require(sorted(int(r["seed"]) for r in group) == [43, 149, 271], "seed mismatch")
        score = sum(float(r["R2"]) for r in group)/3
        require(round(score, 4) == expected, "unexpected R2")
        print(f"cap={cap} {direction} mean station R2={score:.6f}")
    private = args.private_root
    if not (args.weights or private):
        return

    sys.path.insert(0, str(ROOT / PAIR))
    import run_control as rc
    import numpy as np
    import torch
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if args.device != "auto":
        device = args.device
    if private:
        if (private / "PRIVATE_SHA256SUMS").exists():
            read_manifest(private, "PRIVATE_SHA256SUMS")
        data = private / PAIR / "paired_data.npz"
        setup = json.loads((ROOT / REVIEW / "runs/setup.json").read_text(encoding="utf8"))
        require(digest(data) == setup["files"][data.name], "Expected the corrected 163-station inputs")
        with np.load(data, allow_pickle=False) as z:
            weather, target = z["weather"], z["target"]
        require(weather.shape == (240, 163, 8) and target.shape == (240, 163, 3), "dataset shape")

    design = None
    worst = 0
    max_r2 = 0
    active = sub if args.station_only else rows
    for i, r in enumerate(active, 1):
        channels = int(r["channels"])
        model = rc.CompactCnnLstm(channels)
        state = torch.load(ROOT / r["weights"], map_location="cpu", weights_only=True)
        model.load_state_dict(state, strict=True)
        require(all(torch.isfinite(t).all().item() for t in state.values()), r["weights"])
        if not private:
            continue
        if design != r["design"]:
            design = r["design"]
            rain = None
            with np.load(ROOT / design, allow_pickle=False) as z:
                test = z["test_times"]
                if r["history"] != "none":
                    scaler = (ROOT / design).with_name("history_scaler.json")
                    h = json.loads(scaler.read_text(encoding="utf8"))
                    require(h["product"] == r["history"], scaler)
                    raw = target[:, :, rc.PRODUCTS.index(h["product"])]
                    rain = (np.log1p(raw) - h["log1p_mean"]) / h["log1p_std"]
                x = rc.sequence_inputs(weather, test, 0, z["mean"], z["scale"], rain)
                x = torch.as_tensor(x, device=device)
        inputs = x.clone()
        inputs[:, :, MASKS[r["mode"]]] = 0
        pred = rc.predictions(model.to(device), inputs, physical=True).cpu().numpy().astype(float)
        folder = (private / r["weights"]).parent
        if r["mode"] == "full" and (r["cap"] == "42" or r["history"] != "none"):
            with np.load(folder / "evaluation.npz", allow_pickle=False) as z:
                ref = z["predicted"]
        else:
            ref = np.load(folder / "predicted.npy", allow_pickle=False)
        require(pred.shape == ref.shape == (19560,), folder)
        worst = max(worst, float(np.max(np.abs(ref-pred))))
        np.testing.assert_allclose(pred, ref, atol=.005, rtol=2e-5, err_msg=r["weights"])
        y = target[test, :, rc.PRODUCTS.index(r["target"])].ravel().astype(float)
        r2 = 1 - np.mean((pred-y)**2) / y.var()
        max_r2 = max(max_r2, abs(r2-float(r["R2"])))
        require(abs(r2 - float(r["R2"])) < 1e-5, r["weights"])
        if i % 24 == 0:
            print("Replayed", i, "of", len(active), flush=True)
    print("State dictionaries checked:", len(active))
    if private:
        print("Replay device:", device, "max absolute differences in mm and R2:", worst, max_r2)


if __name__ == "__main__":
    run()
