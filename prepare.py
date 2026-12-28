"""Prepare an independent, non-Git workspace from a verified private data directory."""
import argparse
import json
import shutil
from pathlib import Path

from verify import ROOT, PAIR, REVIEW, digest, read_manifest, require

ABL = Path("outputs/水汽归因三项分析_20261123")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("private_root", type=Path, help="Unpacked private data folder")
    parser.add_argument("destination", type=Path, help="New folder outside the checkout")
    parser.add_argument("--fresh", action="store_true", help="Omit all saved results for retraining")
    args = parser.parse_args()
    src = args.private_root.resolve()
    out = args.destination.resolve()
    require(not out.exists() and not out.is_relative_to(ROOT) and not out.is_relative_to(src),
            "Use a new folder separate from the archive and private data tree")
    read_manifest(ROOT, "SHA256SUMS")
    data = PAIR / "paired_data.npz"
    setup = json.loads((ROOT / REVIEW / "runs/setup.json").read_text(encoding="utf8"))
    require(digest(src / data) == setup["files"][data.name], "Wrong input data")
    if not args.fresh:
        read_manifest(src, "PRIVATE_SHA256SUMS")
    out.mkdir(parents=True)

    def copy(base, rel):
        dest = out / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(base / rel, dest)

    if args.fresh:
        copy(src, data)
        copy(ROOT, PAIR / "cohort.json")
        for f in (ROOT / "outputs").rglob("*.py"):
            copy(ROOT, f.relative_to(ROOT))
    else:
        shutil.copytree(ROOT / "outputs", out / "outputs")
        for line in (src / "PRIVATE_SHA256SUMS").read_text(encoding="utf8").splitlines():
            rel = Path(line.split("  ", 1)[1])
            require(rel.parts[0] == "outputs" and ".." not in rel.parts and
                    rel.name in {"paired_data.npz", "evaluation.npz", "predicted.npy", "shap.npz"}, rel)
            copy(src, rel)
    print("Prepared", out)
    print("The following commands are for the new directory. No training has been started.")
    if args.fresh:
        print("python", PAIR / "run_control.py")
        print("python", PAIR / "run_control.py", "--history gpm era5")
        print("python", ABL / "ablate.py")
        for name in ["extend_fit.py", "recompute_R.py", "history_consistency.py"]:
            print("python", REVIEW / name)
    for name in ["summarize.py", "table18.py"]:
        print("python", REVIEW / name)


if __name__ == "__main__":
    main()
