"""Prepare a new, pinned model checkout with the RolloutReuse adapter installed."""

import argparse
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
MODELS = {
    "openwam-alpha": (
        "https://github.com/OpenWAM-Official/OpenWAM.git",
        "74457862cd39f4f0147e99eced627931a5617ed1",
        "rr2d",
    ),
    "fastwam": (
        "https://github.com/yuantianyuan01/FastWAM.git",
        "7faa71108368fbb3b6885649f112af607427a2d4",
        "fastwam_rr2d",
    ),
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=MODELS)
    parser.add_argument("destination", type=Path)
    parser.add_argument(
        "--source",
        type=Path,
        help="Existing local upstream clone containing the pinned commit",
    )
    args = parser.parse_args()
    dest = args.destination.resolve()
    if dest.exists():
        parser.error(f"Choose a new destination. {dest} already exists.")
    url, revision, adapter = MODELS[args.model]
    dest.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=dest.parent) as tmp:
        checkout = Path(tmp) / "repo"
        subprocess.run(
            ["git", "clone", "--no-checkout", str(args.source or url), checkout],
            check=True,
        )
        subprocess.run(
            ["git", "checkout", "--detach", revision], cwd=checkout, check=True
        )
        for src in (ROOT / "rollout_reuse", ROOT / "models" / args.model / adapter):
            shutil.copytree(
                src,
                checkout / src.name,
                ignore=shutil.ignore_patterns("__pycache__", ".pytest_cache"),
            )
        if args.model == "openwam-alpha":
            subprocess.run(
                ["git", "apply", "rr2d/instruction-kv.patch"], cwd=checkout, check=True
            )
        checkout.rename(dest)
    print(f"Prepared {args.model} at {dest} ({revision[:12]})")


if __name__ == "__main__":
    main()
