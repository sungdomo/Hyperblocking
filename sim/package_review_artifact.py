#!/usr/bin/env python3
"""Package a self-contained Hyperblocking review snapshot and optionally verify it offline."""

from __future__ import annotations

import argparse
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path


ROOT = Path(__file__).resolve().parent.parent
DEFAULT_OUT = Path(tempfile.gettempdir()) / "hyperblocking_review_artifact.tar.gz"
TOP_FILES = [
    "hyperblocking_revisited.tex",
    "hyperblocking_revisited.bbl",
    "hyperblocking_revisited.pdf",
    "paper_macros.tex",
    "references.bib",
    "README.md",
]


def _tar_filter(tarinfo: tarfile.TarInfo) -> tarfile.TarInfo | None:
    name = tarinfo.name
    if "__pycache__" in name or name.endswith((".pyc", ".pyo")):
        return None
    return tarinfo


def build_review_archive(out_path: Path) -> Path:
    for rel in TOP_FILES:
        p = ROOT / rel
        if not p.is_file():
            raise FileNotFoundError(f"Missing required review snapshot file: {p}")
    for d in ("sim", "figures"):
        dp = ROOT / d
        if not dp.is_dir():
            raise FileNotFoundError(f"Missing required directory: {dp}")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(out_path, "w:gz") as tf:
        for rel in TOP_FILES:
            tf.add(ROOT / rel, arcname=rel)
        tf.add(ROOT / "sim", arcname="sim", filter=_tar_filter)
        tf.add(ROOT / "figures", arcname="figures", filter=_tar_filter)
    return out_path


def verify_extracted_snapshot(tar_path: Path) -> None:
    with tempfile.TemporaryDirectory(prefix="hb_review_snap_") as tmpdir:
        tmp = Path(tmpdir)
        with tarfile.open(tar_path, "r:gz") as tf:
            tf.extractall(tmp)
        proc = subprocess.run(
            [sys.executable, str(tmp / "sim" / "verify_artifact.py")],
            cwd=tmp,
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode != 0:
            raise RuntimeError(
                f"Snapshot verify_artifact.py failed (rc={proc.returncode}):\n{proc.stdout}\n{proc.stderr}"
            )
        print(f"Verified extracted review snapshot ({tar_path}, {tar_path.stat().st_size} bytes):")
        for line in proc.stdout.strip().splitlines():
            print(f"  {line}")


def main() -> None:
    ap = argparse.ArgumentParser(description="Package standalone Hyperblocking review artifact tarball.")
    ap.add_argument("--output", type=Path, default=DEFAULT_OUT, help="Destination .tar.gz path.")
    ap.add_argument("--verify", action="store_true", help="Extract archive in temp dir and run sim/verify_artifact.py.")
    args = ap.parse_args()

    out = build_review_archive(args.output)
    print(f"Packaged review artifact: {out} ({out.stat().st_size} bytes)")
    if args.verify:
        verify_extracted_snapshot(out)


if __name__ == "__main__":
    main()
