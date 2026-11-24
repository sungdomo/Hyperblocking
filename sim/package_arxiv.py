#!/usr/bin/env python3
"""Package minimal standalone arXiv LaTeX source archive and verify clean AutoTeX compilation."""

from __future__ import annotations

import re
import subprocess
import tarfile
import tempfile
from pathlib import Path


ROOT = Path(__file__).resolve().parent.parent
OUT_TAR = ROOT / "arxiv_submission.tar.gz"
FILES = [
    "hyperblocking_revisited.tex",
    "hyperblocking_revisited.bbl",
    "paper_macros.tex",
    "figures/fig_arch_overview.pdf",
    "figures/fig_layout_mechanisms.pdf",
    "figures/fig1_unified_contour.pdf",
    "figures/fig2_gpu_stages.pdf",
    "figures/fig3_hbm_pim_llm.pdf",
    "figures/fig4_npu_moe_ragged.pdf",
]


def build_archive() -> Path:
    for rel in FILES:
        p = ROOT / rel
        if not p.is_file():
            raise FileNotFoundError(f"Missing required arXiv source file: {p}")

    with tarfile.open(OUT_TAR, "w:gz") as tf:
        for rel in FILES:
            tf.add(ROOT / rel, arcname=rel)
    return OUT_TAR


def verify_autotex(tar_path: Path) -> None:
    with tempfile.TemporaryDirectory(prefix="arxiv_autotex_") as tmpdir:
        tmp = Path(tmpdir)
        with tarfile.open(tar_path, "r:gz") as tf:
            tf.extractall(tmp)

        assert not (tmp / "references.bib").exists(), ".bib must not be relied upon in AutoTeX check"

        for pass_num in (1, 2):
            proc = subprocess.run(
                ["pdflatex", "-interaction=nonstopmode", "-halt-on-error", "hyperblocking_revisited.tex"],
                cwd=tmp,
                capture_output=True,
                encoding="utf-8",
                errors="replace",
                check=False,
            )
            if proc.returncode != 0:
                tail = "\n".join((proc.stdout + "\n" + proc.stderr).splitlines()[-25:])
                raise RuntimeError(f"AutoTeX pass {pass_num} failed:\n{tail}")

        log_text = (tmp / "hyperblocking_revisited.log").read_text(encoding="utf-8", errors="replace")
        bad_msgs = re.findall(r"^.*(?:Citation .* undefined|Reference .* undefined|There were undefined references).*$", log_text, flags=re.M)
        if bad_msgs:
            raise RuntimeError("Undefined references/citations in AutoTeX build:\n" + "\n".join(bad_msgs))

        pdf_out = tmp / "hyperblocking_revisited.pdf"
        if not pdf_out.is_file() or pdf_out.stat().st_size == 0:
            raise RuntimeError("Compiled PDF is missing or empty.")

        print(f"Verified standalone arXiv build: {tar_path.name} ({tar_path.stat().st_size} bytes), compiled PDF {pdf_out.stat().st_size} bytes with 0 undefined refs/citations.")


def main() -> None:
    tar_path = build_archive()
    verify_autotex(tar_path)


if __name__ == "__main__":
    main()
