#!/usr/bin/env python3
"""
Standalone offline artifact consistency & soundness verifier for Hyperblocking Revisited.

Verifies:
  1. Compiler pass self-test (`sim/hb_compiler.py --self-test`) and header hygiene.
  2. Host algebraic test suite (`g++ -DHOST_SELF_TEST sim/cuda_silicon_bench.cu`).
  3. 60-kernel real-world corpus & 25-nest HNF q-box slack evaluation (`sim/real_kernel_corpus.py`).
  4. Unified single-session silicon JSON artifacts (`sim/silicon_results_{t4,a100,h100}.json`).
  5. Simulator summary (`sim/results_summary.json`), `paper_macros.tex`, and `hyperblocking_revisited.tex`
     macro cross-references (zero undefined `hb...` macros, zero duplicates, zero empty values).

Usage:
  python3 sim/verify_artifact.py
  python3 sim/verify_artifact.py --allow-pending-h100
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path
from typing import Dict, List


ROOT = Path(__file__).resolve().parent.parent
SIM_DIR = ROOT / "sim"


def _run(cmd: List[str], desc: str, timeout: int = 180) -> str:
    proc = subprocess.run(cmd, cwd=str(ROOT), check=False, capture_output=True, text=True, timeout=timeout)
    if proc.returncode != 0:
        raise RuntimeError(f"{desc} failed (rc={proc.returncode}):\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}")
    return proc.stdout


def check_compiler_and_header() -> None:
    _run([sys.executable, str(SIM_DIR / "hb_compiler.py"), "--self-test"], "hb_compiler --self-test")
    hdr = SIM_DIR / "generated_hb_kernels.cuh"
    txt = hdr.read_text(encoding="utf-8")
    ns_pos = txt.find("namespace hb_gen {")
    fp16_pos = txt.find("#include <cuda_fp16.h>")
    assert ns_pos > 0 and fp16_pos > 0 and fp16_pos < ns_pos, "CUDA header include must precede namespace hb_gen"
    required_syms = [
        "hb_gen_moe_fp32_select_arm",
        "hb_gen_pack_w4a16_capsules_host",
        "hb_gen_fp32_simt_gemm_128x128_kernel",
        "hb_gen_ampere_tc_gemm_128x128_kernel",
        "hb_gen_hopper_tma_wgmma_128x128_kernel",
        "hb_gen_tc_flash_attn_64x64_kernel",
        "hb_gen_hnf_conv_pack_kernel",
        "hb_gen_hnf_conv1d_gemm_kernel",
        "hb_gen_hnf_aspp2d_pack_kernel",
        "hb_gen_hnf_aspp2d_gemm_kernel",
        "hb_gen_w4a16_capsule_gemv_kernel",
        "hb_gen_varlen_moe_fp32_fused_swz_64x64_kernel",
        "hb_gen_varlen_moe_fp32_hb_64x64_kernel",
        "hb_gen_varlen_moe_fp32_16x64_kernel",
        "hb_gen_moe_fp16_unpacked_64x64_kernel",
    ]
    missing = [s for s in required_syms if s not in txt]
    assert not missing, f"Missing symbols in generated_hb_kernels.cuh: {missing}"
    print(f"  [PASS] Compiler & header checks ({len(required_syms)} emitted symbols verified)")


def check_host_self_test() -> None:
    bin_path = "/tmp/hb_verify_artifact_host"
    out = _run(
        [
            "g++",
            "-std=c++17",
            "-O2",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-DHOST_SELF_TEST",
            "-x",
            "c++",
            str(SIM_DIR / "cuda_silicon_bench.cu"),
            "-o",
            bin_path,
        ],
        "g++ HOST_SELF_TEST compile",
    )
    _ = out
    run_out = _run([bin_path], "HOST_SELF_TEST execute")
    n_pass = sum(1 for ln in run_out.splitlines() if "[PASS]" in ln)
    assert n_pass >= 17, f"Expected >= 17 [PASS] checks, got {n_pass}"
    print(f"  [PASS] CUDA host algebraic self-test ({n_pass}/17 checks)")


def check_real_corpus() -> None:
    out = _run([sys.executable, str(SIM_DIR / "real_kernel_corpus.py"), "--check-only"], "real_kernel_corpus.py")
    assert "60/60" in out, f"Unexpected real_kernel_corpus output:\n{out}"
    if str(SIM_DIR) not in sys.path:
        sys.path.insert(0, str(SIM_DIR))
    from real_kernel_corpus import evaluate_hnf_qbox_slack_corpus, evaluate_real_kernel_corpus

    c60 = evaluate_real_kernel_corpus()
    assert c60["total_kernels"] == 60 and c60["accepted_count"] == 60, c60
    assert c60["active_transform_count"] == 42 and c60["fallback_or_runtime_gate_count"] == 18, c60
    manifest_p = SIM_DIR / "corpus_60_manifest.json"
    assert manifest_p.is_file(), f"Missing per-kernel manifest: {manifest_p}"
    manifest = json.loads(manifest_p.read_text(encoding="utf-8"))
    assert manifest.get("total_kernels") == 60 and len(manifest.get("entries", [])) == 60, "Manifest must contain 60 entries"
    assert manifest.get("active_transform_count") == c60["active_transform_count"], manifest
    assert manifest.get("fallback_or_runtime_gate_count") == c60["fallback_or_runtime_gate_count"], manifest
    fh = manifest["fallback_histogram"]
    assert (
        fh.get("HNF_IDENTITY_NO_COMPACTION", 0)
        + fh.get("HNF_QBOX_SLACK_EXCEEDED", 0)
        + manifest["moe_guard_count"]
        + fh.get("SUBVECTOR_RELAX_V1", 0)
        == manifest["fallback_or_runtime_gate_count"]
    ), fh

    hnf = evaluate_hnf_qbox_slack_corpus()
    assert hnf["corpus_affine_count"] == 25, hnf
    print(
        f"  [PASS] Real kernel corpus ({c60['accepted_count']}/{c60['total_kernels']}: "
        f"{c60['active_transform_count']} active + {c60['fallback_or_runtime_gate_count']} guards; "
        f"manifest verified) & HNF q-box slack ({hnf['corpus_affine_count']} nests)"
    )


def check_silicon_jsons(allow_pending_h100: bool) -> None:
    for gpu in ("t4", "a100", "h100"):
        p = SIM_DIR / f"silicon_results_{gpu}.json"
        assert p.exists(), f"Missing {p}"
        d = json.loads(p.read_text(encoding="utf-8"))
        if "rev3_unified" not in d:
            if gpu == "h100" and allow_pending_h100:
                print(f"  [WARN] silicon_results_{gpu}.json rev3_unified pending (--allow-pending-h100)")
                continue
            raise AssertionError(f"Missing rev3_unified in {p}")
        r3 = d["rev3_unified"]
        ct = r3.get("cutlass_tree_verification", {})
        assert ct.get("present") is True and ct.get("checked") == 15 and ct.get("matched") == 15, (gpu, ct)
        tel = r3.get("telemetry", {})
        for phase in ("pre", "mid", "post"):
            clk = tel.get(phase, {}).get("clocks.current.sm", 0)
            assert clk and clk > 0, (gpu, phase, tel)

        rp = r3["rev3_probe"]
        for row in rp.get("simt_gemm", []):
            assert row["max_rel_err"] <= 1e-3, (gpu, row)
        for row in rp.get("tc_gemm_exp6a", []):
            assert row["max_rel_err"] <= 1e-3, (gpu, row)
        for row in rp.get("flash_attn_exp6b", []):
            assert row["max_abs_err"] <= 1e-2, (gpu, row)
        for row in rp.get("hnf_conv_exp7", []):
            assert row["max_rel_err"] <= 1e-3, (gpu, row)
        for row in rp.get("w4a16_exp3", []):
            assert row["max_err"] <= 1e-3, (gpu, row)

        ncu = r3.get("ncu_probe_rev3", {})
        assert ncu.get("returncode") == 0, (gpu, ncu.get("stderr", "")[:200])
        sass = r3.get("sass_summary", {})
        assert sass.get("returncode") == 0, (gpu, sass)
        hb_gen_k = {k: v for k, v in sass.get("kernels", {}).items() if "hb_gen_" in k}
        min_k = 10 if gpu == "t4" else 14
        assert len(hb_gen_k) >= min_k, (gpu, len(hb_gen_k))
        assert all(v.get("sass_code_bytes", 0) > 0 for v in hb_gen_k.values()), (gpu, hb_gen_k)

        pr = r3.get("prod_rev3", {})
        for req in ("gemm", "attention", "w4a16", "cudnn_conv_baselines", "exp8_e2e_fp32"):
            assert req in pr, (gpu, req)
        for row in pr["exp8_e2e_fp32"]["rows"]:
            assert "hb_guarded_band" in row, (gpu, row["B_tok"])
            assert row["hb_guarded_band"]["max_abs_err"] <= 1e-2, (gpu, row["hb_guarded_band"])
        if gpu != "t4":
            assert pr.get("exp8_e2e_fp16"), (gpu, "missing exp8_e2e_fp16")
            for row in pr["exp8_e2e_fp16"]["rows"]:
                assert row["hb_unpacked_64x64"]["max_abs_err"] <= 1e-1, (gpu, row["B_tok"])

        print(
            f"  [PASS] silicon_results_{gpu}.json rev3_unified "
            f"({tel['mid']['name']}, {tel['mid']['clocks.current.sm']} MHz, {len(hb_gen_k)} hb_gen SASS kernels)"
        )


def check_standalone_and_dramsim_jsons() -> None:
    dr_p = SIM_DIR / "dramsim3_results.json"
    assert dr_p.is_file(), f"Missing {dr_p}"
    dr = json.loads(dr_p.read_text(encoding="utf-8"))
    assert "jedec_pch_32B_kv_cache_L4096" in dr, "Missing 32B PC KV-cache check"
    qs32 = dr.get("queue_depth_sweep_1ch_32B_pc", {})
    assert len(qs32.get("int4_gemv_D4096", [])) == 6 and len(qs32.get("paged_kv_L4096", [])) == 6, qs32
    assert "fifo_8ch_rochrababgco" in dr["multi_channel_8ch_stack"]["gemv_mean_2048_4096_8192"]["Coupled Hyperblocking"]
    assert "fifo_8ch_rochrababgco" in dr["multi_channel_8ch_stack"]["paged_kv_cache_L4096"]["Bank-Partitioned KV Hyperblocking"]

    mc_p = SIM_DIR / "modern_compilers_h100.json"
    assert mc_p.is_file(), f"Missing {mc_p}"
    mc = json.loads(mc_p.read_text(encoding="utf-8"))
    for sect, key in (
        ("triton_gemm", "4096"),
        ("triton_gemm", "8192"),
        ("tilelang_gemm", "4096"),
        ("tilelang_gemm", "8192"),
        ("tilelang_gemm_128x128", "4096"),
        ("tilelang_gemm_128x128", "8192"),
    ):
        assert mc[sect][key]["tflops"] > 0, (sect, key)
    assert mc["triton_flash_attn_L4096"]["tflops"] > 0
    assert mc["tilelang_flash_attn_L4096"]["tflops"] > 0

    oa_p = SIM_DIR / "optionA_fa_coalescing.json"
    assert oa_p.is_file(), f"Missing {oa_p}"
    oa = json.loads(oa_p.read_text(encoding="utf-8"))
    fa_sym = "_ZN6hb_gen33hb_gen_tc_flash_attn_64x64_kernelEPK6__halfS2_S2_Pfi"
    for g in ("a100", "h100"):
        sk = oa[g]["sass"][fa_sym]
        assert sk["registers"] <= 128 and sk["LOP3"] == 44, (g, sk)
        r4 = next(r for r in oa[g]["flash_attn_exp6b"] if r["L"] == 4096)
        assert r4["emitted_swz128_tflops"] / r4["template_swz128_tflops"] >= 0.98, (g, r4)

    hx_p = SIM_DIR / "hexcute_h100.json"
    assert hx_p.is_file(), f"Missing {hx_p}"
    hx = json.loads(hx_p.read_text(encoding="utf-8"))
    for k in ("gemm_4096", "gemm_8192", "attn_L4096_d64"):
        assert hx[k]["returncode"] == 0, (k, hx[k].get("returncode"))
        assert hx["parsed"][k]["hexcute_tflops"] > 0, (k, hx["parsed"])

    od_p = SIM_DIR / "optionD_ncu_modern_h100.json"
    assert od_p.is_file(), f"Missing {od_p}"
    si = json.loads(od_p.read_text(encoding="utf-8")).get("static_inspect", {})
    for k in (
        "triton_fp32_128x32",
        "triton_gemm_4096",
        "triton_fa_4096",
        "tilelang_gemm_128",
        "tilelang_gemm_256",
        "tilelang_fa_4096",
    ):
        assert k in si and "error" not in si[k], (k, si.get(k))
    assert si["triton_fa_4096"]["sass"]["LDGSTS"] >= 0, si["triton_fa_4096"]

    oe_p = SIM_DIR / "optionE_tc_capsule.json"
    assert oe_p.is_file(), f"Missing {oe_p}"
    oe = json.loads(oe_p.read_text(encoding="utf-8"))
    for g in ("a100", "h100"):
        sk = oe[g]["sass"]["tc_w4a16_capsule_kernel"]
        assert sk["stack"] == 0 and sk["HMMA"] == 14 and sk["LDGSTS"] == 6, (g, sk)
        sk_cp = oe[g]["sass"]["tc_w4a16_separate_cpasync_kernel"]
        assert sk_cp["stack"] == 0 and sk_cp["HMMA"] == 14 and sk_cp["LDGSTS"] > 0, (g, sk_cp)
        rows = oe[g]["rows"]
        assert len(rows) == 4, (g, len(rows))
        for r in rows:
            assert r["tc_capsule"]["max_abs_err"] < 1e-2, (g, r["D"], r["M"])
            assert r["tc_separate"]["max_abs_err"] < 1e-2, (g, r["D"], r["M"])
            assert r["tc_separate_cpasync"]["max_abs_err"] < 1e-2, (g, r["D"], r["M"])
            assert r["torch_int4pack_g32"]["max_abs_err"] < 0.15, (g, r["D"], r["M"], r["torch_int4pack_g32"])
            if "scalar_capsule" in r:
                assert r["scalar_capsule"]["max_abs_err"] < 1e-2, (g, r["D"], r["M"])

    print("  [PASS] DRAMsim3 32B PC/rochr & standalone Modal JSONs (modern compilers, Options A/B/D/E)")


def check_summary_macros_and_tex() -> None:
    rs_p = SIM_DIR / "results_summary.json"
    assert rs_p.exists(), f"Missing {rs_p}"
    rs = json.loads(rs_p.read_text(encoding="utf-8"))
    assert "pillar6_rev3_unified" in rs, "Missing pillar6_rev3_unified in results_summary.json"

    macro_p = ROOT / "paper_macros.tex"
    assert macro_p.exists(), f"Missing {macro_p}"
    macro_txt = macro_p.read_text(encoding="utf-8")
    defined: Dict[str, str] = {}
    for m in re.finditer(r"\\newcommand\{\\([A-Za-z]+)\}\{([^}]*)\}", macro_txt):
        name, val = m.group(1), m.group(2)
        assert name not in defined, f"Duplicate macro definition: \\{name}"
        assert val != "", f"Empty macro value: \\{name}"
        defined[name] = val

    tex_p = ROOT / "hyperblocking_revisited.tex"
    tex_txt = tex_p.read_text(encoding="utf-8")
    # Strip LaTeX comments before scanning for macro usages
    clean_tex = "\n".join(re.sub(r"(?<!\\)%.*$", "", ln) for ln in tex_txt.splitlines())
    used = sorted(set(re.findall(r"\\(hb[A-Za-z]+)\b", clean_tex)))
    missing = [u for u in used if u not in defined]
    assert not missing, f"Undefined macros referenced in hyperblocking_revisited.tex: {missing}"
    print(f"  [PASS] results_summary.json + paper_macros.tex ({len(defined)} defined, {len(used)} used in .tex, 0 missing)")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--allow-pending-h100", action="store_true", help="Allow missing rev3_unified on H100 while Modal job is queued")
    args = ap.parse_args()

    print("[verify_artifact] Running Hyperblocking artifact checks...")
    check_compiler_and_header()
    check_host_self_test()
    check_real_corpus()
    check_silicon_jsons(args.allow_pending_h100)
    check_standalone_and_dramsim_jsons()
    check_summary_macros_and_tex()
    print("[verify_artifact] ALL CHECKS PASSED (offline CPU checks need no GPU).")
    print("[verify_artifact] GPU silicon re-execution (requires NVIDIA hardware or Modal): modal run sim/run_modal_gpu.py --gpu T4,A100,H100 --mode rev3_unified")


if __name__ == "__main__":
    main()
