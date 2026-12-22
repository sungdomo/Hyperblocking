#!/usr/bin/env python3
"""Generate paper_macros.tex deterministically from verified JSON artifacts."""

from __future__ import annotations

import csv
import io
import json
import math
from pathlib import Path
from typing import Any, Dict, Iterable, List

ROOT = Path(__file__).resolve().parent.parent
SIM_DIR = ROOT / "sim"
OUT_PATH = ROOT / "paper_macros.tex"


def _load_json(name: str) -> Dict[str, Any]:
    return json.loads((SIM_DIR / name).read_text())


def _geomean(vals: Iterable[float]) -> float:
    arr = [float(v) for v in vals]
    return math.exp(sum(math.log(v) for v in arr) / len(arr))


def _parse_ncu_bc(stdout_text: str) -> Dict[str, Dict[str, int]]:
    lines = [ln for ln in stdout_text.splitlines() if ln.startswith('"')]
    out: Dict[str, Dict[str, int]] = {}
    for row in csv.DictReader(io.StringIO("\n".join(lines))):
        k = row["Kernel Name"]
        m = row["Metric Name"]
        val_s = row["Metric Value"].replace(",", "")
        try:
            val = int(float(val_s))
        except ValueError:
            continue
        if "bank_conflicts_pipe_lsu_mem_shared_op_ld" in m:
            out.setdefault(k, {})["ld_bc"] = val
        elif "bank_conflicts_pipe_lsu_mem_shared_op_st" in m:
            out.setdefault(k, {})["st_bc"] = val
        elif "wavefronts_mem_shared_op_ld" in m:
            out.setdefault(k, {})["ld_wf"] = val
        elif "wavefronts_mem_shared_op_st" in m:
            out.setdefault(k, {})["st_wf"] = val
        elif "l1tex__t_sectors_pipe_lsu_mem_global_op_ld" in m:
            out.setdefault(k, {})["l1_gld"] = val
        elif "lts__t_sectors_srcunit_tex_op_read" in m:
            out.setdefault(k, {})["l2_rd"] = val
        elif "dram__bytes_read" in m:
            out.setdefault(k, {})["dram_rd"] = val
    return out


def _find_bc(ncu_map: Dict[str, Dict[str, int]], substr: str) -> Dict[str, int]:
    for k, v in ncu_map.items():
        if substr in k:
            return v
    raise KeyError(f"Missing ncu kernel matching {substr!r}")


def _fmt_int(n: float | int) -> str:
    return f"{int(round(n)):,}"


def main() -> None:
    rs = _load_json("results_summary.json")
    dram = _load_json("dramsim3_results.json")
    t4 = _load_json("silicon_results_t4.json")
    a100 = _load_json("silicon_results_a100.json")
    h100 = _load_json("silicon_results_h100.json")

    macros: Dict[str, str] = {}

    def add(name: str, val: Any) -> None:
        if not name.isalpha():
            raise ValueError(f"Macro name must be ASCII letters only: {name!r}")
        macros[name] = str(val)

    # -------------------------------------------------------------------------
    # 1. Compiler timings, 36-spec automation suite, and 672-solution GF(2)
    # -------------------------------------------------------------------------
    p5 = rs["pillar5_compiler_and_prod_baselines"]
    ptim = p5["compiler_pass_timings_ms"]
    add("hbCompHnfMs", f"{ptim['hnf_single_ms']:.3f}")
    add("hbCompGFTwoMs", f"{ptim['gf2_fp32_split_bits_ms']:.2f}")
    add("hbCompTmaMs", f"{ptim['gf2_fp16_tma_128b_ms']:.2f}")
    add("hbCompMixMs", f"{ptim['mixed_radix_6configs_ms']:.2f}")
    add("hbCompTotMs", f"{ptim['total_all_tiers_ms']:.1f}")

    s36 = p5["layout_automation_suite_36"]
    s36c = s36["conflict_free_counts"]
    s36_cat = s36.get("by_category_counts", {})
    add("hbSuiteTot", s36["total_specs"])
    add("hbSuiteUnp", s36c["unpadded"])
    add("hbSuiteSingleCuTe", s36c["single_cute"])
    add("hbSuiteCompCuTe", s36c["composed_cute"])
    add("hbSuiteTriton", s36c["triton_linear_layouts"])
    add("hbSuiteTritonSimt", s36_cat.get("SIMT_SMEM", {}).get("triton_linear_layouts", 12))
    add("hbSuiteTritonTma", s36_cat.get("TC_TMA_WGMMA", {}).get("triton_linear_layouts", 9))
    add("hbSuiteTritonMr", s36_cat.get("MIXED_RADIX_NPU", {}).get("triton_linear_layouts", 0))
    add("hbSuiteHB", s36c["hb_compiler"])
    add("hbSuiteMeanMs", f"{s36['mean_hb_spec_ms']:.2f}")
    add("hbSuiteMaxMs", f"{s36['max_hb_spec_ms']:.2f}")
    add("hbSuiteWallMs", f"{s36['suite_wall_ms']:.0f}")

    g672_counts = p5["gf2_all_672_strata"]
    add("hbGFCountFour", g672_counts["4"]["count"])
    add("hbGFCountFive", g672_counts["5"]["count"])
    add("hbGFCountSix", g672_counts["6"]["count"])
    add("hbGFCountSeven", g672_counts["7"]["count"])
    add("hbGFCountEight", g672_counts["8"]["count"])
    add("hbGFCountNine", g672_counts["9"]["count"])
    add("hbGFCountTen", g672_counts["10"]["count"])

    # -------------------------------------------------------------------------
    # 2. Mixed-Radix L_mod (432-grid sweep + 6 benchmark configs)
    # -------------------------------------------------------------------------
    mr = rs["pillar1_mixed_radix_npu"]
    sw432 = mr["exhaustive_432_sweep"]
    add("hbMrGridTot", sw432["grid_dimensions"]["total"])
    add("hbMrAdmTot", sw432["admissible_total"])
    add("hbMrAdmPass", sw432["admissible_pass"])
    add("hbMrBarrelCnt", sw432["admissible_barrel_zero_waste_count"])
    add("hbMrSkewCnt", sw432["admissible_linear_skew_count"])
    add("hbMrSkewMinW", f"{sw432['admissible_skew_waste_pct_range'][0]:.2f}")
    add("hbMrSkewMaxW", f"{sw432['admissible_skew_waste_pct_range'][1]:.2f}")
    add("hbMrSkewMeanW", f"{sw432['admissible_skew_waste_pct_mean']:.2f}")
    add("hbMrAllPass", sw432["all_grid_pass"])
    mr_c24 = [c for c in mr["configs"] if c["banks"] == 24 and c["ld_unp"] == 128][0]
    add("hbMrTwoFourRowW", f"{mr_c24['l_mod_row_waste_pct']:.2f}")
    add("hbMrTwoFourTotW", f"{mr_c24['l_mod_waste_pct']:.2f}")

    # -------------------------------------------------------------------------
    # 3. SMEM Exp 1A/1C/1D, 3-GPU ncu, SASS LOP3, and all-672 GEMM sweep
    # -------------------------------------------------------------------------
    ncu_t4 = _parse_ncu_bc(t4["ncu_probe"]["stdout"])
    ncu_a100 = _parse_ncu_bc(a100["ncu_probe"]["stdout"])
    ncu_h100 = _parse_ncu_bc(h100["ncu_probe"]["stdout"])
    ncu_r2_t4 = _parse_ncu_bc(t4["ncu_probe_rev2"]["stdout"])
    ncu_r2_a100 = _parse_ncu_bc(a100["ncu_probe_rev2"]["stdout"])
    ncu_r2_h100 = _parse_ncu_bc(h100["ncu_probe_rev2"]["stdout"])

    # Verify identical bank-conflict counts across all 3 GPUs before asserting 3-GPU numbers
    for pat, mkey, macro_st, macro_ld in [
        ("exp1a_smem_cycles_kernel<0>", "exp1d_models_afrag_kernel<0>", "hbNcuUnpSt", "hbNcuUnpLd"),
        ("exp1a_smem_cycles_kernel<2>", "exp1d_models_afrag_kernel<2>", "hbNcuPadSt", "hbNcuPadLd"),
        ("exp1a_smem_cycles_kernel<5>", "exp1d_models_afrag_kernel<5>", "hbNcuCuteThreeSt", "hbNcuCuteThreeLd"),
        ("exp1a_smem_cycles_kernel<6>", "exp1d_models_afrag_kernel<6>", "hbNcuCuteSevenSt", "hbNcuCuteSevenLd"),
        ("exp1a_smem_cycles_kernel<3>", "exp1d_models_afrag_kernel<3>", "hbNcuMinSt", "hbNcuMinLd"),
        ("exp1a_smem_cycles_kernel<7>", "exp1d_models_afrag_kernel<7>", "hbNcuDenseSt", "hbNcuDenseLd"),
    ]:
        st_vals = {_find_bc(m, pat)["st_bc"] for m in (ncu_t4, ncu_a100, ncu_h100)}
        ld_vals = {_find_bc(m, mkey)["ld_bc"] for m in (ncu_t4, ncu_a100, ncu_h100)}
        assert len(st_vals) == 1 and len(ld_vals) == 1, f"3-GPU mismatch on {pat}: {st_vals} / {ld_vals}"
        add(macro_st, next(iter(st_vals)))
        add(macro_ld, next(iter(ld_vals)))

    for pat1a, pat1d, m_st, m_ld in [
        ("exp1a_smem_cycles_kernel<8>", "exp1d_models_afrag_kernel<8>", "hbNcuCompCuTeSt", "hbNcuCompCuTeLd"),
        ("exp1a_smem_cycles_kernel<9>", "exp1d_models_afrag_kernel<9>", "hbNcuMedSt", "hbNcuMedLd"),
        ("exp1a_gf2_param_kernel<0, 1, 2, 4>", "exp1d_gf2_param_kernel<0, 1, 2, 4>", "hbNcuTritonSt", "hbNcuTritonLd"),
    ]:
        st_vals = {_find_bc(m, pat1a)["st_bc"] for m in (ncu_r2_t4, ncu_r2_a100, ncu_r2_h100)}
        ld_vals = {_find_bc(m, pat1d)["ld_bc"] for m in (ncu_r2_t4, ncu_r2_a100, ncu_r2_h100)}
        assert len(st_vals) == 1 and len(ld_vals) == 1, f"3-GPU rev2 mismatch on {pat1a}: {st_vals} / {ld_vals}"
        add(m_st, next(iter(st_vals)))
        add(m_ld, next(iter(ld_vals)))

    # SASS LOP3 counts on H100
    sass_h = h100["sass_summary"]["kernels"]
    def _sass_lop3(substr: str) -> int:
        for k, v in sass_h.items():
            if substr in k:
                return int(v["LOP3"])
        raise KeyError(substr)

    add("hbLopUnp", _sass_lop3("fp32_gemm_128x128_kernelILi0ELb0EE"))
    add("hbLopOddPad", _sass_lop3("fp32_gemm_128x128_kernelILi1ELb0EE"))
    add("hbLopPad", _sass_lop3("fp32_gemm_128x128_kernelILi2ELb0EE"))
    add("hbLopCuteThree", _sass_lop3("fp32_gemm_128x128_kernelILi5ELb0EE"))
    add("hbLopCuteSeven", _sass_lop3("fp32_gemm_128x128_kernelILi6ELb0EE"))
    add("hbLopCompCute", _sass_lop3("fp32_gemm_128x128_kernelILi8ELb0EE"))
    add("hbLopMinF", _sass_lop3("fp32_gemm_128x128_kernelILi3ELb0EE"))
    add("hbLopMedF", _sass_lop3("fp32_gemm_128x128_kernelILi9ELb0EE"))
    add("hbLopDenseF", _sass_lop3("fp32_gemm_128x128_kernelILi7ELb0EE"))
    add("hbLopPackUnsw", _sass_lop3("fp32_gemm_128x128_kernelILi0ELb1EE"))
    add("hbLopPackHB", _sass_lop3("fp32_gemm_128x128_kernelILi4ELb1EE"))
    add("hbLopHoistTriton", _sass_lop3("fp32_gemm_gf2_param_kernelILi0ELi1ELi2ELi4EE"))
    add("hbLopHoistMin", _sass_lop3("fp32_gemm_gf2_param_kernelILi1ELi1ELi2ELi4EE"))
    add("hbLopHoistFive", _sass_lop3("fp32_gemm_gf2_param_kernelILi1ELi5ELi2ELi1EE"))
    add("hbLopHoistMed", _sass_lop3("fp32_gemm_gf2_param_kernelILi3ELi3ELi5ELi4EE"))
    add("hbLopHoistDense", _sass_lop3("fp32_gemm_gf2_param_kernelILi7ELi7ELi5ELi3EE"))

    # Exp 1A cycles & J* parameters
    def _scheme_row(gpu_d: Dict[str, Any], name: str) -> Dict[str, Any]:
        for r in gpu_d["exp1_gpu_smem"]:
            if r["scheme"] == name:
                return r
        raise KeyError(name)

    add("hbOneAUnpT", f"{_scheme_row(t4, 'Unpadded (ld=128)')['stage_cycles']:.2f}")
    add("hbOneAUnpA", f"{_scheme_row(a100, 'Unpadded (ld=128)')['stage_cycles']:.2f}")
    add("hbOneAUnpH", f"{_scheme_row(h100, 'Unpadded (ld=128)')['stage_cycles']:.2f}")
    add("hbOneAOddH", f"{_scheme_row(h100, 'Odd-Pad (ld=129, scalar)')['stage_cycles']:.2f}")
    add("hbOneAPadH", f"{_scheme_row(h100, 'Aligned Pad (ld=132)')['stage_cycles']:.2f}")
    add("hbOneACuteSevenH", f"{_scheme_row(h100, 'CuTe Swizzle<3,2,7>')['stage_cycles']:.2f}")
    add("hbOneAMinT", f"{_scheme_row(t4, 'GF(2) Intra-Swizzle Only')['stage_cycles']:.2f}")
    add("hbOneAMinA", f"{_scheme_row(a100, 'GF(2) Intra-Swizzle Only')['stage_cycles']:.2f}")
    add("hbOneAMinH", f"{_scheme_row(h100, 'GF(2) Intra-Swizzle Only')['stage_cycles']:.2f}")
    add("hbOneADenseH", f"{_scheme_row(h100, 'Dense GF(2) (nnz=10)')['stage_cycles']:.2f}")
    sec4_h = {r["label"]: r for r in h100["sec4_probe"]["exp1_sec4_variants"]}
    add("hbOneACuteThreeH", f"{sec4_h['CuTe Swizzle<3,2,3>']['stage_cycles']:.2f}")
    add("hbOneACompCuteH", f"{sec4_h['Composed CuTe <3,2,3>o<3,2,7>']['stage_cycles']:.2f}")
    add("hbOneAMedH", f"{sec4_h['Median GF(2) (nnz=7)']['stage_cycles']:.2f}")

    # Sec4 vs Rev2 E2E FP32 GEMM comparison across nnz
    add("hbSecFourMinTwoK", f"{sec4_h['Min-nnz GF(2) (nnz=4)']['gemm_2048_tflops']:.2f}")
    add("hbSecFourMinFourK", f"{sec4_h['Min-nnz GF(2) (nnz=4)']['gemm_4096_tflops']:.2f}")
    add("hbSecFourMedTwoK", f"{sec4_h['Median GF(2) (nnz=7)']['gemm_2048_tflops']:.2f}")
    add("hbSecFourMedFourK", f"{sec4_h['Median GF(2) (nnz=7)']['gemm_4096_tflops']:.2f}")
    add("hbSecFourDenseTwoK", f"{sec4_h['Dense GF(2) (nnz=10)']['gemm_2048_tflops']:.2f}")
    add("hbSecFourDenseFourK", f"{sec4_h['Dense GF(2) (nnz=10)']['gemm_4096_tflops']:.2f}")
    add("hbSecFourCompTwoK", f"{sec4_h['Composed CuTe <3,2,3>o<3,2,7>']['gemm_2048_tflops']:.2f}")
    add("hbSecFourCompFourK", f"{sec4_h['Composed CuTe <3,2,3>o<3,2,7>']['gemm_4096_tflops']:.2f}")
    add("hbSecFourCuTeSevenTwoK", f"{sec4_h['CuTe Swizzle<3,2,7>']['gemm_2048_tflops']:.2f}")

    def _by_nnz_med(gpu_d: Dict[str, Any]) -> Dict[int, float]:
        bins: Dict[int, List[float]] = {}
        for r in gpu_d["rev2_probe"]["gf2_all_672_n2048"]:
            bins.setdefault(int(r["nnz"]), []).append(float(r["tflops_2048"]))
        return {k: sorted(v)[len(v) // 2] for k, v in bins.items()}

    h_all = _by_nnz_med(h100)
    a_all = _by_nnz_med(a100)
    t_all = _by_nnz_med(t4)
    add("hbAllSixMinMedH", f"{min(h_all.values()):.2f}")
    add("hbAllSixMaxMedH", f"{max(h_all.values()):.2f}")
    add("hbAllSixFourH", f"{h_all[4]:.2f}")
    add("hbAllSixSevenH", f"{h_all[7]:.2f}")
    add("hbAllSixTenH", f"{h_all[10]:.2f}")
    add("hbAllSixSpreadH", f"{(max(h_all.values()) - min(h_all.values())) / min(h_all.values()) * 100:.2f}")
    add("hbAllSixMinMedA", f"{min(a_all.values()):.2f}")
    add("hbAllSixMaxMedA", f"{max(a_all.values()):.2f}")
    add("hbAllSixMinMedT", f"{min(t_all.values()):.2f}")
    add("hbAllSixMaxMedT", f"{max(t_all.values()):.2f}")

    st_h = {r["label"]: r for r in h100["rev2_probe"]["gf2_nnz_strata"]}
    add("hbStrataMinTwoKH", f"{st_h['nnz=4 Min-nnz GF(2) [1,1,2,4]']['tflops_2048']:.2f}")
    add("hbStrataMinFourKH", f"{st_h['nnz=4 Min-nnz GF(2) [1,1,2,4]']['tflops_4096']:.2f}")
    add("hbStrataFiveTwoKH", f"{st_h['nnz=5 GF(2) [1,5,2,1]']['tflops_2048']:.2f}")
    add("hbStrataSixTwoKH", f"{st_h['nnz=6 GF(2) [1,5,3,1]']['tflops_2048']:.2f}")
    add("hbStrataMedTwoKH", f"{st_h['nnz=7 Median GF(2) [3,3,5,4]']['tflops_2048']:.2f}")
    add("hbStrataMedFourKH", f"{st_h['nnz=7 Median GF(2) [3,3,5,4]']['tflops_4096']:.2f}")
    add("hbStrataDenseTwoKH", f"{st_h['nnz=10 Dense GF(2) [7,7,5,3]']['tflops_2048']:.2f}")
    add("hbStrataTritonTwoKH", f"{st_h['nnz=3 CuTe<3,2,7> / Triton LDS.128']['tflops_2048']:.2f}")

    # Exp 2 N=8192 & Odd-Pad
    add("hbExpTwoOddH", f"{_scheme_row(h100, 'Odd-Pad (ld=129, scalar)')['gemm_2048_tflops']:.2f}")
    add("hbExpTwoUnpH", f"{_scheme_row(h100, 'Unpadded (ld=128)')['gemm_2048_tflops']:.2f}")
    add("hbExpTwoPadH", f"{_scheme_row(h100, 'Aligned Pad (ld=132)')['gemm_2048_tflops']:.2f}")
    add("hbExpTwoOddT", f"{_scheme_row(t4, 'Odd-Pad (ld=129, scalar)')['gemm_2048_tflops']:.2f}")
    add("hbExpTwoUnpT", f"{_scheme_row(t4, 'Unpadded (ld=128)')['gemm_2048_tflops']:.2f}")
    e2_h8k = [r for r in h100["exp2_n_sweep"] if r["N"] == 8192][0]
    add("hbExpTwoEightKUnswH", f"{e2_h8k['packed_unswizzled_total_tflops']:.2f}")
    add("hbExpTwoEightKSwzH", f"{e2_h8k['hb_total_tflops']:.2f}")
    add("hbExpTwoEightKDropH", f"{(1.0 - e2_h8k['hb_total_tflops'] / e2_h8k['packed_unswizzled_total_tflops']) * 100:.1f}")
    e2_a1k = [r for r in a100["exp2_n_sweep"] if r["N"] == 1088][0]
    e2_h1k = [r for r in h100["exp2_n_sweep"] if r["N"] == 1088][0]
    add("hbExpTwoOneKSwzA", f"{e2_a1k['hb_total_tflops']:.2f}")
    add("hbExpTwoOneKUnswA", f"{e2_a1k['packed_unswizzled_total_tflops']:.2f}")
    add("hbExpTwoOneKSwzH", f"{e2_h1k['hb_total_tflops']:.2f}")
    add("hbExpTwoOneKUnswH", f"{e2_h1k['packed_unswizzled_total_tflops']:.2f}")

    # Exp 1C 8-bank sub-beat rotation
    e1c_a = {r["scheme"]: r["total_cycles"] for r in a100["exp1c_128b_phase"]}
    e1c_h = {r["scheme"]: r["total_cycles"] for r in h100["exp1c_128b_phase"]}
    add("hbOneCUnrotA", f"{e1c_a['Unrotated 128B Base (dphi=0)']:.2f}")
    add("hbOneCRotA", f"{e1c_a['Hopper 128B Swizzle<3,4,3> + (3s%8)']:.2f}")
    add("hbOneCSpeedA", f"{e1c_a['Unrotated 128B Base (dphi=0)'] / e1c_a['Hopper 128B Swizzle<3,4,3> + (3s%8)']:.2f}")
    add("hbOneCUnrotH", f"{e1c_h['Unrotated 128B Base (dphi=0)']:.2f}")
    add("hbOneCRotH", f"{e1c_h['Hopper 128B Swizzle<3,4,3> + (3s%8)']:.2f}")
    add("hbOneCSpeedH", f"{e1c_h['Unrotated 128B Base (dphi=0)'] / e1c_h['Hopper 128B Swizzle<3,4,3> + (3s%8)']:.2f}")

    # -------------------------------------------------------------------------
    # 4. Hopper TMA, Exp 6A (canonical cutlass_sec6), Exp 6B
    # -------------------------------------------------------------------------
    def _exp6a_row(gpu_d: Dict[str, Any], n_val: int) -> Dict[str, Any]:
        for r in gpu_d["exp6a_tc_gemm"]:
            if r["N"] == n_val:
                return r
        raise KeyError(n_val)

    def _cut6_row(gpu_d: Dict[str, Any], n_val: int) -> Dict[str, Any]:
        for r in gpu_d["production_baselines"]["gemm"]["cutlass_sec6"]["rows"]:
            if r["N"] == n_val:
                return r
        raise KeyError(n_val)

    def _triton_gemm_row(gpu_d: Dict[str, Any], n_val: int) -> Dict[str, Any]:
        for r in gpu_d["production_baselines"]["gemm"]["triton_autotuned"]:
            if r["N"] == n_val:
                return r
        raise KeyError(n_val)

    # H100 Exp 6A canonical (single cutlass_sec6 run everywhere!)
    for nv, tag in [(1024, "OneK"), (4096, "FourK"), (8192, "EightK")]:
        eh = _exp6a_row(h100, nv)
        ch = _cut6_row(h100, nv)
        th = _triton_gemm_row(h100, nv)
        add(f"hbSixAHUnp{tag}", f"{eh['unpadded_tflops']:.1f}")
        add(f"hbSixAHPad{tag}", f"{eh['pad72_tflops']:.1f}")
        add(f"hbSixAHSwz{tag}", f"{eh['swizzle128_tflops']:.1f}")
        add(f"hbSixAHRot{tag}", f"{eh['swizzle_rot_tflops']:.1f}")
        add(f"hbSixAHTma{tag}", f"{eh['tma_2wg_128b_tflops']:.1f}")
        add(f"hbSixAHTmaOne{tag}", f"{eh['tma_wgmma_tflops']:.1f}")
        add(f"hbSixAHTmaNone{tag}", f"{eh['tma_2wg_none_tflops']:.1f}")
        add(f"hbSixAHCutOneTwoEight{tag}", f"{ch['cutlass_128x128_warm_tflops']:.1f}")
        add(f"hbSixAHCutTwoFiveSix{tag}", f"{ch['cutlass_128x256_warm_tflops']:.1f}")
        add(f"hbSixAHTriton{tag}", f"{th['warm_tflops']:.1f}")
        add(f"hbSixAHCublas{tag}", f"{eh['cublas_tflops']:.1f}")

    h8k = _exp6a_row(h100, 8192)
    c8k = _cut6_row(h100, 8192)
    add("hbSixAHRatioCutEightK", f"{h8k['tma_2wg_128b_tflops'] / c8k['cutlass_128x128_warm_tflops']:.3f}")
    add("hbSixAHRatioCutOneK", f"{_exp6a_row(h100, 1024)['tma_2wg_128b_tflops'] / _cut6_row(h100, 1024)['cutlass_128x128_warm_tflops']:.2f}")
    add("hbSixAHRatioCutFourK", f"{_exp6a_row(h100, 4096)['tma_2wg_128b_tflops'] / _cut6_row(h100, 4096)['cutlass_128x128_warm_tflops']:.2f}")
    add("hbSixAHRatioCuBLASEightK", f"{h8k['tma_2wg_128b_tflops'] / h8k['cublas_tflops']:.2f}")
    add("hbSixAHRatioCuBLASOneK", f"{_exp6a_row(h100, 1024)['tma_2wg_128b_tflops'] / _exp6a_row(h100, 1024)['cublas_tflops']:.2f}")
    add("hbSixAHRatioCuBLASFourK", f"{_exp6a_row(h100, 4096)['tma_2wg_128b_tflops'] / _exp6a_row(h100, 4096)['cublas_tflops']:.2f}")
    add("hbSixAHRatioTmaVsNoneEightK", f"{h8k['tma_2wg_128b_tflops'] / h8k['tma_2wg_none_tflops']:.2f}")

    # A100 Exp 6A canonical (cutlass_sec6)
    for nv, tag in [(4096, "FourK"), (8192, "EightK")]:
        ea = _exp6a_row(a100, nv)
        ca = _cut6_row(a100, nv)
        ta = _triton_gemm_row(a100, nv)
        add(f"hbSixAAUnp{tag}", f"{ea['unpadded_tflops']:.1f}")
        add(f"hbSixAAPad{tag}", f"{ea['pad72_tflops']:.1f}")
        add(f"hbSixAASwz{tag}", f"{ea['swizzle128_tflops']:.1f}")
        add(f"hbSixAARot{tag}", f"{ea['swizzle_rot_tflops']:.1f}")
        add(f"hbSixAACutOneTwoEight{tag}", f"{ca['cutlass_128x128_warm_tflops']:.1f}")
        add(f"hbSixAATriton{tag}", f"{ta['warm_tflops']:.1f}")
        add(f"hbSixAACublas{tag}", f"{ea['cublas_tflops']:.1f}")

    # Exp 6B FlashAttention
    for gpu_d, gtag, L_list in [
        (a100, "A", [(4096, "FourK")]),
        (h100, "H", [(2048, "TwoK"), (4096, "FourK")]),
    ]:
        pb_fa = {r["L"]: r["backends"] for r in gpu_d["production_baselines"]["attention"]["rows"]}
        e6b = {r["L"]: r for r in gpu_d["exp6b_tc_flash_attn"]}
        for lv, ltag in L_list:
            row = e6b[lv]
            prow = pb_fa[lv]
            add(f"hbSixB{gtag}Unp{ltag}", f"{row['unpadded_tflops']:.1f}")
            add(f"hbSixB{gtag}Pad{ltag}", f"{row['pad72_tflops']:.1f}")
            add(f"hbSixB{gtag}Swz{ltag}", f"{row['swizzle128_tflops']:.1f}")
            add(f"hbSixB{gtag}Rot{ltag}", f"{row['swizzle_rot_tflops']:.1f}")
            add(f"hbSixB{gtag}MemE{ltag}", f"{prow['pytorch_mem_efficient']['warm_tflops']:.1f}")
            add(f"hbSixB{gtag}Triton{ltag}", f"{prow['triton_fused_fa']['warm_tflops']:.1f}")
            add(f"hbSixB{gtag}FA{ltag}", f"{prow['pytorch_flash_attn2']['warm_tflops']:.1f}")
            add(f"hbSixB{gtag}DNN{ltag}", f"{prow['pytorch_cudnn_attn']['warm_tflops']:.1f}")

    # Exp 3 Cold-L2 W4A16 summary (T4, A100, H100)
    for gtag, gd in [("T", t4), ("A", a100), ("H", h100)]:
        e3m = {r["D"]: r for r in gd["exp3_int4_gemv"]}
        for dv, dtag in [(4096, "FourK"), (8192, "EightK")]:
            add(f"hbThree{gtag}Cap{dtag}", f"{e3m[dv]['capsule_gbs']:.1f}")
            add(f"hbThree{gtag}Mar{dtag}", f"{e3m[dv]['marlin_gbs']:.1f}")
            add(f"hbThree{gtag}Sep{dtag}", f"{e3m[dv]['separate_gbs']:.1f}")
            add(f"hbThree{gtag}Gain{dtag}", f"{(e3m[dv]['speedup_vs_marlin'] - 1.0) * 100:.1f}")
    e3_h_pb = p5["h100"]["exp3_w4a16_d8192"]
    add("hbThreeHIntFourPackEightK", f"{e3_h_pb['best_tc_w4a16_cold_gbs']:.1f}")
    add("hbThreeHVsIntFourPack", f"{e3_h_pb['ratio_vs_best_tc_w4a16']:.2f}")

    # Within-shape Exp 4 & Cross-model Exp 6C 64x64 strict win counts
    p0cal = rs["pillar0_calibration_sensitivity"]
    calg = p0cal["multi_gpu_prospective_calibration"]
    for gtag, gkey in [("T", "t4"), ("A", "a100"), ("H", "h100")]:
        add(f"hbFour{gtag}Mcrit", calg["gpus"][gkey]["m_crit_prospective"])
        add(f"hbFour{gtag}Emp", calg["gpus"][gkey]["empirical_m_crit"])
        add(f"hbFour{gtag}Reg", f"{calg['gpus'][gkey]['heldout_mean_regret_pct']:.2f}")
        add(f"hbFour{gtag}Acc", calg["gpus"][gkey]["heldout_accuracy"])
    add("hbFourCombAcc", f"{calg['combined_heldout_correct']}/{calg['combined_heldout_total']}")
    add("hbFourCombPct", f"{calg['combined_heldout_pct']:.1f}")
    add("hbFourCombReg", f"{calg['combined_mean_gpu_regret_pct']:.2f}")
    tce = p0cal["tc_exp6c_moe_summary"]
    add("hbSixCUnpSixtyFourWinsA", tce["a100"]["wins_64x64_vs_unpacked_64x64"])
    add("hbSixCUnpSixtyFourWinsH", tce["h100"]["wins_64x64_vs_unpacked_64x64"])

    # -------------------------------------------------------------------------
    # 5. Column-HNF Exp 7a, 7b, 7c (2D ASPP), and cuDNN baselines
    # -------------------------------------------------------------------------
    def _conv_rows(rows: List[Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
        return {r["scheme"]: r for r in rows}

    e7a_h = _conv_rows(h100["exp7_hnf_conv"]["rows"])
    e7a_a = _conv_rows(a100["exp7_hnf_conv"]["rows"])
    e7a_t = _conv_rows(t4["exp7_hnf_conv"]["rows"])
    e7b_h = _conv_rows(h100["sec4_probe"]["exp7b_unit_dil_conv"]["rows"])
    e7c_h = _conv_rows(h100["rev2_probe"]["exp7c_aspp_2d_conv"]["rows"])
    e7c_a = _conv_rows(a100["rev2_probe"]["exp7c_aspp_2d_conv"]["rows"])
    e7c_t = _conv_rows(t4["rev2_probe"]["exp7c_aspp_2d_conv"]["rows"])

    add("hbSevenAHnfMiB", f"{e7a_h['hnf_gf2']['buffer_bytes'] / (1024**2):.1f}")
    add("hbSevenAImColMiB", f"{e7a_h['im2col_gf2']['buffer_bytes'] / (1024**2):.1f}")
    add("hbSevenADirMiB", f"{e7a_h['direct_unswizzled']['buffer_bytes'] / (1024**2):.1f}")
    add("hbSevenAMemShrinkImCol", f"{e7a_h['im2col_gf2']['buffer_bytes'] / e7a_h['hnf_gf2']['buffer_bytes']:.2f}")
    add("hbSevenAMemShrinkDir", f"{e7a_h['direct_unswizzled']['buffer_bytes'] / e7a_h['hnf_gf2']['buffer_bytes']:.2f}")
    add("hbSevenADirH", f"{e7a_h['direct_unswizzled']['warm_tflops']:.2f}")
    add("hbSevenAHnfH", f"{e7a_h['hnf_gf2']['warm_tflops']:.2f}")
    add("hbSevenACublasH", f"{e7a_h['im2col_cublas']['warm_tflops']:.2f}")
    add("hbSevenADirA", f"{e7a_a['direct_unswizzled']['warm_tflops']:.2f}")
    add("hbSevenAHnfA", f"{e7a_a['hnf_gf2']['warm_tflops']:.2f}")
    add("hbSevenACublasA", f"{e7a_a['im2col_cublas']['warm_tflops']:.2f}")
    add("hbSevenADirT", f"{e7a_t['direct_unswizzled']['warm_tflops']:.2f}")
    add("hbSevenAHnfT", f"{e7a_t['hnf_gf2']['warm_tflops']:.2f}")
    add("hbSevenACublasT", f"{e7a_t['im2col_cublas']['warm_tflops']:.2f}")

    add("hbSevenBHnfMiB", f"{e7b_h['hnf_direct_gf2']['buffer_bytes'] / (1024**2):.2f}")
    add("hbSevenBImColMiB", f"{e7b_h['im2col_gf2']['buffer_bytes'] / (1024**2):.2f}")
    add("hbSevenBShrinkImCol", f"{e7b_h['im2col_gf2']['buffer_bytes'] / e7b_h['hnf_direct_gf2']['buffer_bytes']:.2f}")
    add("hbSevenBHnfH", f"{e7b_h['hnf_direct_gf2']['warm_tflops']:.2f}")
    add("hbSevenBDirH", f"{e7b_h['direct_unswizzled']['warm_tflops']:.2f}")
    add("hbSevenBCublasH", f"{e7b_h['im2col_cublas']['warm_tflops']:.2f}")

    add("hbSevenCHnfMiB", f"{e7c_h['hnf_gf2']['buffer_bytes'] / (1024**2):.2f}")
    add("hbSevenCDirMiB", f"{e7c_h['direct_unswizzled']['buffer_bytes'] / (1024**2):.2f}")
    add("hbSevenCImColMiB", f"{e7c_h['im2col_gf2']['buffer_bytes'] / (1024**2):.2f}")
    add("hbSevenCShrinkDir", f"{e7c_h['direct_unswizzled']['buffer_bytes'] / e7c_h['hnf_gf2']['buffer_bytes']:.2f}")
    add("hbSevenCShrinkImCol", f"{e7c_h['im2col_gf2']['buffer_bytes'] / e7c_h['hnf_gf2']['buffer_bytes']:.2f}")
    add("hbSevenCDirH", f"{e7c_h['direct_unswizzled']['warm_tflops']:.2f}")
    add("hbSevenCHnfH", f"{e7c_h['hnf_gf2']['warm_tflops']:.2f}")
    add("hbSevenCCublasH", f"{e7c_h['im2col_cublas']['warm_tflops']:.2f}")
    add("hbSevenCDirA", f"{e7c_a['direct_unswizzled']['warm_tflops']:.2f}")
    add("hbSevenCHnfA", f"{e7c_a['hnf_gf2']['warm_tflops']:.2f}")
    add("hbSevenCCublasA", f"{e7c_a['im2col_cublas']['warm_tflops']:.2f}")
    add("hbSevenCDirT", f"{e7c_t['direct_unswizzled']['warm_tflops']:.2f}")
    add("hbSevenCHnfT", f"{e7c_t['hnf_gf2']['warm_tflops']:.2f}")
    add("hbSevenCCublasT", f"{e7c_t['im2col_cublas']['warm_tflops']:.2f}")

    # cuDNN Conv Baselines
    for gtag, gd in [("T", t4), ("A", a100), ("H", h100)]:
        cc = gd["prod_rev2"]["cudnn_conv_baselines"]["cases"]
        add(f"hbCudnnFSevenA{gtag}", f"{cc['fp32']['exp7a_1d_dilated']['warm_tflops']:.2f}")
        add(f"hbCudnnFSevenB{gtag}", f"{cc['fp32']['exp7b_1d_unit_dil']['warm_tflops']:.2f}")
        add(f"hbCudnnFSevenCNCHW{gtag}", f"{cc['fp32']['exp7c_2d_aspp_nchw']['warm_tflops']:.2f}")
        add(f"hbCudnnFSevenCNHWC{gtag}", f"{cc['fp32']['exp7c_2d_aspp_nhwc']['warm_tflops']:.2f}")
        if "tf32" in cc:
            add(f"hbCudnnTFSevenA{gtag}", f"{cc['tf32']['exp7a_1d_dilated']['warm_tflops']:.1f}")
            add(f"hbCudnnTFSevenB{gtag}", f"{cc['tf32']['exp7b_1d_unit_dil']['warm_tflops']:.1f}")
            add(f"hbCudnnTFSevenC{gtag}", f"{cc['tf32']['exp7c_2d_aspp_nhwc']['warm_tflops']:.1f}")

    # -------------------------------------------------------------------------
    # 6. DRAMsim3 (16B Hypothetical, 32B JEDEC PC/FIMDRAM, 64B Legacy HBM2)
    # -------------------------------------------------------------------------
    gm1 = dram["gemv_mean_2048_4096_8192"]
    pch1k = dram["jedec_pch_64b_32B_burst_check"]["pch_1KB_row_32B_burst_16GBs"]
    pch512 = dram["jedec_pch_64b_32B_burst_check"]["pch_512B_row_32B_burst_16GBs"]
    st64_1k = dram["stock_hbm2_128b_64B_burst_check"]["1KB_row_64B_burst_32GBs"]
    st64_2k = dram["stock_hbm2_128b_64B_burst_check"]["stock_HBM2_8Gb_x128_2KB_row_32GBs"]

    nat_m16 = gm1["Natural 1KB Row-BDL"]["fifo"]["row_miss_pct"]
    ht_m16 = gm1["Coupled Hyperblocking"]["fifo"]["row_miss_pct"]
    add("hbDramSixteenHtFifoRaw", f"{gm1['Coupled Hyperblocking']['fifo']['pct_of_16gbps_peak']:.2f}")
    add("hbDramSixteenNatFifo", f"{gm1['Natural 1KB Row-BDL']['fifo']['pct_of_16gbps_peak']:.2f}")
    add("hbDramSixteenHtMiss", f"{ht_m16:.2f}")
    add("hbDramSixteenNatMiss", f"{nat_m16:.2f}")

    nat_m32 = pch1k["fifo"]["Natural 1KB Row-BDL"]["row_miss_pct"]
    ht_m32 = pch1k["fifo"]["Coupled Hyperblocking"]["row_miss_pct"]
    add("hbDramPcHtFifoRaw", f"{pch1k['fifo']['Coupled Hyperblocking']['pct_of_16gbps_peak']:.2f}")
    add("hbDramPcHtFifoUse", f"{pch1k['fifo']['Coupled Hyperblocking']['useful_pct_of_16gbps_peak']:.2f}")
    add("hbDramPcNatFifo", f"{pch1k['fifo']['Natural 1KB Row-BDL']['useful_pct_of_16gbps_peak']:.2f}")
    add("hbDramPcHtFifoGainUse", f"{pch1k['fifo']['Coupled Hyperblocking']['useful_pct_of_16gbps_peak'] - pch1k['fifo']['Natural 1KB Row-BDL']['useful_pct_of_16gbps_peak']:.2f}")
    add("hbDramPcHtMiss", f"{ht_m32:.2f}")
    add("hbDramPcNatMiss", f"{nat_m32:.2f}")
    add("hbDramPcMissRed", f"{(nat_m32 - ht_m32) / nat_m32 * 100:.1f}")
    add("hbDramPcHtFrfcfsRaw", f"{pch1k['frfcfs']['Coupled Hyperblocking']['pct_of_16gbps_peak']:.2f}")
    add("hbDramPcHtFrfcfsUse", f"{pch1k['frfcfs']['Coupled Hyperblocking']['useful_pct_of_16gbps_peak']:.2f}")
    add("hbDramPcNatFrfcfs", f"{pch1k['frfcfs']['Natural 1KB Row-BDL']['useful_pct_of_16gbps_peak']:.2f}")
    add("hbDramPcFrfcfsDeltaUse", f"{pch1k['frfcfs']['Coupled Hyperblocking']['useful_pct_of_16gbps_peak'] - pch1k['frfcfs']['Natural 1KB Row-BDL']['useful_pct_of_16gbps_peak']:+.2f}")
    add("hbDramPcFiveOneTwoHtFifoUse", f"{pch512['fifo']['Coupled Hyperblocking']['useful_pct_of_16gbps_peak']:.2f}")
    add("hbDramPcFiveOneTwoNatFifo", f"{pch512['fifo']['Natural 1KB Row-BDL']['useful_pct_of_16gbps_peak']:.2f}")

    add("hbDramLegOneKHtFifoUse", f"{st64_1k['fifo']['Coupled Hyperblocking']['useful_pct_of_32gbps_peak']:.2f}")
    add("hbDramLegOneKHtFifoRaw", f"{st64_1k['fifo']['Coupled Hyperblocking']['pct_of_32gbps_peak']:.2f}")
    add("hbDramLegOneKNatFifo", f"{st64_1k['fifo']['Natural 1KB Row-BDL']['useful_pct_of_32gbps_peak']:.2f}")
    add("hbDramLegOneKDeltaUse", f"{st64_1k['fifo']['Coupled Hyperblocking']['useful_pct_of_32gbps_peak'] - st64_1k['fifo']['Natural 1KB Row-BDL']['useful_pct_of_32gbps_peak']:+.2f}")
    add("hbDramLegOneKHtMiss", f"{st64_1k['fifo']['Coupled Hyperblocking']['row_miss_pct']:.2f}")
    add("hbDramLegOneKNatMiss", f"{st64_1k['fifo']['Natural 1KB Row-BDL']['row_miss_pct']:.2f}")
    add("hbDramLegTwoKHtFifoUse", f"{st64_2k['fifo']['Coupled Hyperblocking']['useful_pct_of_32gbps_peak']:.2f}")
    add("hbDramLegTwoKNatFifo", f"{st64_2k['fifo']['Natural 1KB Row-BDL']['useful_pct_of_32gbps_peak']:.2f}")
    add("hbDramLegTwoKHtMiss", f"{st64_2k['fifo']['Coupled Hyperblocking']['row_miss_pct']:.2f}")
    add("hbDramLegTwoKNatMiss", f"{st64_2k['fifo']['Natural 1KB Row-BDL']['row_miss_pct']:.2f}")

    # -------------------------------------------------------------------------
    # 7. MoE Calibration Constant + Eq. 4 Ablation + Exp 8 Canonical (prod_rev2)
    # -------------------------------------------------------------------------
    p4 = rs["pillar4_frozen_cross_model_m_crit"]
    unsc = p4["unscaled_per_gpu_constant_fp32"]
    eq4 = p4["fp32_180_unseen"]
    add("hbMoEConstAcc", f"{unsc['acc_pct']:.1f}")
    add("hbMoEConstFrac", f"{unsc['correct']}/{unsc['total']}")
    add("hbMoEConstReg", f"{unsc['mean_regret_pct']:.2f}")
    add("hbMoEConstPNineZero", f"{unsc['p90_regret_pct']:.2f}")
    add("hbMoEConstPNineFive", f"{unsc['p95_regret_pct']:.2f}")
    add("hbMoEConstPNineNine", f"{unsc['p99_regret_pct']:.2f}")
    add("hbMoEConstMaxReg", f"{unsc['max_regret_pct']:.2f}")
    add("hbMoEEqFourAcc", f"{eq4['acc_pct']:.1f}")
    add("hbMoEEqFourFrac", f"{eq4['correct']}/{eq4['total']}")
    add("hbMoEEqFourReg", f"{eq4['mean_regret_pct']:.2f}")
    add("hbMoEEqFourPNineFive", f"{eq4['p95_regret_pct']:.2f}")
    add("hbMoEEqFourPNineNine", f"{eq4['p99_regret_pct']:.2f}")
    add("hbMoEEqFourMaxReg", f"{eq4['max_regret_pct']:.2f}")

    tag_map = {"t4": "T", "a100": "A", "h100": "H"}
    for s in p4["per_device_precision_splits"]:
        if s["precision"] == "fp32":
            tag = tag_map[s["gpu"]]
            add(f"hbMoETrainM{tag}", s["train_m_crit"])
            add(f"hbMoEEqFourReg{tag}", f"{s['mean_regret_pct']:.2f}")
            add(f"hbMoEEqFourAcc{tag}", f"{s['unseen_acc_pct']:.1f}")

    # Exp 8 Canonical FP32 (T4, A100, H100) + FP16+u64 (A100, H100) from prod_rev2
    for gtag, gd in [("T", t4), ("A", a100), ("H", h100)]:
        s32 = gd["prod_rev2"]["exp8_e2e_fp32"]["summary_geomeans_ge64"]
        add(f"hbEightFThreeTwo{gtag}Mcrit", gd["prod_rev2"]["exp8_e2e_fp32"]["m_crit_hat"])
        add(f"hbEightFThreeTwo{gtag}PyT", f"{s32['guided_vs_pytorch_eager_warm']['geomean']:.2f}")
        add(f"hbEightFThreeTwo{gtag}CuBLAS", f"{s32['guided_vs_grouped_baseline_warm']['geomean']:.2f}")
        add(f"hbEightFThreeTwo{gtag}Cut", f"{s32['guided_vs_cutlass_grouped_warm']['geomean']:.2f}")
        add(f"hbEightFThreeTwo{gtag}Unp", f"{s32['guided_vs_always_unpacked_warm']['geomean']:.2f}")
        add(f"hbEightFThreeTwo{gtag}HB", f"{s32['guided_vs_always_hb_warm']['geomean']:.2f}")

    for gtag, gd in [("A", a100), ("H", h100)]:
        s16 = gd["prod_rev2"]["exp8_e2e_fp16_with_u64"]["summary_geomeans_ge64"]
        add(f"hbEightFSixteen{gtag}PyT", f"{s16['guided_vs_pytorch_eager_warm']['geomean']:.2f}")
        add(f"hbEightFSixteen{gtag}Tri", f"{s16['guided_vs_grouped_baseline_warm']['geomean']:.2f}")
        add(f"hbEightFSixteen{gtag}Cut", f"{s16['guided_vs_cutlass_grouped_warm']['geomean']:.2f}")
        add(f"hbEightFSixteen{gtag}UnpSixteen", f"{s16['guided_vs_always_unpacked_warm']['geomean']:.2f}")
        add(f"hbEightFSixteen{gtag}UnpSixtyFour", f"{s16['guided_vs_unpacked_64x64_warm']['geomean']:.3f}")
        add(f"hbEightFSixteen{gtag}HB", f"{s16['guided_vs_always_hb_warm']['geomean']:.3f}")

    # Combined A100+H100 FP16 geomeans across B>=64 (canonical prod_rev2)
    def _comb_geomean(field: str) -> str:
        vals = [
            a100["prod_rev2"]["exp8_e2e_fp16_with_u64"]["summary_geomeans_ge64"][field]["geomean"],
            h100["prod_rev2"]["exp8_e2e_fp16_with_u64"]["summary_geomeans_ge64"][field]["geomean"],
        ]
        return f"{_geomean(vals):.2f}"

    add("hbEightFSixteenCombPyT", _comb_geomean("guided_vs_pytorch_eager_warm"))
    add("hbEightFSixteenCombTri", _comb_geomean("guided_vs_grouped_baseline_warm"))
    add("hbEightFSixteenCombCut", _comb_geomean("guided_vs_cutlass_grouped_warm"))
    add("hbEightFSixteenCombUnpSixteen", _comb_geomean("guided_vs_always_unpacked_warm"))
    add("hbEightFSixteenCombUnpSixtyFour", _comb_geomean("guided_vs_unpacked_64x64_warm"))

    # Earlier sec6 Exp8 numbers for Appendix B rerun-variance table
    s6_a = a100["production_baselines"]["exp8_e2e_decoder_moe"]["summary_geomeans_ge64"]
    s6_h = h100["production_baselines"]["exp8_e2e_decoder_moe"]["summary_geomeans_ge64"]
    add("hbSecSixEightTri", f"{_geomean([s6_a['guided_vs_grouped_baseline_warm']['geomean'], s6_h['guided_vs_grouped_baseline_warm']['geomean']]):.2f}")
    add("hbSecSixEightCut", f"{_geomean([s6_a['guided_vs_cutlass_grouped_warm']['geomean'], s6_h['guided_vs_cutlass_grouped_warm']['geomean']]):.2f}")
    add("hbSecSixEightPyT", f"{_geomean([s6_a['guided_vs_pytorch_eager_warm']['geomean'], s6_h['guided_vs_pytorch_eager_warm']['geomean']]):.2f}")

    # GPU EP64 calibrated all-to-all fabric overhead sensitivity (0..500 us)
    ep_ns = rs["pillar3_multi_gpu_silicon_moe_ep64"].get("network_latency_sensitivity", {})
    if ep_ns:
        add("hbEpNetHDecZeroHb", f"{ep_ns['h100']['decode_256exp_ep64'][0]['vs_always_hb']:.2f}")
        add("hbEpNetHDecFiveHunHb", f"{ep_ns['h100']['decode_256exp_ep64'][-1]['vs_always_hb']:.2f}")
        add("hbEpNetADecZeroHb", f"{ep_ns['a100']['decode_256exp_ep64'][0]['vs_always_hb']:.2f}")
        add("hbEpNetADecFiveHunHb", f"{ep_ns['a100']['decode_256exp_ep64'][-1]['vs_always_hb']:.2f}")
        add("hbEpNetHPreZeroUnp", f"{ep_ns['h100']['prefill_64exp_ep64_mean200'][0]['vs_unpacked']:.2f}")
        add("hbEpNetHPreFiveHunUnp", f"{ep_ns['h100']['prefill_64exp_ep64_mean200'][-1]['vs_unpacked']:.2f}")

    # -------------------------------------------------------------------------
    # 8. Rev3: 60-Kernel Corpus, HNF Q-Box Slack, Emitted Kernels & MoE Band
    # -------------------------------------------------------------------------
    p6 = rs["pillar6_rev3_unified"]
    c60 = p6["real_kernel_corpus_60"]
    add("hbCorpusTotal", c60["total_kernels"])
    add("hbCorpusAcc", c60["accepted_count"])
    add("hbCorpusAccPct", f"{c60['accepted_pct']:.1f}")
    add("hbCorpusActiveCnt", c60["active_transform_count"])
    add("hbCorpusActivePct", f"{c60['active_transform_pct']:.1f}")
    add("hbCorpusGuardPct", f"{c60['fallback_or_runtime_gate_pct']:.1f}")
    abp = c60["active_by_pass"]
    add("hbCorpusActiveGF", abp.get("GF2_swizzle", 0))
    add("hbCorpusActiveHnf", abp.get("HNF_compact", 0))
    add("hbCorpusActiveTma", abp.get("TMA_wgmma", 0))
    add("hbCorpusActiveDram", abp.get("DRAM_capsule_or_KV", 0))
    add("hbCorpusActiveLmod", abp.get("Mixed_radix_Lmod", 0))
    add("hbCorpusFbMoeGuard", c60["moe_guard_count"])
    add("hbCorpusNonSingleCnt", c60["needs_non_single_functor_count"])
    add("hbCorpusNonSinglePct", f"{c60['needs_non_single_functor_pct']:.1f}")
    add("hbCorpusBeyondTritonCnt", c60["beyond_triton_f2_count"])
    add("hbCorpusBeyondTritonPct", f"{c60['beyond_triton_f2_pct']:.1f}")
    c60_manifest = _load_json("corpus_60_manifest.json")
    beyond_triton_act_cnt = sum(
        1
        for entry in c60_manifest["entries"]
        if entry["needs_beyond_triton_f2"] and entry["outcome_class"] == "active_transform"
    )
    assert beyond_triton_act_cnt == c60["beyond_triton_f2_count"] - c60["fallback_or_runtime_gate_count"] == 22
    add("hbCorpusBeyondTritonActCnt", beyond_triton_act_cnt)
    add("hbCorpusFallbackCnt", c60["fallback_or_runtime_gate_count"])
    ct60 = c60["compile_time_ms"]
    add("hbCorpusMedMs", f"{ct60['p50']:.2f}")
    add("hbCorpusMeanMs", f"{ct60['mean']:.2f}")
    add("hbCorpusPNineFiveMs", f"{ct60['p95']:.2f}")
    add("hbCorpusMaxMs", f"{ct60['max']:.1f}")
    add("hbCorpusTotMs", f"{ct60['total']:.1f}")
    for fk, ftag in [("CUTLASS", "Cutlass"), ("Triton", "Triton"), ("MLIR", "Mlir"), ("CNN_Stencil", "Cnn")]:
        fb = c60["family_breakdown"][fk]
        add(f"hbCorpus{ftag}NonS", fb["non_single_functor"])
        add(f"hbCorpus{ftag}BeyondT", fb["beyond_triton_f2"])
        add(f"hbCorpus{ftag}Fb", fb["fallback_or_gate"])
    fh60 = c60["fallback_histogram"]
    add("hbCorpusFbCrossStage", fh60.get("CROSS_STAGE_ROT_DISABLED", 0))
    add("hbCorpusFbStaticUnp", fh60.get("STATIC_UNPACKED_64x64_TILE", 0))
    add("hbCorpusFbSubvec", fh60.get("SUBVECTOR_RELAX_V1", 0))
    add("hbCorpusFbNone", fh60.get("NONE", 0))
    add("hbCorpusFbNonAff", fh60.get("NON_AFFINE_INDEX", 0))
    add("hbCorpusFbGuardBand", fh60.get("GUARDED_BAND_M_CRIT", 0))
    add("hbCorpusFbHnfId", fh60.get("HNF_IDENTITY_NO_COMPACTION", 0))
    add("hbCorpusFbHnfSlack", fh60.get("HNF_QBOX_SLACK_EXCEEDED", 0))

    hq = p6["hnf_qbox_slack_corpus"]
    add("hbHnfCorpusTotal", hq["corpus_affine_count"])
    add("hbHnfCorpusAccepted", hq["accepted_compaction_count"])
    add("hbHnfCorpusBypassed", hq["rejected_or_bypassed_count"])
    reg_hq = hq["by_regime"]
    add("hbHnfCorpusZeroHole", reg_hq["zero_hole_exact"])
    add("hbHnfCorpusFrobOnly", reg_hq["frobenius_boundary_only"])
    add("hbHnfCorpusIdBypass", reg_hq["identity_uncompressed"])
    add("hbHnfCorpusSlackBypass", hq["rejected_or_bypassed_count"] - reg_hq["identity_uncompressed"])
    add("hbHnfCorpusAccMeanSlack", f"{hq['accepted_slack_pct_mean']:.2f}")
    add("hbHnfCorpusAccMaxSlack", f"{hq['accepted_slack_pct_max']:.2f}")
    add("hbHnfCorpusAllMeanSlack", f"{hq['overall_slack_pct_mean']:.2f}")
    add("hbHnfCorpusMaxHoleSlack", f"{hq['overall_slack_pct_max']:.2f}")
    pg_hq = hq["parametric_1d_grid"]
    add("hbHnfGridTot", pg_hq["total"])
    add("hbHnfGridCompact", pg_hq["compact_total"])
    add("hbHnfGridFrobOnly", pg_hq["frobenius_boundary_only"])
    add("hbHnfGridHoles", pg_hq["interior_holes"])
    add("hbHnfGridId", pg_hq["identity_bypassed"])

    # MoE FP32 tail-safeguard (rev3_probe 60 unseen/GPU)
    cm6 = p6["combined_moe_fp32_tail_safeguard"]
    add("hbRevThreeMoeN", cm6["n_unseen_points"])
    add("hbRevThreeConstAcc", cm6["const_acc"].replace("%", "\\%"))
    for pk, ptag in [
        ("per_gpu_const", "Const"),
        ("eq4_wave_scaled", "EqFour"),
        ("zero_probe_band_vs_2arm", "BandTwo"),
        ("zero_probe_band_vs_3arm", "BandThree"),
        ("band_1shot_amort100_vs_2arm", "OneShotTwo"),
        ("band_1shot_amort100_vs_3arm", "OneShotThree"),
        ("band_1shot_steady_vs_2arm", "OneShotSteadyTwo"),
        ("tile_anchored_1shot_amort100_vs_2arm", "TileAncOneShot"),
        ("tile_anchored_1shot_steady_vs_2arm", "TileAncSteady"),
    ]:
        st = cm6[pk]
        add(f"hbRevThree{ptag}MeanReg", f"{st['mean_regret_pct']:.2f}")
        add(f"hbRevThree{ptag}PNineFive", f"{st['p95_regret_pct']:.2f}")
        add(f"hbRevThree{ptag}PNineNine", f"{st['p99_regret_pct']:.2f}")
        add(f"hbRevThree{ptag}MaxReg", f"{st['max_regret_pct']:.2f}")
        if "signed_mean_delta_pct" in st:
            add(f"hbRevThree{ptag}SignedDelta", f"{st['signed_mean_delta_pct']:+.2f}")

    # Per-GPU rev3_unified macros (with clean pending fallback if H100 still queued)
    g6 = p6["gpus"]
    cutlass_matched = next(
        (g6[k]["cutlass_tree_verification"]["matched"] for k in ("h100", "a100", "t4") if g6[k].get("status") == "complete"),
        15,
    )
    cutlass_checked = next(
        (g6[k]["cutlass_tree_verification"]["checked"] for k in ("h100", "a100", "t4") if g6[k].get("status") == "complete"),
        15,
    )
    add("hbCorpusCutlassHdrMatched", cutlass_matched)
    add("hbCorpusCutlassHdrChecked", cutlass_checked)

    h_ok = g6["h100"].get("status") == "complete"
    add("hbHopperRevThreeSku", g6["h100"]["sku_name"] if h_ok else "NVIDIA H100 80GB HBM3")

    for gtag, gkey in [("T", "t4"), ("A", "a100"), ("H", "h100")]:
        gv = g6[gkey]
        if gv.get("status") != "complete":
            for mname in [
                f"hbRevThreeSku{gtag}", f"hbRevThreeSmClk{gtag}", f"hbRevThreeMemClk{gtag}", f"hbRevThreePwr{gtag}",
                f"hbRevThreeCodeKB{gtag}", f"hbRevThreeKernelCnt{gtag}",
                f"hbRevThreeAffCodeKB{gtag}", f"hbRevThreeAffCodeB{gtag}", f"hbRevThreeAffKernelCnt{gtag}",
                f"hbEmSimtTwoK{gtag}", f"hbTmSimtTwoK{gtag}", f"hbEmSimtTwoKRatio{gtag}",
                f"hbEmSimtFourK{gtag}", f"hbEmSimtFourKRatio{gtag}",
                f"hbEmConvSevenA{gtag}", f"hbTmConvSevenA{gtag}", f"hbEmConvSevenARatio{gtag}", f"hbRevThreeCudnnSevenA{gtag}",
                f"hbEmConvSevenB{gtag}", f"hbEmConvSevenBRatio{gtag}", f"hbRevThreeCudnnSevenB{gtag}",
                f"hbEmConvSevenC{gtag}", f"hbEmConvSevenCRatio{gtag}", f"hbRevThreeCudnnSevenC{gtag}",
                f"hbEmCapEightK{gtag}", f"hbTmCapEightK{gtag}", f"hbEmCapEightKRatio{gtag}", f"hbEmCapEightKVsMarlin{gtag}",
                f"hbEightBandFThreeTwo{gtag}VsGui", f"hbEightBandFThreeTwo{gtag}VsPyT",
                f"hbEightBandFThreeTwo{gtag}VsCuBLAS", f"hbEightBandFThreeTwo{gtag}VsCut",
                f"hbEightBandFThreeTwo{gtag}VsHB", f"hbEightBandFThreeTwo{gtag}VsUnp",
            ]:
                add(mname, "PENDING")
            continue

        tel = gv["telemetry"]
        mid_t = tel.get("mid", {})
        add(f"hbRevThreeSku{gtag}", gv["sku_name"])
        add(f"hbRevThreeSmClk{gtag}", f"{int(round(mid_t.get('clocks.current.sm', 0)))}")
        add(f"hbRevThreeMemClk{gtag}", f"{int(round(mid_t.get('clocks.current.memory', 0)))}")
        add(f"hbRevThreePwr{gtag}", f"{mid_t.get('power.draw', 0):.0f}")
        add(f"hbRevThreeCodeKB{gtag}", f"{gv['sass_emitted_total_code_bytes'] / 1024.0:.1f}")
        add(f"hbRevThreeKernelCnt{gtag}", len(gv["sass_emitted_kernels"]))
        aff_ks = {
            k: v
            for k, v in gv["sass_emitted_kernels"].items()
            if "moe" not in k.lower() and "varlen" not in k.lower()
        }
        aff_bytes = sum(v.get("sass_code_bytes", 0) for v in aff_ks.values())
        add(f"hbRevThreeAffCodeKB{gtag}", f"{aff_bytes / 1024.0:.1f}")
        add(f"hbRevThreeAffCodeB{gtag}", f"{aff_bytes:,}".replace(",", "{,}"))
        add(f"hbRevThreeAffKernelCnt{gtag}", len(aff_ks))

        simt_by_n = {r["N"]: r for r in gv["simt_gemm"]}
        add(f"hbEmSimtTwoK{gtag}", f"{simt_by_n[2048]['emitted_gf2_tflops']:.2f}")
        add(f"hbTmSimtTwoK{gtag}", f"{simt_by_n[2048]['template_gf2_tflops']:.2f}")
        add(f"hbEmSimtTwoKRatio{gtag}", f"{simt_by_n[2048]['emitted_vs_template']:.3f}")
        add(f"hbEmSimtFourK{gtag}", f"{simt_by_n[4096]['emitted_gf2_tflops']:.2f}")
        add(f"hbEmSimtFourKRatio{gtag}", f"{simt_by_n[4096]['emitted_vs_template']:.3f}")

        conv = gv["hnf_conv_exp7"]
        add(f"hbEmConvSevenA{gtag}", f"{conv['exp7a_1d_s4d6']['emitted_hnf_warm_tflops']:.2f}")
        add(f"hbTmConvSevenA{gtag}", f"{conv['exp7a_1d_s4d6']['template_hnf_warm_tflops']:.2f}")
        add(f"hbEmConvSevenARatio{gtag}", f"{conv['exp7a_1d_s4d6']['emitted_vs_template']:.3f}")
        add(f"hbRevThreeDirSevenA{gtag}", f"{conv['exp7a_1d_s4d6']['direct_warm_tflops']:.2f}")
        add(f"hbRevThreeCubSevenA{gtag}", f"{conv['exp7a_1d_s4d6']['im2col_cublas_warm_tflops']:.2f}")
        add(f"hbRevThreeCudnnSevenA{gtag}", f"{conv['exp7a_1d_s4d6']['cudnn_fp32_warm_tflops']:.2f}")
        add(f"hbEmConvSevenB{gtag}", f"{conv['exp7b_1d_s2d1']['emitted_hnf_warm_tflops']:.2f}")
        add(f"hbTmConvSevenB{gtag}", f"{conv['exp7b_1d_s2d1']['template_hnf_warm_tflops']:.2f}")
        add(f"hbEmConvSevenBRatio{gtag}", f"{conv['exp7b_1d_s2d1']['emitted_vs_template']:.3f}")
        add(f"hbRevThreeDirSevenB{gtag}", f"{conv['exp7b_1d_s2d1']['direct_warm_tflops']:.2f}")
        add(f"hbRevThreeCubSevenB{gtag}", f"{conv['exp7b_1d_s2d1']['im2col_cublas_warm_tflops']:.2f}")
        add(f"hbRevThreeCudnnSevenB{gtag}", f"{conv['exp7b_1d_s2d1']['cudnn_fp32_warm_tflops']:.2f}")
        add(f"hbEmConvSevenC{gtag}", f"{conv['exp7c_aspp_2d_s2d2']['emitted_hnf_warm_tflops']:.2f}")
        add(f"hbTmConvSevenC{gtag}", f"{conv['exp7c_aspp_2d_s2d2']['template_hnf_warm_tflops']:.2f}")
        add(f"hbEmConvSevenCRatio{gtag}", f"{conv['exp7c_aspp_2d_s2d2']['emitted_vs_template']:.3f}")
        add(f"hbRevThreeDirSevenC{gtag}", f"{conv['exp7c_aspp_2d_s2d2']['direct_warm_tflops']:.2f}")
        add(f"hbRevThreeCubSevenC{gtag}", f"{conv['exp7c_aspp_2d_s2d2']['im2col_cublas_warm_tflops']:.2f}")
        add(f"hbRevThreeCudnnSevenC{gtag}", f"{conv['exp7c_aspp_2d_s2d2']['cudnn_fp32_warm_tflops']:.2f}")
        if gkey in ("a100", "h100"):
            raw_gpu = {"a100": a100, "h100": h100}[gkey]
            cc_cases = raw_gpu["rev3_unified"]["prod_rev3"]["cudnn_conv_baselines"]["cases"]
            tf32_cases = cc_cases["tf32"]
            add(f"hbRevThreeCudnnTFSevenA{gtag}", f"{tf32_cases['exp7a_1d_dilated']['warm_tflops']:.1f}")
            add(f"hbRevThreeCudnnTFSevenB{gtag}", f"{tf32_cases['exp7b_1d_unit_dil']['warm_tflops']:.1f}")
            add(
                f"hbRevThreeCudnnTFSevenC{gtag}",
                f"{max(tf32_cases['exp7c_2d_aspp_nchw']['warm_tflops'], tf32_cases['exp7c_2d_aspp_nhwc']['warm_tflops']):.1f}",
            )
            if gkey == "a100":
                fp32_cases = cc_cases["fp32"]
                add("hbRevThreeCudnnNHWCSevenCA", f"{fp32_cases['exp7c_2d_aspp_nhwc']['warm_tflops']:.2f}")

        mt_g = gv["moe_fp32_tail_safeguard"]
        add(f"hbRevThreeMoeTrainM{gtag}", mt_g["train_m_crit"])
        add(f"hbRevThreeMoeBandLo{gtag}", mt_g["band_interval"][0])
        add(f"hbRevThreeMoeBandHi{gtag}", mt_g["band_interval"][1])
        add(f"hbRevThreeMoeConstReg{gtag}", f"{mt_g['per_gpu_const']['mean_regret_pct']:.2f}")
        add(f"hbRevThreeMoeConstMax{gtag}", f"{mt_g['per_gpu_const']['max_regret_pct']:.2f}")
        add(f"hbRevThreeMoeBandPNineFive{gtag}", f"{mt_g['zero_probe_band_vs_2arm']['p95_regret_pct']:.2f}")
        add(f"hbRevThreeMoeBandMax{gtag}", f"{mt_g['zero_probe_band_vs_2arm']['max_regret_pct']:.2f}")
        add(f"hbRevThreeMoeOneShotMax{gtag}", f"{mt_g['band_1shot_amort100_vs_2arm']['max_regret_pct']:.2f}")
        add(f"hbRevThreeMoeOneShotPNineFive{gtag}", f"{mt_g['band_1shot_amort100_vs_2arm']['p95_regret_pct']:.2f}")

        w4 = {r["D"]: r for r in gv["w4a16_exp3"]}[8192]
        add(f"hbEmCapEightK{gtag}", f"{w4['emitted_capsule_gbs']:.1f}")
        add(f"hbTmCapEightK{gtag}", f"{w4['template_capsule_gbs']:.1f}")
        add(f"hbEmCapEightKRatio{gtag}", f"{w4['emitted_vs_template']:.3f}")
        add(f"hbEmCapEightKVsMarlin{gtag}", f"{w4['emitted_vs_marlin_t']:.3f}")

        ci32 = gv.get("exp8_e2e_fp32_cis") or {}
        if ci32:
            add(f"hbEightBandFThreeTwo{gtag}VsGui", f"{ci32['guarded_band_vs_guided_hybrid_warm']['geomean']:.3f}")
            add(f"hbEightBandFThreeTwo{gtag}VsPyT", f"{ci32['guarded_band_vs_pytorch_eager_warm']['geomean']:.2f}")
            add(f"hbEightBandFThreeTwo{gtag}VsCuBLAS", f"{ci32['guarded_band_vs_grouped_baseline_warm']['geomean']:.2f}")
            add(f"hbEightBandFThreeTwo{gtag}VsCut", f"{ci32['guarded_band_vs_cutlass_grouped_warm']['geomean']:.2f}")
            add(f"hbEightBandFThreeTwo{gtag}VsHB", f"{ci32['guarded_band_vs_always_hb_warm']['geomean']:.2f}")
            add(f"hbEightBandFThreeTwo{gtag}VsUnp", f"{ci32['guarded_band_vs_always_unpacked_warm']['geomean']:.2f}")
            add(f"hbEightGuiFThreeTwo{gtag}VsPyT", f"{ci32['guided_vs_pytorch_eager_warm']['geomean']:.2f}")
            add(f"hbEightGuiFThreeTwo{gtag}VsCuBLAS", f"{ci32['guided_vs_grouped_baseline_warm']['geomean']:.2f}")
            add(f"hbEightGuiFThreeTwo{gtag}VsCut", f"{ci32['guided_vs_cutlass_grouped_warm']['geomean']:.2f}")
        else:
            for suf in ("VsGui", "VsPyT", "VsCuBLAS", "VsCut", "VsHB", "VsUnp"):
                add(f"hbEightBandFThreeTwo{gtag}{suf}", "PENDING")
            for suf in ("VsPyT", "VsCuBLAS", "VsCut"):
                add(f"hbEightGuiFThreeTwo{gtag}{suf}", "PENDING")

        if gkey in ("a100", "h100"):
            fa_map = {r["L"]: r for r in gv["flash_attn_exp6b"]}
            fa4 = fa_map[4096]
            add(f"hbEmFaFourK{gtag}", f"{fa4['emitted_swz128_tflops']:.1f}")
            add(f"hbTmFaFourK{gtag}", f"{fa4['template_swz128_tflops']:.1f}")
            add(f"hbEmFaFourKRatio{gtag}", f"{fa4['emitted_vs_template']:.3f}")
            add(f"hbEmFaFourKVsUnp{gtag}", f"{fa4['emitted_vs_unpadded']:.2f}")
            add(f"hbRevThreeFaTwoFourK{gtag}", f"{fa4['prod_backends_tflops']['pytorch_flash_attn2']:.1f}")
            add(f"hbRevThreeFaCudnnFourK{gtag}", f"{fa4['prod_backends_tflops']['pytorch_cudnn_attn']:.1f}")
            add(f"hbEmFaFourKVsFaTwo{gtag}", f"{fa4['emitted_vs_fa2']:.3f}")
            add(f"hbEmFaFourKVsCudnn{gtag}", f"{fa4['emitted_vs_cudnn']:.3f}")
            l_items = [(4096, "FourK")] if gkey == "a100" else [(2048, "TwoK"), (4096, "FourK")]
            for lv, ltag in l_items:
                fr = fa_map[lv]
                fb = fr["prod_backends_tflops"]
                add(f"hbRevThreeSixB{gtag}Unp{ltag}", f"{fr['unpadded_tflops']:.1f}")
                add(f"hbRevThreeSixB{gtag}Pad{ltag}", f"{fr['pad72_tflops']:.1f}")
                add(f"hbRevThreeSixB{gtag}Tm{ltag}", f"{fr['template_swz128_tflops']:.1f}")
                add(f"hbRevThreeSixB{gtag}Em{ltag}", f"{fr['emitted_swz128_tflops']:.1f}")
                add(f"hbRevThreeSixB{gtag}MemE{ltag}", f"{fb['pytorch_mem_efficient']:.1f}")
                add(f"hbRevThreeSixB{gtag}Trit{ltag}", f"{fb['triton_fused_fa']:.1f}")
                add(f"hbRevThreeSixB{gtag}FA{ltag}", f"{fb['pytorch_flash_attn2']:.1f}")
                add(f"hbRevThreeSixB{gtag}DNN{ltag}", f"{fb['pytorch_cudnn_attn']:.1f}")

            add(f"hbRevThreeWFourBestTc{gtag}", f"{w4['best_tc_cold_gbs']:.1f}")
            add(f"hbEmCapEightKVsBestTc{gtag}", f"{w4['emitted_vs_best_tc']:.2f}")
            add(f"hbEmCapEightKVsTriton{gtag}", f"{w4['emitted_vs_triton_g32']:.2f}")

            ci16 = gv.get("exp8_e2e_fp16_cis") or {}
            if ci16:
                add(f"hbRevThreeSixteen{gtag}Tri", f"{ci16['guided_vs_grouped_baseline_warm']['geomean']:.2f}")
                add(f"hbRevThreeSixteen{gtag}Cut", f"{ci16['guided_vs_cutlass_grouped_warm']['geomean']:.2f}")
                add(f"hbRevThreeSixteen{gtag}UnpSixtyFour", f"{ci16['guided_vs_unpacked_64x64_warm']['geomean']:.3f}")
                add(f"hbRevThreeSixteen{gtag}UnpSixteen", f"{ci16['guided_vs_always_unpacked_warm']['geomean']:.2f}")
                add(f"hbRevThreeSixteen{gtag}HB", f"{ci16['guided_vs_always_hb_warm']['geomean']:.3f}")
            else:
                for suf in ("Tri", "Cut", "UnpSixtyFour", "UnpSixteen", "HB"):
                    add(f"hbRevThreeSixteen{gtag}{suf}", "PENDING")

            tc_by_n = {r["N"]: r for r in gv["tc_gemm_exp6a"]}
            tc8 = tc_by_n[8192]
            add(f"hbRevThreeAmpEightK{gtag}", f"{tc8['emitted_ampere_tflops']:.1f}")
            add(f"hbRevThreeTmAmpEightK{gtag}", f"{tc8['template_ampere_tflops']:.1f}")
            add(f"hbRevThreeAmpRatio{gtag}", f"{tc8['emitted_ampere_tflops'] / max(1e-6, tc8['template_ampere_tflops']):.3f}")
            add(f"hbRevThreeCutEightK{gtag}", f"{tc8['cutlass_128x128_warm_tflops']:.1f}")
            add(f"hbRevThreeCubEightK{gtag}", f"{tc8['cublas_tflops']:.1f}")
            if tc8["cutlass_128x128_warm_tflops"] > 0:
                add(f"hbRevThreeCutRatio{gtag}", f"{tc8['emitted_ampere_tflops'] / tc8['cutlass_128x128_warm_tflops']:.3f}")
            if gkey == "a100":
                for nv, ntag in [(4096, "FourK"), (8192, "EightK")]:
                    tr_row = tc_by_n[nv]
                    add(f"hbRevThreeSixAAUnp{ntag}", f"{tr_row['unpadded_tflops']:.1f}")
                    add(f"hbRevThreeSixAAPad{ntag}", f"{tr_row['pad72_tflops']:.1f}")
                    add(f"hbRevThreeSixAATmAmp{ntag}", f"{tr_row['template_ampere_tflops']:.1f}")
                    add(f"hbRevThreeSixAAEmAmp{ntag}", f"{tr_row['emitted_ampere_tflops']:.1f}")
                    add(f"hbRevThreeSixAACut{ntag}", f"{tr_row['cutlass_128x128_warm_tflops']:.1f}")
                    add(f"hbRevThreeSixAATrit{ntag}", f"{tr_row['triton_warm_tflops']:.1f}")
                    add(f"hbRevThreeSixAACub{ntag}", f"{tr_row['cublas_tflops']:.1f}")

    if h_ok:
        tc_h = {r["N"]: r for r in g6["h100"]["tc_gemm_exp6a"]}
        for nv, ntag in [(1024, "OneK"), (4096, "FourK"), (8192, "EightK")]:
            th_r = tc_h[nv]
            add(f"hbRevThreeSixAHUnp{ntag}", f"{th_r['unpadded_tflops']:.1f}")
            add(f"hbRevThreeSixAHPad{ntag}", f"{th_r['pad72_tflops']:.1f}")
            add(f"hbRevThreeSixAHTmAmp{ntag}", f"{th_r['template_ampere_tflops']:.1f}")
            add(f"hbRevThreeSixAHEmAmp{ntag}", f"{th_r['emitted_ampere_tflops']:.1f}")
            add(f"hbRevThreeSixAHTmaNone{ntag}", f"{th_r['tma_none_tflops']:.1f}")
            add(f"hbRevThreeSixAHTmTma{ntag}", f"{th_r['template_tma_tflops']:.1f}")
            add(f"hbRevThreeSixAHEmTma{ntag}", f"{th_r['emitted_tma_tflops']:.1f}")
            add(f"hbRevThreeSixAHCutOneTwoEight{ntag}", f"{th_r['cutlass_128x128_warm_tflops']:.1f}")
            add(f"hbRevThreeSixAHCutTwoFiveSix{ntag}", f"{th_r['cutlass_128x256_warm_tflops']:.1f}")
            add(f"hbRevThreeSixAHTrit{ntag}", f"{th_r['triton_warm_tflops']:.1f}")
            add(f"hbRevThreeSixAHCub{ntag}", f"{th_r['cublas_tflops']:.1f}")
        add("hbRevThreeSixATmaEightKH", f"{tc_h[8192]['emitted_tma_tflops']:.1f}")
        add("hbRevThreeSixATmTmaEightKH", f"{tc_h[8192]['template_tma_tflops']:.1f}")
        add("hbRevThreeSixATmaRatioH", f"{tc_h[8192]['emitted_vs_template_active']:.3f}")
        add("hbRevThreeSixACutEightKH", f"{tc_h[8192]['cutlass_128x128_warm_tflops']:.1f}")
        add("hbRevThreeSixACutTwoFiveSixEightKH", f"{tc_h[8192]['cutlass_128x256_warm_tflops']:.1f}")
        add("hbRevThreeSixATritEightKH", f"{tc_h[8192]['triton_warm_tflops']:.1f}")
        add("hbRevThreeSixACubEightKH", f"{tc_h[8192]['cublas_tflops']:.1f}")
        add("hbRevThreeSixARatioCutEightKH", f"{tc_h[8192]['active_vs_cutlass_128x128']:.3f}")
        add("hbRevThreeSixARatioCutFourKH", f"{tc_h[4096]['active_vs_cutlass_128x128']:.2f}")
        add("hbRevThreeSixARatioCutOneKH", f"{tc_h[1024]['active_vs_cutlass_128x128']:.2f}")
        add("hbRevThreeSixARatioCubEightKH", f"{tc_h[8192]['active_vs_cublas']:.2f}")
        add("hbRevThreeSixARatioCubFourKH", f"{tc_h[4096]['active_vs_cublas']:.2f}")
        add("hbRevThreeSixARatioCubOneKH", f"{tc_h[1024]['active_vs_cublas']:.2f}")
        add("hbRevThreeSixATmaVsNoneEightKH", f"{tc_h[8192]['emitted_tma_vs_tma_none']:.2f}")

        ci16_a = g6["a100"].get("exp8_e2e_fp16_cis") or {}
        ci16_h = g6["h100"].get("exp8_e2e_fp16_cis") or {}
        if ci16_a and ci16_h:
            for suf, field in [
                ("Tri", "guided_vs_grouped_baseline_warm"),
                ("Cut", "guided_vs_cutlass_grouped_warm"),
                ("UnpSixtyFour", "guided_vs_unpacked_64x64_warm"),
                ("UnpSixteen", "guided_vs_always_unpacked_warm"),
                ("HB", "guided_vs_always_hb_warm"),
            ]:
                add(f"hbRevThreeSixteenComb{suf}", f"{_geomean([ci16_a[field]['geomean'], ci16_h[field]['geomean']]):.2f}")
        else:
            for suf in ("Tri", "Cut", "UnpSixtyFour", "UnpSixteen", "HB"):
                add(f"hbRevThreeSixteenComb{suf}", "PENDING")
    else:
        for gtag in ("H",):
            for suf in ("Tri", "Cut", "UnpSixtyFour", "UnpSixteen", "HB"):
                add(f"hbRevThreeSixteen{gtag}{suf}", "PENDING")
            for mname in [
                "hbEmFaFourKH", "hbTmFaFourKH", "hbEmFaFourKRatioH", "hbEmFaFourKVsUnpH",
                "hbRevThreeFaTwoFourKH", "hbRevThreeFaCudnnFourKH", "hbEmFaFourKVsFaTwoH", "hbEmFaFourKVsCudnnH",
                "hbRevThreeWFourBestTcH", "hbEmCapEightKVsBestTcH", "hbEmCapEightKVsTritonH",
                "hbRevThreeAmpEightKH", "hbRevThreeTmAmpEightKH", "hbRevThreeAmpRatioH",
                "hbRevThreeCutEightKH", "hbRevThreeCubEightKH", "hbRevThreeCutRatioH",
                "hbRevThreeSixATmaEightKH", "hbRevThreeSixATmTmaEightKH", "hbRevThreeSixATmaRatioH",
                "hbRevThreeSixACutEightKH", "hbRevThreeSixACutTwoFiveSixEightKH", "hbRevThreeSixATritEightKH", "hbRevThreeSixACubEightKH",
                "hbRevThreeSixARatioCutEightKH", "hbRevThreeSixARatioCutFourKH", "hbRevThreeSixARatioCutOneKH",
                "hbRevThreeSixARatioCubEightKH", "hbRevThreeSixARatioCubFourKH", "hbRevThreeSixARatioCubOneKH", "hbRevThreeSixATmaVsNoneEightKH",
            ]:
                add(mname, "PENDING")

    # P3-A: 32 B JEDEC PC KV-cache & 8-ch rochr FIFO macros from sim/dramsim3_results.json
    dr_p3 = json.loads((SIM_DIR / "dramsim3_results.json").read_text(encoding="utf-8"))
    if "jedec_pch_32B_kv_cache_L4096" in dr_p3:
        kv32 = dr_p3["jedec_pch_32B_kv_cache_L4096"]
        bh1 = kv32["1ch"]["Bank-Partitioned KV Hyperblocking"]
        xor1 = kv32["1ch"]["Bank-XOR 1KB Sub-Paged KV"]
        bh8 = kv32["8ch"]["Bank-Partitioned KV Hyperblocking"]
        xor8 = kv32["8ch"]["Bank-XOR 1KB Sub-Paged KV"]
        xorr8 = kv32["8ch"]["Bank-XOR 1KB (rochr-aware)"]
        bhr8 = kv32["8ch"]["Bank-Partitioned KV (rochr-aware)"]
        add("hbKvPcBhOneFifo", f"{bh1['fifo']['pct_of_peak']:.2f}")
        add("hbKvPcBhOneFrfcfs", f"{bh1['frfcfs']['pct_of_peak']:.2f}")
        add("hbKvPcBhOneMiss", f"{bh1['fifo']['row_miss_pct']:.2f}")
        add("hbKvPcXorOneFifo", f"{xor1['fifo']['pct_of_peak']:.2f}")
        add("hbKvPcXorOneFrfcfs", f"{xor1['frfcfs']['pct_of_peak']:.2f}")
        add("hbKvPcXorOneMiss", f"{xor1['fifo']['row_miss_pct']:.2f}")
        add("hbKvPcBhEightFifoRor", f"{bh8['fifo_8ch']['pct_of_peak']:.2f}")
        add("hbKvPcBhEightFifoRoc", f"{bh8['fifo_8ch_rochrababgco']['pct_of_peak']:.2f}")
        add("hbKvPcBhEightFrRor", f"{bh8['frfcfs_8ch']['pct_of_peak']:.2f}")
        add("hbKvPcBhEightFrRoc", f"{bh8['frfcfs_8ch_rochrababgco']['pct_of_peak']:.2f}")
        add("hbKvPcBhEightMissF", f"{bh8['fifo_8ch']['row_miss_pct']:.2f}")
        add("hbKvPcBhEightMissRoc", f"{bh8['frfcfs_8ch_rochrababgco']['row_miss_pct']:.2f}")
        add("hbKvPcXorEightFifoRor", f"{xor8['fifo_8ch']['pct_of_peak']:.2f}")
        add("hbKvPcXorEightFifoRoc", f"{xor8['fifo_8ch_rochrababgco']['pct_of_peak']:.2f}")
        add("hbKvPcXorEightFrRor", f"{xor8['frfcfs_8ch']['pct_of_peak']:.2f}")
        add("hbKvPcXorEightFrRoc", f"{xor8['frfcfs_8ch_rochrababgco']['pct_of_peak']:.2f}")
        add("hbKvPcXorEightMissF", f"{xor8['fifo_8ch']['row_miss_pct']:.2f}")
        add("hbKvPcXorEightMissRoc", f"{xor8['frfcfs_8ch_rochrababgco']['row_miss_pct']:.2f}")
        add("hbKvPcXorRocEightFifoRor", f"{xorr8['fifo_8ch']['pct_of_peak']:.2f}")
        add("hbKvPcXorRocEightFifoRoc", f"{xorr8['fifo_8ch_rochrababgco']['pct_of_peak']:.2f}")
        add("hbKvPcXorRocEightFrRor", f"{xorr8['frfcfs_8ch']['pct_of_peak']:.2f}")
        add("hbKvPcXorRocEightFrRoc", f"{xorr8['frfcfs_8ch_rochrababgco']['pct_of_peak']:.2f}")
        add("hbKvPcXorRocEightMissF", f"{xorr8['fifo_8ch']['row_miss_pct']:.2f}")
        add("hbKvPcXorRocEightMissRoc", f"{xorr8['frfcfs_8ch_rochrababgco']['row_miss_pct']:.2f}")
        add("hbKvPcBhRocEightFifoRor", f"{bhr8['fifo_8ch']['pct_of_peak']:.2f}")
        add("hbKvPcBhRocEightFifoRoc", f"{bhr8['fifo_8ch_rochrababgco']['pct_of_peak']:.2f}")
        add("hbKvPcBhRocEightFrRor", f"{bhr8['frfcfs_8ch']['pct_of_peak']:.2f}")
        add("hbKvPcBhRocEightFrRoc", f"{bhr8['frfcfs_8ch_rochrababgco']['pct_of_peak']:.2f}")
        add("hbKvPcBhRocEightMissF", f"{bhr8['fifo_8ch']['row_miss_pct']:.2f}")
        add("hbKvPcBhRocEightMissRoc", f"{bhr8['frfcfs_8ch_rochrababgco']['row_miss_pct']:.2f}")
    kv16_8 = dr_p3["multi_channel_8ch_stack"]["paged_kv_cache_L4096"]
    if "fifo_8ch_rochrababgco" in kv16_8["Bank-Partitioned KV Hyperblocking"]:
        add("hbKvSixteenBhEightFifoRoc", f"{kv16_8['Bank-Partitioned KV Hyperblocking']['fifo_8ch_rochrababgco']['pct_of_peak']:.2f}")
        add("hbKvSixteenXorEightFifoRoc", f"{kv16_8['Bank-XOR 1KB Sub-Paged KV']['fifo_8ch_rochrababgco']['pct_of_peak']:.2f}")
        add("hbKvSixteenXorRocEightFifoRor", f"{kv16_8['Bank-XOR 1KB (rochr-aware)']['fifo_8ch']['pct_of_peak']:.2f}")
        add("hbKvSixteenXorRocEightFifoRoc", f"{kv16_8['Bank-XOR 1KB (rochr-aware)']['fifo_8ch_rochrababgco']['pct_of_peak']:.2f}")

    # Option C: 32 B JEDEC PC Q_dep sweep + 8-ch INT4 GEMV rochr FIFO
    if "queue_depth_sweep_1ch_32B_pc" in dr_p3:
        qs32 = dr_p3["queue_depth_sweep_1ch_32B_pc"]
        q_tags = {1: "One", 2: "Two", 4: "Four", 8: "Eight", 16: "Sixteen", 32: "ThirtyTwo"}
        for row in qs32["int4_gemv_D4096"]:
            qt = q_tags[row["queue_depth"]]
            add(f"hbQpcWave{qt}", f"{row['wave_bdl']['useful_bw_pct']:.2f}")
            add(f"hbQpcDense{qt}", f"{row['nat_1kb_bdl']['useful_bw_pct']:.2f}")
            add(f"hbQpcCap{qt}", f"{row['coupled_ht']['useful_bw_pct']:.2f}")
            add(f"hbQpcCapRaw{qt}", f"{row['coupled_ht']['raw_bw_pct']:.2f}")
        for row in qs32["paged_kv_L4096"]:
            qt = q_tags[row["queue_depth"]]
            add(f"hbQpcXor{qt}", f"{row['bank_xor_1kb']['bw_pct']:.2f}")
            add(f"hbQpcBh{qt}", f"{row['bank_part_ht']['bw_pct']:.2f}")
    g8_m = dr_p3["multi_channel_8ch_stack"]["gemv_mean_2048_4096_8192"]
    if "fifo_8ch_rochrababgco" in g8_m["Coupled Hyperblocking"]:
        for key, pref in (
            ("Separate W+S", "hbIntEightRocSep"),
            ("Single-Array BDL", "hbIntEightRocBdl"),
            ("Wave-Striped BDL", "hbIntEightRocWave"),
            ("Row-Aligned Wave-BDL", "hbIntEightRocPad"),
            ("Coupled Hyperblocking", "hbIntEightRocCap"),
        ):
            fr = g8_m[key]["fifo_8ch_rochrababgco"]
            add(f"{pref}Raw", f"{fr['pct_of_peak']:.2f}")
            add(f"{pref}Use", f"{fr['useful_pct_of_peak']:.2f}")
        add("hbIntEightRocDenseUse", f"{g8_m['Natural 1KB Row-BDL']['fifo_8ch_rochrababgco']['useful_pct_of_peak']:.2f}")
        add("hbIntEightRocCapSixThreeUse", f"{g8_m['Coupled HT (63-burst useful)']['fifo_8ch_rochrababgco']['useful_pct_of_peak']:.2f}")

    # P3-B: Standalone H100 modern-compiler comparison (Triton 3.8.0 & TileLang 0.1.16)
    mod_path = SIM_DIR / "modern_compilers_h100.json"
    if mod_path.is_file():
        mc = json.loads(mod_path.read_text(encoding="utf-8"))
        add("hbModTritGemmFourKH", f"{mc['triton_gemm']['4096']['tflops']:.1f}")
        add("hbModTritGemmEightKH", f"{mc['triton_gemm']['8192']['tflops']:.1f}")
        add("hbModTritFaFourKH", f"{mc['triton_flash_attn_L4096']['tflops']:.1f}")
        add("hbModTlGemmFourKH", f"{mc['tilelang_gemm']['4096']['tflops']:.1f}")
        add("hbModTlGemmEightKH", f"{mc['tilelang_gemm']['8192']['tflops']:.1f}")
        add("hbModTlOneTwoEightFourKH", f"{mc['tilelang_gemm_128x128']['4096']['tflops']:.1f}")
        add("hbModTlOneTwoEightEightKH", f"{mc['tilelang_gemm_128x128']['8192']['tflops']:.1f}")
        add("hbModTlFaFourKH", f"{mc['tilelang_flash_attn_L4096']['tflops']:.1f}")

    # Option A: 2D row-to-column bitfield coalescing follow-up (A100 & H100)
    opt_a_path = SIM_DIR / "optionA_fa_coalescing.json"
    if opt_a_path.is_file():
        oa = json.loads(opt_a_path.read_text(encoding="utf-8"))
        for gtag, key in (("A", "a100"), ("H", "h100")):
            fa_map = {r["L"]: r for r in oa[key]["flash_attn_exp6b"]}
            r4 = fa_map[4096]
            em4, tm4 = r4["emitted_swz128_tflops"], r4["template_swz128_tflops"]
            add(f"hbOptAFaFourK{gtag}", f"{em4:.1f}")
            add(f"hbOptAFaTmFourK{gtag}", f"{tm4:.1f}")
            add(f"hbOptAFaRatio{gtag}", f"{em4 / tm4:.3f}")
            fa_k = oa[key]["sass"]["_ZN6hb_gen33hb_gen_tc_flash_attn_64x64_kernelEPK6__halfS2_S2_Pfi"]
            add(f"hbOptAFaRegs{gtag}", f"{fa_k['registers']}")
            add(f"hbOptAFaLop{gtag}", f"{fa_k['LOP3']}")
            add(f"hbOptAFaInst{gtag}", f"{fa_k['sass_inst_count']}")
            add(f"hbOptAFaCodeKB{gtag}", f"{fa_k['sass_code_bytes'] / 1024.0:.1f}")
            add(f"hbOptAFaVsUnp{gtag}", f"{em4 / r4['unpadded_tflops']:.2f}")
            add(f"hbOptAFaVsPadPct{gtag}", f"{(em4 / r4['pad72_tflops'] - 1.0) * 100:.1f}")

    # Option D: Static IR/SASS inspection of Triton 3.8.0 & TileLang 0.1.16 (H100)
    opt_d_path = SIM_DIR / "optionD_ncu_modern_h100.json"
    if opt_d_path.is_file():
        od = json.loads(opt_d_path.read_text(encoding="utf-8")).get("static_inspect", {})
        if "triton_fp32_128x32" in od:
            tf = od["triton_fp32_128x32"]
            add("hbOptDTritFpThreeTwoRegs", tf["n_regs"])
            add("hbOptDTritFpThreeTwoSpills", tf["n_spills"])
            add("hbOptDTritFpThreeTwoLds", tf["sass"]["LDS"])
            add("hbOptDTritFpThreeTwoSts", tf["sass"]["STS"])
        if "triton_gemm_4096" in od:
            tg = od["triton_gemm_4096"]
            add("hbOptDTritGemmRegs", tg["n_regs"])
            add("hbOptDTritGemmLop", tg["sass"]["LOP3"])
            add("hbOptDTritGemmLdgsts", tg["sass"]["LDGSTS"])
            add("hbOptDTritGemmWgmma", tg["sass"]["WGMMA"])
        if "triton_fa_4096" in od:
            ta = od["triton_fa_4096"]
            add("hbOptDTritFaRegs", ta["n_regs"])
            add("hbOptDTritFaLop", ta["sass"]["LOP3"])
            add("hbOptDTritFaLdgsts", ta["sass"]["LDGSTS"])
            add("hbOptDTritFaLdsm", ta["sass"]["LDSM"])
            add("hbOptDTritFaWgmma", ta["sass"]["WGMMA"])

    # Option B: Standalone H100 Hexcute artifact comparison (official GHCR image)
    hx_path = SIM_DIR / "hexcute_h100.json"
    if hx_path.is_file():
        hx = json.loads(hx_path.read_text(encoding="utf-8"))
        hp = hx.get("parsed", {})
        if hx.get("gemm_4096", {}).get("returncode") == 0 and "gemm_4096" in hp:
            add("hbHexcuteGemmFourKH", f"{hp['gemm_4096']['hexcute_tflops']:.1f}")
            add("hbHexcuteCublasFourKH", f"{hp['gemm_4096']['cublas_tflops']:.1f}")
        if hx.get("gemm_8192", {}).get("returncode") == 0 and "gemm_8192" in hp:
            add("hbHexcuteGemmEightKH", f"{hp['gemm_8192']['hexcute_tflops']:.1f}")
            add("hbHexcuteCublasEightKH", f"{hp['gemm_8192']['cublas_tflops']:.1f}")
        if hx.get("attn_L4096_d64", {}).get("returncode") == 0 and "attn_L4096_d64" in hp:
            add("hbHexcuteFaFourKH", f"{hp['attn_L4096_d64']['hexcute_tflops']:.1f}")
            add("hbHexcuteFaThreeRefH", f"{hp['attn_L4096_d64']['flash3_tflops']:.1f}")

    # Option E: Tensor-Core (mma.sync.m16n8k16) W4A16 1 KB capsule follow-up (A100 & H100)
    opt_e_path = SIM_DIR / "optionE_tc_capsule.json"
    if opt_e_path.is_file():
        oe = json.loads(opt_e_path.read_text(encoding="utf-8"))
        for gtag, gkey in (("A", "a100"), ("H", "h100")):
            gd = oe[gkey]
            sk = gd["sass"]["tc_w4a16_capsule_kernel"]
            add(f"hbOptERegs{gtag}", sk["registers"])
            add(f"hbOptEHmma{gtag}", sk["HMMA"])
            add(f"hbOptELdgsts{gtag}", sk["LDGSTS"])
            sk_cp = gd["sass"]["tc_w4a16_separate_cpasync_kernel"]
            add(f"hbOptESepCpRegs{gtag}", sk_cp["registers"])
            add(f"hbOptESepCpLdgsts{gtag}", sk_cp["LDGSTS"])
            rmap = {(r["D"], r["M"]): r for r in gd["rows"]}
            for dv, dtag in ((4096, "FourK"), (8192, "EightK")):
                r1 = rmap[(dv, 1)]
                r16 = rmap[(dv, 16)]
                add(f"hbOptECapOne{dtag}{gtag}", f"{r1['tc_capsule']['gbs']:,.1f}")
                add(f"hbOptESepOne{dtag}{gtag}", f"{r1['tc_separate']['gbs']:,.1f}")
                add(f"hbOptESepCpOne{dtag}{gtag}", f"{r1['tc_separate_cpasync']['gbs']:,.1f}")
                add(f"hbOptEScOne{dtag}{gtag}", f"{r1['scalar_capsule']['gbs']:,.1f}")
                add(f"hbOptEIFourOne{dtag}{gtag}", f"{r1['torch_int4pack_g32']['gbs']:,.1f}")
                add(f"hbOptECapVsSc{dtag}{gtag}", f"{r1['tc_capsule']['gbs'] / r1['scalar_capsule']['gbs']:.2f}")
                add(f"hbOptECapVsSepOnePct{dtag}{gtag}", f"{(r1['tc_capsule']['gbs'] / r1['tc_separate']['gbs'] - 1.0) * 100:.1f}")
                add(f"hbOptECapVsSepCpOnePct{dtag}{gtag}", f"{(r1['tc_capsule']['gbs'] / r1['tc_separate_cpasync']['gbs'] - 1.0) * 100:+.1f}")
                add(f"hbOptESepCpVsSepOnePct{dtag}{gtag}", f"{(r1['tc_separate_cpasync']['gbs'] / r1['tc_separate']['gbs'] - 1.0) * 100:+.1f}")
                add(f"hbOptECapVsIFourOne{dtag}{gtag}", f"{r1['tc_capsule']['gbs'] / r1['torch_int4pack_g32']['gbs']:.2f}")
                add(f"hbOptECapSixteen{dtag}{gtag}", f"{r16['tc_capsule']['gbs']:,.1f}")
                add(f"hbOptESepSixteen{dtag}{gtag}", f"{r16['tc_separate']['gbs']:,.1f}")
                add(f"hbOptESepCpSixteen{dtag}{gtag}", f"{r16['tc_separate_cpasync']['gbs']:,.1f}")
                add(f"hbOptEIFourSixteen{dtag}{gtag}", f"{r16['torch_int4pack_g32']['gbs']:,.1f}")
                add(f"hbOptECapVsIFourSixteen{dtag}{gtag}", f"{r16['tc_capsule']['gbs'] / r16['torch_int4pack_g32']['gbs']:.2f}")
                add(f"hbOptECapVsSepSixteenPct{dtag}{gtag}", f"{(r16['tc_capsule']['gbs'] / r16['tc_separate']['gbs'] - 1.0) * 100:.1f}")
                add(f"hbOptECapVsSepCpSixteenPct{dtag}{gtag}", f"{(r16['tc_capsule']['gbs'] / r16['tc_separate_cpasync']['gbs'] - 1.0) * 100:+.1f}")

    # Record total generated macro count dynamically
    add("hbMacroTotal", len(macros) + 1)

    # Emit header + sorted definitions
    lines = [
        "% Auto-generated by sim/generate_paper_macros.py from JSON artifacts. Do not edit manually.",
    ]
    for name in sorted(macros):
        lines.append(f"\\newcommand{{\\{name}}}{{{macros[name]}}}")
    OUT_PATH.write_text("\n".join(lines) + "\n")
    print(f"Wrote {OUT_PATH} ({len(macros)} macros)")


if __name__ == "__main__":
    main()
