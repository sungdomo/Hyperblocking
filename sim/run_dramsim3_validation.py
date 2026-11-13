#!/usr/bin/env python3
"""
Cycle-Accurate JEDEC HBM2/HBM-PIM Validation Driver via UMD DRAMSim3.

Builds an out-of-tree DRAMSim3 shared library (if not already present) and the
cycle-exact C++17 `dramsim3_runner`, generates equal-payload, zero-duplicate-address
16 B burst traces for Pillar 2 (INT4 GEMV for D in {2048, 4096, 8192} and Paged
KV-Cache decode at L=4096), replays all traces under both strict per-bank FIFO and
32-entry out-of-order FR-FCFS HBM controllers, and saves results to
`sim/dramsim3_results.json`.
"""

from __future__ import annotations

import json
import os
import shutil
import struct
import subprocess
import tempfile
from pathlib import Path
from typing import Dict, List

from hyperblocking_sim import build_kv_cache_traces

SIM_DIR = Path(__file__).resolve().parent
OUT_JSON = SIM_DIR / "dramsim3_results.json"
INI_FIFO = SIM_DIR / "hbm2_pim_1ch_fifo.ini"
INI_FRFCFS = SIM_DIR / "hbm2_pim_1ch_frfcfs.ini"
RUNNER_SRC = SIM_DIR / "dramsim3_runner.cc"
DRAMSIM3_DIR = Path(os.environ.get("DRAMSIM3_DIR", "/tmp/DRAMSim3"))


def ensure_dramsim3_runner() -> Path:
    """Ensure DRAMSim3 is built out-of-tree and compile sim/dramsim3_runner.cc."""
    lib_path = DRAMSIM3_DIR / "libdramsim3.so"
    if not lib_path.is_file():
        if not (DRAMSIM3_DIR / "CMakeLists.txt").is_file():
            subprocess.run(
                ["git", "clone", "--depth", "1", "https://github.com/umd-memsys/DRAMSim3.git", str(DRAMSIM3_DIR)],
                check=True,
            )
        build_dir = DRAMSIM3_DIR / "build"
        subprocess.run(
            [
                "cmake",
                "-S", str(DRAMSIM3_DIR),
                "-B", str(build_dir),
                "-DCMAKE_POLICY_VERSION_MINIMUM=3.5",
                "-DCMAKE_BUILD_TYPE=Release",
                "-DCMAKE_CXX_FLAGS=-O3 -include cstdint",
            ],
            check=True,
        )
        subprocess.run(["cmake", "--build", str(build_dir), "-j", str(os.cpu_count() or 8)], check=True)

    runner_bin = DRAMSIM3_DIR / "build" / "dramsim3_runner"
    if (
        not runner_bin.is_file()
        or runner_bin.stat().st_mtime < RUNNER_SRC.stat().st_mtime
    ):
        subprocess.run(
            [
                "g++",
                "-std=c++17",
                "-O3",
                "-include",
                "cstdint",
                "-Wall",
                "-Wextra",
                str(RUNNER_SRC),
                f"-I{DRAMSIM3_DIR / 'src'}",
                f"-L{DRAMSIM3_DIR}",
                "-ldramsim3",
                f"-Wl,-rpath,{DRAMSIM3_DIR}",
                "-o",
                str(runner_bin),
            ],
            check=True,
        )
    return runner_bin


def assert_unique_bursts(addrs: List[int], expected_count: int, label: str) -> None:
    """Guarantee zero duplicate 16 B burst addresses (prevents silent controller coalescing)."""
    assert len(addrs) == expected_count, f"{label}: expected {expected_count} bursts, got {len(addrs)}"
    unique_cnt = len({a >> 4 for a in addrs})
    assert unique_cnt == expected_count, (
        f"{label}: duplicate 16 B burst detected ({unique_cnt} unique vs {expected_count} total)"
    )


def build_gemv_traces(d_dim: int) -> Dict[str, List[int]]:
    """
    Build equal-payload (262,144 unique 16 B bursts = 4.0 MiB, 4,096 x 1 KB capsules)
    INT4 GEMV traces across Separate W+S, Tiled Unpacked, Single-Array BDL, and
    Coupled Hyperblocking for hidden dimension D in {2048, 4096, 8192}.

    Every tile (rg, k_blk) accesses:
      - 7 rows x 128 B = 896 B (56 bursts) of INT4 weights W[M_rows, D//2]
      - 128 B (8 bursts) of paired scale/zero-point metadata S[R_groups, D//2]
    Yielding identical 229,376 W-bursts + 32,768 S-bursts = 262,144 unique bursts
    under all four memory layouts.
    """
    assert d_dim in (2048, 4096, 8192)
    row_bytes = 1024
    burst_bytes = 16
    w_row_bytes = d_dim // 2          # 1024 B, 2048 B, 4096 B
    num_k_blks = w_row_bytes // 128   # 8, 16, 32
    r_groups = 4096 // num_k_blks     # 512, 256, 128 (so R_groups * num_k_blks == 4096 tiles)
    m_rows = 7 * r_groups             # 3584, 1792, 896 rows of W

    w_base = 0
    s_base = ((m_rows * w_row_bytes + 4095) // 4096) * 4096  # page-aligned separate allocation

    # Separate BDL bases (packed into contiguous 1 KB row blocks per array, 8 MiB apart -> bank-aligned)
    bdl_w_base = 0
    bdl_s_base = 8 * 1024 * 1024

    trace_sep: List[int] = []
    trace_tiled: List[int] = []
    trace_bdl: List[int] = []
    trace_hyper: List[int] = []

    # Tile order for Separate / Tiled / BDL
    for rg in range(r_groups):
        for k_blk in range(num_k_blks):
            tile_id = rg * num_k_blks + k_blk
            k_byte = k_blk * 128
            # 1. Separate W+S: interleaves row-major W slices across 7 rows with S reads
            for sub in range(8):
                for r_sub in range(7):
                    r = rg * 7 + r_sub
                    trace_sep.append(w_base + r * w_row_bytes + k_byte + sub * burst_bytes)
                trace_sep.append(s_base + rg * w_row_bytes + k_byte + sub * burst_bytes)

            # 2. Tiled Unpacked: reads the tile's 8 contiguous S bursts, then all 7x8 W bursts
            for sub in range(8):
                trace_tiled.append(s_base + rg * w_row_bytes + k_byte + sub * burst_bytes)
            for r_sub in range(7):
                r = rg * 7 + r_sub
                for sub in range(8):
                    trace_tiled.append(w_base + r * w_row_bytes + k_byte + sub * burst_bytes)

            # 3. Single-Array BDL: W and S independently packed into separate contiguous allocations
            w_tile_byte = tile_id * 896
            s_tile_byte = bdl_s_base + tile_id * 128
            for sub in range(8):
                trace_bdl.append(s_tile_byte + sub * burst_bytes)
            for b in range(56):
                trace_bdl.append(w_tile_byte + b * burst_bytes)

    # 4. Coupled Row-Aligned Hyperblocking: 16 capsules/wave distributed across banks 0..15,
    #    pipelining bank activations while servicing all 64 bursts inside each 1 KB row buffer
    num_tiles = r_groups * num_k_blks
    assert num_tiles % 16 == 0
    for wave in range(0, num_tiles, 16):
        for b in range(64):
            for bank in range(16):
                capsule_id = wave + bank
                trace_hyper.append(capsule_id * row_bytes + b * burst_bytes)

    traces = {
        "Separate W+S": trace_sep,
        "Tiled Unpacked": trace_tiled,
        "Single-Array BDL": trace_bdl,
        "Coupled Hyperblocking": trace_hyper,
    }
    for name, tr in traces.items():
        assert_unique_bursts(tr, 262144, f"INT4_GEMV_D{d_dim}/{name}")
    return traces


def run_single_trace(
    runner_bin: Path, ini_path: Path, trace: List[int], scratch_dir: Path
) -> Dict[str, float]:
    """Run one trace through DRAMSim3 to exact completion and parse dramsim3.json."""
    run_dir = scratch_dir / "out"
    if run_dir.exists():
        shutil.rmtree(run_dir)
    run_dir.mkdir(parents=True)

    trace_bin = scratch_dir / "trace.bin"
    with open(trace_bin, "wb") as f:
        f.write(struct.pack(f"<{len(trace)}Q", *trace))

    proc = subprocess.run(
        [str(runner_bin), str(ini_path), str(run_dir), str(trace_bin)],
        capture_output=True,
        text=True,
        check=True,
    )
    meta = json.loads(proc.stdout.strip().splitlines()[-1])

    stats_raw = json.loads((run_dir / "dramsim3.json").read_text(encoding="utf-8"))
    ch0 = stats_raw["0"]

    exact_cycles = int(meta["exact_cycles"])
    completed = int(meta["completed_reads"])
    assert completed == len(trace), f"Completed {completed} != trace {len(trace)}"
    assert int(ch0["num_reads_done"]) == completed
    assert int(ch0["num_read_cmds"]) == completed, (
        f"Expected no coalescing: num_read_cmds={ch0['num_read_cmds']} vs {completed}"
    )

    num_read_cmds = int(ch0["num_read_cmds"])
    num_row_hits = int(ch0["num_read_row_hits"])
    row_miss_pct = 100.0 * (num_read_cmds - num_row_hits) / num_read_cmds

    total_bytes = num_read_cmds * int(meta["burst_bytes"])
    tck_ns = float(meta["tCK_ns"])
    # Peak raw 1-channel HBM bandwidth = burst_bytes / tCK_ns = 16 B / 1 ns = 16.0 GB/s
    peak_gbps = float(meta["burst_bytes"]) / tck_ns
    achieved_gbps = total_bytes / (exact_cycles * tck_ns)
    pct_peak = 100.0 * achieved_gbps / peak_gbps
    total_energy_pj = float(ch0["total_energy"])
    energy_pj_per_byte = total_energy_pj / total_bytes

    return {
        "exact_cycles": exact_cycles,
        "num_read_cmds": num_read_cmds,
        "num_read_row_hits": num_row_hits,
        "row_miss_pct": round(row_miss_pct, 2),
        "num_act_cmds": int(ch0["num_act_cmds"]),
        "num_pre_cmds": int(ch0["num_pre_cmds"]),
        "num_ref_cmds": int(ch0["num_ref_cmds"]),
        "num_refb_cmds": int(ch0["num_refb_cmds"]),
        "achieved_bw_gbps": round(achieved_gbps, 3),
        "pct_of_16gbps_peak": round(pct_peak, 2),
        "avg_read_latency_cycles": round(float(ch0["average_read_latency"]), 2),
        "energy_pj_per_byte": round(energy_pj_per_byte, 2),
    }


def main() -> None:
    runner_bin = ensure_dramsim3_runner()
    policies = [("fifo", INI_FIFO), ("frfcfs", INI_FRFCFS)]

    with tempfile.TemporaryDirectory(prefix="dramsim3_val_") as tmp:
        scratch = Path(tmp)

        gemv_results: Dict[str, Dict] = {}
        for d_dim in (2048, 4096, 8192):
            traces = build_gemv_traces(d_dim)
            d_key = f"D={d_dim}"
            gemv_results[d_key] = {}
            for scheme, tr in traces.items():
                gemv_results[d_key][scheme] = {}
                for pol_name, ini in policies:
                    gemv_results[d_key][scheme][pol_name] = run_single_trace(
                        runner_bin, ini, tr, scratch
                    )

            for pol_name, _ in policies:
                base_cyc = gemv_results[d_key]["Separate W+S"][pol_name]["exact_cycles"]
                for scheme in traces:
                    cyc = gemv_results[d_key][scheme][pol_name]["exact_cycles"]
                    gemv_results[d_key][scheme][pol_name]["speedup_vs_baseline"] = round(
                        base_cyc / cyc, 2
                    )

        kv_traces = build_kv_cache_traces(42)
        for name, tr in kv_traces.items():
            assert_unique_bursts(tr, 524288, f"PagedKV/{name}")

        kv_results: Dict[str, Dict] = {}
        for scheme, tr in kv_traces.items():
            kv_results[scheme] = {}
            for pol_name, ini in policies:
                kv_results[scheme][pol_name] = run_single_trace(
                    runner_bin, ini, tr, scratch
                )
        for pol_name, _ in policies:
            base_cyc = kv_results["Contiguous Strided KV"][pol_name]["exact_cycles"]
            for scheme in kv_traces:
                cyc = kv_results[scheme][pol_name]["exact_cycles"]
                kv_results[scheme][pol_name]["speedup_vs_baseline"] = round(
                    base_cyc / cyc, 2
                )

        # Compute aggregate mean across D in {2048, 4096, 8192} for concise reporting
        gemv_mean: Dict[str, Dict] = {}
        for scheme in ("Separate W+S", "Tiled Unpacked", "Single-Array BDL", "Coupled Hyperblocking"):
            gemv_mean[scheme] = {}
            for pol_name, _ in policies:
                rows = [gemv_results[f"D={d}"][scheme][pol_name] for d in (2048, 4096, 8192)]
                gemv_mean[scheme][pol_name] = {
                    "row_miss_pct": round(sum(r["row_miss_pct"] for r in rows) / 3.0, 2),
                    "achieved_bw_gbps": round(sum(r["achieved_bw_gbps"] for r in rows) / 3.0, 3),
                    "pct_of_16gbps_peak": round(sum(r["pct_of_16gbps_peak"] for r in rows) / 3.0, 2),
                    "avg_read_latency_cycles": round(sum(r["avg_read_latency_cycles"] for r in rows) / 3.0, 2),
                    "energy_pj_per_byte": round(sum(r["energy_pj_per_byte"] for r in rows) / 3.0, 2),
                    "speedup_vs_baseline": round(
                        sum(gemv_results[f"D={d}"]["Separate W+S"][pol_name]["exact_cycles"] for d in (2048, 4096, 8192))
                        / sum(r["exact_cycles"] for r in rows),
                        2,
                    ),
                }

    payload = {
        "config": {
            "simulator": "umd-memsys/DRAMSim3",
            "protocol": "HBM",
            "channels": 1,
            "banks": 16,
            "bankgroups": 4,
            "banks_per_group": 4,
            "row_buffer_bytes": 1024,
            "burst_bytes": 16,
            "tCK_ns": 1.0,
            "raw_channel_peak_gbps": 16.0,
            "timings_cycles": {"tRP": 14, "tRCDRD": 14, "CL": 14, "tRAS": 34, "tRRD_S": 4, "tRRD_L": 6, "tCCD_S": 1, "tCCD_L": 2, "tFAW": 30, "tREFI": 3900, "tRFC": 260},
            "address_mapping": "rorababgchco",
            "policies": {
                "fifo": {"queue_structure": "PER_BANK", "cmd_queue_size": 1, "trans_queue_size": 1},
                "frfcfs": {"queue_structure": "PER_BANK", "cmd_queue_size": 8, "trans_queue_size": 32},
            },
        },
        "gemv_mean_2048_4096_8192": gemv_mean,
        "gemv_by_dimension": gemv_results,
        "paged_kv_cache_L4096": kv_results,
    }
    OUT_JSON.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {OUT_JSON}")
    print("GEMV mean (D=2048,4096,8192):", json.dumps(gemv_mean, indent=2))
    print("Paged KV (L=4096):", json.dumps(kv_results, indent=2))


if __name__ == "__main__":
    main()
