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
INI_8CH_FIFO = SIM_DIR / "hbm2_pim_8ch_fifo.ini"
INI_8CH_FRFCFS = SIM_DIR / "hbm2_pim_8ch_frfcfs.ini"
INI_8CH_ROCH_FIFO = SIM_DIR / "hbm2_pim_8ch_rochrababgco_fifo.ini"
INI_8CH_ROCH_FRFCFS = SIM_DIR / "hbm2_pim_8ch_rochrababgco_frfcfs.ini"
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
        subprocess.run(["cmake", "--build", str(build_dir), "-j", str(min(4, os.cpu_count() or 4))], check=True)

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

    # 4. Practitioner Wave-Striped BDL: 16-tile wave interleaving over separate 896 B W and 128 B S allocations
    num_tiles = r_groups * num_k_blks
    assert num_tiles % 16 == 0
    trace_wave_bdl: List[int] = []
    for wave in range(0, num_tiles, 16):
        for sub in range(8):
            for t in range(16):
                trace_wave_bdl.append(bdl_s_base + (wave + t) * 128 + sub * burst_bytes)
        for b in range(56):
            for t in range(16):
                trace_wave_bdl.append(bdl_w_base + (wave + t) * 896 + b * burst_bytes)

    # 5. Row-Aligned Wave-BDL: pads each separate 896 B W block to a 1 KB row boundary
    #    (zero row straddling; 87.5% W-row density) and stripes 8 wave-tiles of S per 1 KB S row
    #    across all 16 banks before reading W (still requires S+W = 2 separate row activations/tile)
    assert (num_tiles // 16) % 8 == 0
    trace_row_wave_bdl: List[int] = []
    for wave_idx, wave in enumerate(range(0, num_tiles, 16)):
        oct_id = wave_idx // 8
        sub_s = wave_idx % 8
        for sub in range(8):
            for t in range(16):
                trace_row_wave_bdl.append(
                    bdl_s_base + (oct_id * 16 + t) * row_bytes + sub_s * 128 + sub * burst_bytes
                )
        for b in range(56):
            for t in range(16):
                trace_row_wave_bdl.append((wave + t) * row_bytes + b * burst_bytes)

    # 6. Natural 64-group 1 KB Row-BDL (100.0% storage density: 1024 B W row + 128 B S striped 8/row):
    #    3,584 tiles x 64 groups = exact same 229,376 groups (M*D) as 4,096 x 56-group tiles,
    #    emitting 3,584 x (64 W + 8 S) = 258,048 unique 16 B bursts (matches 63-burst capsule work).
    num_nat_tiles = 3584
    assert num_nat_tiles % 16 == 0 and (num_nat_tiles // 16) % 8 == 0
    trace_nat_1kb_bdl: List[int] = []
    for wave_idx, wave in enumerate(range(0, num_nat_tiles, 16)):
        oct_id = wave_idx // 8
        sub_s = wave_idx % 8
        for sub in range(8):
            for t in range(16):
                trace_nat_1kb_bdl.append(
                    bdl_s_base + (oct_id * 16 + t) * row_bytes + sub_s * 128 + sub * burst_bytes
                )
        for b in range(64):
            for t in range(16):
                trace_nat_1kb_bdl.append((wave + t) * row_bytes + b * burst_bytes)
    assert_unique_bursts(trace_nat_1kb_bdl, 258048, f"INT4_GEMV_D{d_dim}/Natural 1KB Row-BDL")

    # 7. Coupled Row-Aligned Hyperblocking (64 bursts = 1024 B/capsule, 98.44% density)
    #    16 capsules/wave distributed across banks 0..15.
    trace_hyper: List[int] = []
    for wave in range(0, num_tiles, 16):
        for b in range(64):
            for bank in range(16):
                capsule_id = wave + bank
                trace_hyper.append(capsule_id * row_bytes + b * burst_bytes)

    # 8. Coupled Hyperblocking fetching only the 63 useful bursts (1,008 B useful; 1024 B row stride)
    trace_hyper_63: List[int] = []
    for wave in range(0, num_tiles, 16):
        for b in range(63):
            for bank in range(16):
                capsule_id = wave + bank
                trace_hyper_63.append(capsule_id * row_bytes + b * burst_bytes)
    assert_unique_bursts(trace_hyper_63, 4096 * 63, f"INT4_GEMV_D{d_dim}/Coupled HT (63-burst useful)")

    traces = {
        "Separate W+S": trace_sep,
        "Tiled Unpacked": trace_tiled,
        "Single-Array BDL": trace_bdl,
        "Wave-Striped BDL": trace_wave_bdl,
        "Row-Aligned Wave-BDL": trace_row_wave_bdl,
        "Natural 1KB Row-BDL": trace_nat_1kb_bdl,
        "Coupled Hyperblocking": trace_hyper,
        "Coupled HT (63-burst useful)": trace_hyper_63,
    }
    for name, tr in traces.items():
        if name not in ("Natural 1KB Row-BDL", "Coupled HT (63-burst useful)"):
            assert_unique_bursts(tr, 262144, f"INT4_GEMV_D{d_dim}/{name}")
    return traces


def run_single_trace(
    runner_bin: Path, ini_path: Path, trace: List[int], scratch_dir: Path
) -> Dict[str, float]:
    """Run one trace through DRAMSim3 to exact completion and parse dramsim3.json (1 or more channels)."""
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
    ch_keys = sorted((k for k in stats_raw.keys() if k.isdigit()), key=int)
    num_channels = len(ch_keys)
    assert num_channels >= 1, f"No channel statistics found in {stats_raw.keys()}"

    exact_cycles = int(meta["exact_cycles"])
    completed = int(meta["completed_reads"])
    assert completed == len(trace), f"Completed {completed} != trace {len(trace)}"

    ch_reads = [int(stats_raw[k]["num_reads_done"]) for k in ch_keys]
    num_read_cmds = sum(int(stats_raw[k]["num_read_cmds"]) for k in ch_keys)
    num_row_hits = sum(int(stats_raw[k]["num_read_row_hits"]) for k in ch_keys)
    assert sum(ch_reads) == completed
    assert num_read_cmds == completed, (
        f"Expected no coalescing: num_read_cmds={num_read_cmds} vs {completed}"
    )

    row_miss_pct = 100.0 * (num_read_cmds - num_row_hits) / num_read_cmds
    total_bytes = num_read_cmds * int(meta["burst_bytes"])
    tck_ns = float(meta["tCK_ns"])
    # Peak raw HBM stack bandwidth = channels * burst_bytes / tCK_ns (16 GB/s for 1ch, 128 GB/s for 8ch)
    peak_gbps = num_channels * float(meta["burst_bytes"]) / tck_ns
    achieved_gbps = total_bytes / (exact_cycles * tck_ns)
    pct_peak = 100.0 * achieved_gbps / peak_gbps
    total_energy_pj = sum(float(stats_raw[k]["total_energy"]) for k in ch_keys)
    energy_pj_per_byte = total_energy_pj / total_bytes
    weighted_lat = sum(
        float(stats_raw[k]["average_read_latency"]) * int(stats_raw[k]["num_reads_done"])
        for k in ch_keys
    ) / max(1, completed)
    mean_ch_reads = completed / num_channels
    channel_imbalance = max(ch_reads) / max(1.0, mean_ch_reads)

    out = {
        "channels": num_channels,
        "stack_peak_gbps": round(peak_gbps, 1),
        "exact_cycles": exact_cycles,
        "num_read_cmds": num_read_cmds,
        "num_read_row_hits": num_row_hits,
        "row_miss_pct": round(row_miss_pct, 2),
        "num_act_cmds": sum(int(stats_raw[k]["num_act_cmds"]) for k in ch_keys),
        "num_pre_cmds": sum(int(stats_raw[k]["num_pre_cmds"]) for k in ch_keys),
        "num_ref_cmds": sum(int(stats_raw[k]["num_ref_cmds"]) for k in ch_keys),
        "num_refb_cmds": sum(int(stats_raw[k]["num_refb_cmds"]) for k in ch_keys),
        "achieved_bw_gbps": round(achieved_gbps, 3),
        "pct_of_peak": round(pct_peak, 2),
        "avg_read_latency_cycles": round(weighted_lat, 2),
        "energy_pj_per_byte": round(energy_pj_per_byte, 2),
        "channel_imbalance_ratio": round(channel_imbalance, 3),
    }
    if num_channels == 1:
        out["pct_of_16gbps_peak"] = out["pct_of_peak"]
    return out


def build_gemv_traces_8ch(d_dim: int) -> Dict[str, List[int]]:
    """
    8-channel (128 bank) version of INT4 GEMV traces (262,144 unique 16 B bursts = 4.0 MiB):
    Coupled Hyperblocking stripes waves of 128 capsules across all 8 channels x 16 banks
    so every channel and bank pipelines row activations while serving all 64 intra-row bursts.
    Wave-Striped BDL stripes 128-tile waves across the separate W (896 B) and S (128 B) arrays.
    """
    traces = build_gemv_traces(d_dim)
    num_tiles = 4096
    row_bytes = 1024
    burst_bytes = 16
    assert num_tiles % 128 == 0

    bdl_s_base = 8 * 1024 * 1024
    trace_wave_bdl_8ch: List[int] = []
    for wave in range(0, num_tiles, 128):
        for sub in range(8):
            for c in range(128):
                trace_wave_bdl_8ch.append(bdl_s_base + (wave + c) * 128 + sub * burst_bytes)
        for b in range(56):
            for c in range(128):
                trace_wave_bdl_8ch.append((wave + c) * 896 + b * burst_bytes)
    assert_unique_bursts(trace_wave_bdl_8ch, 262144, f"INT4_GEMV_8CH_D{d_dim}/Wave-Striped BDL")
    traces["Wave-Striped BDL"] = trace_wave_bdl_8ch

    assert (num_tiles // 128) % 8 == 0
    trace_row_wave_bdl_8ch: List[int] = []
    for wave_idx, wave in enumerate(range(0, num_tiles, 128)):
        oct_id = wave_idx // 8
        sub_s = wave_idx % 8
        for sub in range(8):
            for c in range(128):
                trace_row_wave_bdl_8ch.append(
                    bdl_s_base + (oct_id * 128 + c) * row_bytes + sub_s * 128 + sub * burst_bytes
                )
        for b in range(56):
            for c in range(128):
                trace_row_wave_bdl_8ch.append((wave + c) * row_bytes + b * burst_bytes)
    assert_unique_bursts(trace_row_wave_bdl_8ch, 262144, f"INT4_GEMV_8CH_D{d_dim}/Row-Aligned Wave-BDL")
    traces["Row-Aligned Wave-BDL"] = trace_row_wave_bdl_8ch

    num_nat_tiles = 3584
    assert num_nat_tiles % 128 == 0
    trace_nat_1kb_8ch: List[int] = []
    for wave_idx, wave in enumerate(range(0, num_nat_tiles, 128)):
        oct_id = wave_idx // 8
        sub_s = wave_idx % 8
        for sub in range(8):
            for c in range(128):
                trace_nat_1kb_8ch.append(
                    bdl_s_base + (oct_id * 128 + c) * row_bytes + sub_s * 128 + sub * burst_bytes
                )
        for b in range(64):
            for c in range(128):
                trace_nat_1kb_8ch.append((wave + c) * row_bytes + b * burst_bytes)
    assert_unique_bursts(trace_nat_1kb_8ch, 258048, f"INT4_GEMV_8CH_D{d_dim}/Natural 1KB Row-BDL")
    traces["Natural 1KB Row-BDL"] = trace_nat_1kb_8ch

    trace_hyper_8ch: List[int] = []
    for wave in range(0, num_tiles, 128):
        for b in range(64):
            for container in range(128):
                capsule_id = wave + container
                trace_hyper_8ch.append(capsule_id * row_bytes + b * burst_bytes)
    assert_unique_bursts(trace_hyper_8ch, 262144, f"INT4_GEMV_8CH_D{d_dim}/Coupled Hyperblocking")
    traces["Coupled Hyperblocking"] = trace_hyper_8ch

    trace_hyper63_8ch: List[int] = []
    for wave in range(0, num_tiles, 128):
        for b in range(63):
            for container in range(128):
                capsule_id = wave + container
                trace_hyper63_8ch.append(capsule_id * row_bytes + b * burst_bytes)
    assert_unique_bursts(trace_hyper63_8ch, 4096 * 63, f"INT4_GEMV_8CH_D{d_dim}/Coupled HT (63-burst useful)")
    traces["Coupled HT (63-burst useful)"] = trace_hyper63_8ch
    return traces


def useful_ratio_for_gemv(scheme: str) -> tuple[float, float]:
    """Return (fetched_useful_ratio, allocated_footprint_density_pct) for each GEMV layout.

    All 56-group layouts (Separate W+S, Tiled Unpacked, Single-Array BDL, Wave-Striped BDL,
    Row-Aligned Wave-BDL, Coupled Hyperblocking) issue 64 x 16B = 1,024 B of bus transfers
    per tile for 56 * (16B W + 2B FP16 scale) = 1,008 B of useful data (63/64 = 98.44% bus
    efficiency; Row-Aligned Wave-BDL skips its 128B W-row pad on the bus while still paying
    88.73% allocated capacity at 1,136 B). Natural 1KB Row-BDL (64 groups/tile = 1,024B W +
    128B S = 1,152B) and Coupled HT (63-burst useful, skipping the 16B Slack burst) achieve
    100.00% fetched payload efficiency.
    """
    if scheme == "Natural 1KB Row-BDL":
        return 1.0, 100.0
    if scheme == "Coupled HT (63-burst useful)":
        return 1.0, round(100.0 * 1008.0 / 1024.0, 2)
    if scheme == "Row-Aligned Wave-BDL":
        return 1008.0 / 1024.0, round(100.0 * 1008.0 / 1136.0, 2)
    if scheme == "Coupled Hyperblocking":
        return 1008.0 / 1024.0, round(100.0 * 1008.0 / 1024.0, 2)
    return 1008.0 / 1024.0, 100.0


def build_kv_cache_traces_8ch(seed: int = 42) -> Dict[str, List[int]]:
    """
    8-channel (128 bank) Paged KV-Cache decode trace (524,288 unique 16 B bursts):
    Under rorababgchco (ch = container % 8, bank_in_ch = container // 8), assigns head h
    exclusively to channel h with K on banks 0..7 and V on banks 8..15, striping 8
    blocks per wave across all 128 banks concurrently.
    Also builds 8-channel Wave versions of Bank-Colored 4 KB PagedAttn, Bank-XOR 1 KB KV,
    and a rochrababgco-aware Bank-XOR 1 KB KV baseline.
    """
    kv = build_kv_cache_traces(seed)
    num_banks_per_ch = 16
    num_channels = 8
    total_containers = num_banks_per_ch * num_channels  # 128
    row_bytes = 1024
    burst_bytes = 16
    num_blocks = 256  # L=4096 / 16
    num_kv_heads = 8
    rows_per_page = 4  # 4096 B / 1024 B
    sampled_blocks = list(range(0, num_blocks, 2))  # 128 blocks
    assert len(sampled_blocks) % 8 == 0

    # Practitioner 1 (8ch): Bank-Colored 4 KB contiguous pages across 4 blocks x 8 heads = 32 slots/wave
    trace_colored_4kb_8ch: List[int] = []
    for wave in range(0, 128, 4):
        for r_sub in range(rows_per_page):
            for off in range(0, row_bytes, burst_bytes):
                for b_loc in range(4):
                    for h in range(num_kv_heads):
                        slot = b_loc * num_kv_heads + h
                        k_row = ((wave // 4) * 64 + slot) * 4 + r_sub
                        trace_colored_4kb_8ch.append(k_row * row_bytes + off)
            for off in range(0, row_bytes, burst_bytes):
                for b_loc in range(4):
                    for h in range(num_kv_heads):
                        slot = 32 + b_loc * num_kv_heads + h
                        v_row = ((wave // 4) * 64 + slot) * 4 + r_sub
                        trace_colored_4kb_8ch.append(v_row * row_bytes + off)
    assert_unique_bursts(trace_colored_4kb_8ch, 524288, "PagedKV_8CH/Bank-Colored 4KB PagedAttn")
    kv["Bank-Colored 4KB PagedAttn"] = trace_colored_4kb_8ch

    # Practitioner 2 (8ch, rorab-aligned): Bank-XOR 1 KB sub-paged KV balanced under rorababgchco
    trace_xor_1kb_8ch: List[int] = []
    for wave in range(0, 128, 8):
        for r_sub in range(rows_per_page):
            row_wave = (wave // 8) * rows_per_page + r_sub
            for off in range(0, row_bytes, burst_bytes):
                for b_loc in range(8):
                    for h in range(num_kv_heads):
                        c_k = ((wave * 3 + b_loc + r_sub) % num_banks_per_ch) * num_channels + h
                        trace_xor_1kb_8ch.append(((row_wave * 2 + 0) * total_containers + c_k) * row_bytes + off)
            for off in range(0, row_bytes, burst_bytes):
                for b_loc in range(8):
                    for h in range(num_kv_heads):
                        c_v = ((wave * 5 + 4 + b_loc + r_sub) % num_banks_per_ch) * num_channels + h
                        trace_xor_1kb_8ch.append(((row_wave * 2 + 1) * total_containers + c_v) * row_bytes + off)
    assert_unique_bursts(trace_xor_1kb_8ch, 524288, "PagedKV_8CH/Bank-XOR 1KB Sub-Paged KV")
    kv["Bank-XOR 1KB Sub-Paged KV"] = trace_xor_1kb_8ch

    # Practitioner 3 (8ch, rochr-aware): Bank-XOR 1 KB sub-paged KV placing channel in high container bits
    # (ch = container // 16, bank_in_ch = container % 16) matching rochrababgco without K/V overlap
    trace_xor_rochr_8ch: List[int] = []
    for wave in range(0, 128, 8):
        for r_sub in range(rows_per_page):
            row_wave = (wave // 8) * rows_per_page + r_sub
            for off in range(0, row_bytes, burst_bytes):
                for b_loc in range(8):
                    for h in range(num_kv_heads):
                        c_k = h * num_banks_per_ch + ((wave * 3 + b_loc + r_sub) % num_banks_per_ch)
                        trace_xor_rochr_8ch.append(((row_wave * 2 + 0) * total_containers + c_k) * row_bytes + off)
            for off in range(0, row_bytes, burst_bytes):
                for b_loc in range(8):
                    for h in range(num_kv_heads):
                        c_v = h * num_banks_per_ch + ((wave * 5 + 4 + b_loc + r_sub) % num_banks_per_ch)
                        trace_xor_rochr_8ch.append(((row_wave * 2 + 1) * total_containers + c_v) * row_bytes + off)
    assert_unique_bursts(trace_xor_rochr_8ch, 524288, "PagedKV_8CH/Bank-XOR 1KB (rochr-aware)")
    kv["Bank-XOR 1KB (rochr-aware)"] = trace_xor_rochr_8ch

    trace_hyper_8ch: List[int] = []
    # Process waves of 8 blocks x 8 heads x 2 (K/V) = 128 active 1 KB rows across 128 containers
    for wave_idx in range(0, len(sampled_blocks), 8):
        for r_sub in range(rows_per_page):
            row_wave_id = (wave_idx // 8) * rows_per_page + r_sub
            for off in range(0, row_bytes, burst_bytes):
                for b_loc in range(8):
                    for h in range(num_kv_heads):
                        # Emit K across all 8 channels (h=0..7) before V across all 8 channels
                        k_container = b_loc * num_channels + h
                        k_row_byte = (row_wave_id * total_containers + k_container) * row_bytes
                        trace_hyper_8ch.append(k_row_byte + off)
                    for h in range(num_kv_heads):
                        v_container = (8 + b_loc) * num_channels + h
                        v_row_byte = (row_wave_id * total_containers + v_container) * row_bytes
                        trace_hyper_8ch.append(v_row_byte + off)

    assert_unique_bursts(trace_hyper_8ch, 524288, "PagedKV_8CH/Bank-Partitioned KV Hyperblocking")
    kv["Bank-Partitioned KV Hyperblocking"] = trace_hyper_8ch
    return kv


def run_layout_vs_schedule_ablation(
    runner_bin: Path, scratch: Path
) -> Dict[str, Dict]:
    """
    2x2 factorial DRAMSim3 ablation isolating physical memory layout
    (Separate BDL vs Coupled Capsule / Bank-Partitioned KV) from the
    issuing schedule (Sequential vs 16-Bank Wave / 8+8 Bank Pipelined).
    Also reports useful-payload effective bandwidth (1008 B / 1024 B = 98.44%
    for INT4 G=32 capsules: 896 B weights + 112 B FP16 scales + 16 B row slack).
    """
    policies = [("fifo", INI_FIFO), ("frfcfs", INI_FRFCFS)]
    row_bytes = 1024
    burst_bytes = 16
    num_tiles = 4096  # D=4096: 256 r_groups * 16 k_blks

    bdl_w_base = 0
    bdl_s_base = 8 * 1024 * 1024

    # 1. BDL + Sequential
    bdl_seq: List[int] = []
    for tile_id in range(num_tiles):
        for sub in range(8):
            bdl_seq.append(bdl_s_base + tile_id * 128 + sub * burst_bytes)
        for b in range(56):
            bdl_seq.append(bdl_w_base + tile_id * 896 + b * burst_bytes)

    # 2. BDL + 16-Bank Wave (interleaves 16 logical tiles identically to hyperblocking's wave loop)
    bdl_wave: List[int] = []
    for wave in range(0, num_tiles, 16):
        for sub in range(8):
            for t in range(16):
                bdl_wave.append(bdl_s_base + (wave + t) * 128 + sub * burst_bytes)
        for b in range(56):
            for t in range(16):
                bdl_wave.append(bdl_w_base + (wave + t) * 896 + b * burst_bytes)

    # 3. Capsule + Sequential (paired 1 KB row layout, one capsule completed before next)
    cap_seq: List[int] = []
    for tile_id in range(num_tiles):
        for b in range(64):
            cap_seq.append(tile_id * row_bytes + b * burst_bytes)

    # 4. Capsule + 16-Bank Wave (paired 1 KB row layout + 16-bank interleaved wave)
    cap_wave: List[int] = []
    for wave in range(0, num_tiles, 16):
        for b in range(64):
            for bank in range(16):
                cap_wave.append((wave + bank) * row_bytes + b * burst_bytes)

    gemv_variants = {
        "BDL_Sequential": bdl_seq,
        "BDL_16BankWave": bdl_wave,
        "Capsule_Sequential": cap_seq,
        "Capsule_16BankWave": cap_wave,
    }
    gemv_out: Dict[str, Dict] = {}
    payload_density = 1008.0 / 1024.0  # 896B weights + 112B FP16 scales per 1024B row (G=32)
    for name, tr in gemv_variants.items():
        assert_unique_bursts(tr, 262144, f"Ablation_GEMV_D4096/{name}")
        gemv_out[name] = {}
        for pol_name, ini in policies:
            res = run_single_trace(runner_bin, ini, tr, scratch)
            # All four 56-group GEMV traces fetch 1024 B (896 B weights + 128 B scale octets)
            # for 1008 B of useful payload (1008/1024 = 98.44% bus payload efficiency).
            # Separate BDL allocates 100% dense contiguous arrays, while Capsule aligns rows to 1024 B (98.44%).
            res["allocated_density_pct"] = 98.44 if "Capsule" in name else 100.0
            res["useful_payload_density_pct"] = round(100.0 * payload_density, 2)
            res["useful_payload_bw_gbps"] = round(res["achieved_bw_gbps"] * payload_density, 3)
            res["useful_payload_pct_of_peak"] = round(res["pct_of_16gbps_peak"] * payload_density, 2)
            gemv_out[name][pol_name] = res

    # KV-cache L=4096 ablation: same bank-partitioned K(0..7)/V(8..15) 1 KB layout
    # with Sequential head-by-head order vs Pipelined 8+8-bank interleaved lockstep
    num_banks = 16
    num_kv_heads = 8
    num_blocks = 256
    kv_seq: List[int] = []
    for blk in range(0, num_blocks, 2):
        for h in range(num_kv_heads):
            hk_bank = h % 8
            hv_bank = 8 + (h % 8)
            for r_sub in range(4):
                k_row_byte = ((blk * 4 + r_sub) * num_banks + hk_bank) * row_bytes
                v_row_byte = ((blk * 4 + r_sub) * num_banks + hv_bank) * row_bytes
                for off in range(0, row_bytes, burst_bytes):
                    kv_seq.append(k_row_byte + off)
                for off in range(0, row_bytes, burst_bytes):
                    kv_seq.append(v_row_byte + off)

    kv_pipe = build_kv_cache_traces(42)["Bank-Partitioned KV Hyperblocking"]
    assert_unique_bursts(kv_seq, 524288, "Ablation_KV_L4096/BankPart_Sequential")
    assert_unique_bursts(kv_pipe, 524288, "Ablation_KV_L4096/BankPart_Pipelined")

    kv_out: Dict[str, Dict] = {}
    for name, tr in (("BankPart_Sequential_KV", kv_seq), ("BankPart_Pipelined_KV", kv_pipe)):
        kv_out[name] = {}
        for pol_name, ini in policies:
            kv_out[name][pol_name] = run_single_trace(runner_bin, ini, tr, scratch)

    return {
        "int4_gemv_D4096_2x2": gemv_out,
        "paged_kv_L4096_schedule": kv_out,
        "capsule_payload_accounting": {
            "weights_bytes": 896,
            "fp16_scales_bytes_G32": 112,
            "useful_payload_bytes": 1008,
            "row_alignment_slack_bytes": 16,
            "capsule_row_bytes": 1024,
            "useful_payload_density_pct": 98.44,
        },
    }


def run_queue_depth_sweep(runner_bin: Path, scratch: Path) -> Dict[str, List[Dict]]:
    """Sweep FR-FCFS reorder queue depth Q in {1, 2, 4, 8, 16, 32} (Q=1 is FIFO)."""
    base_ini = INI_FRFCFS.read_text(encoding="utf-8")
    gemv_tr = build_gemv_traces(4096)
    kv_tr = build_kv_cache_traces(42)

    depths = [1, 2, 4, 8, 16, 32]
    gemv_sweep: List[Dict] = []
    kv_sweep: List[Dict] = []

    for q_depth in depths:
        cmd_q = min(8, q_depth)
        ini_txt = base_ini.replace("cmd_queue_size = 8", f"cmd_queue_size = {cmd_q}").replace(
            "trans_queue_size = 32", f"trans_queue_size = {q_depth}"
        )
        ini_q = scratch / f"hbm2_1ch_q{q_depth}.ini"
        ini_q.write_text(ini_txt, encoding="utf-8")

        g_row: Dict[str, object] = {"queue_depth": q_depth, "cmd_queue_size": cmd_q}
        for key, lbl in (
            ("Wave-Striped BDL", "wave_bdl"),
            ("Natural 1KB Row-BDL", "nat_1kb_bdl"),
            ("Coupled Hyperblocking", "coupled_ht"),
            ("Coupled HT (63-burst useful)", "coupled_ht_63"),
        ):
            r = run_single_trace(runner_bin, ini_q, gemv_tr[key], scratch)
            g_row[lbl] = {"bw_pct": r["pct_of_16gbps_peak"], "miss_pct": r["row_miss_pct"]}
        gemv_sweep.append(g_row)

        k_row: Dict[str, object] = {"queue_depth": q_depth, "cmd_queue_size": cmd_q}
        for key, lbl in (
            ("Bank-XOR 1KB Sub-Paged KV", "bank_xor_1kb"),
            ("Bank-Partitioned KV Hyperblocking", "bank_part_ht"),
        ):
            r = run_single_trace(runner_bin, ini_q, kv_tr[key], scratch)
            k_row[lbl] = {"bw_pct": r["pct_of_16gbps_peak"], "miss_pct": r["row_miss_pct"]}
        kv_sweep.append(k_row)

    return {"int4_gemv_D4096": gemv_sweep, "paged_kv_L4096": kv_sweep}


def run_stock_hbm2_64b_check(runner_bin: Path, scratch: Path) -> Dict[str, Dict]:
    """
    Verify INT4 GEMV (D=4096) under 128-bit channel / BL=4 (64 B burst) HBM2 configs:
      - `1KB_row_64B_burst`: 1 KB row buffer (columns=32, tCCD_S=2, tCCD_L=4 -> 32.0 GB/s peak)
      - `stock_HBM2_8Gb_x128_2KB_row`: upstream DRAMSim3 HBM2_8Gb_x128.ini timing (columns=64 -> 2 KB row,
        128-bit BL=4 -> 64 B burst, 32.0 GB/s DDR bus limit = bus_width * 2 / (8 * tCK))
    """
    base_fr = INI_FRFCFS.read_text(encoding="utf-8")
    num_tiles = 4096
    w_row_bytes = 2048
    num_k_blks = 16
    r_groups = 256
    s_base = 8 * 1024 * 1024

    t_sep, t_wave, t_roww, t_nat, t_cap = [], [], [], [], []
    for rg in range(r_groups):
        for kb in range(num_k_blks):
            kb_b = kb * 128
            for sub in range(2):
                for rs in range(7):
                    t_sep.append((rg * 7 + rs) * w_row_bytes + kb_b + sub * 64)
                t_sep.append(s_base + rg * w_row_bytes + kb_b + sub * 64)
    for wi, w in enumerate(range(0, num_tiles, 16)):
        for sub in range(2):
            for t in range(16):
                t_wave.append(s_base + (w + t) * 128 + sub * 64)
        for b in range(14):
            for t in range(16):
                t_wave.append((w + t) * 896 + b * 64)
        oct_id, sub_s = wi // 8, wi % 8
        for sub in range(2):
            for t in range(16):
                t_roww.append(s_base + (oct_id * 16 + t) * 1024 + sub_s * 128 + sub * 64)
        for b in range(14):
            for t in range(16):
                t_roww.append((w + t) * 1024 + b * 64)
        for b in range(16):
            for bk in range(16):
                t_cap.append((w + bk) * 1024 + b * 64)
    for wi, w in enumerate(range(0, 3584, 16)):
        oct_id, sub_s = wi // 8, wi % 8
        for sub in range(2):
            for t in range(16):
                t_nat.append(s_base + (oct_id * 16 + t) * 1024 + sub_s * 128 + sub * 64)
        for b in range(16):
            for t in range(16):
                t_nat.append((w + t) * 1024 + b * 64)

    traces_64b = {
        "Separate W+S": t_sep,
        "Wave-Striped BDL": t_wave,
        "Row-Aligned Wave-BDL": t_roww,
        "Natural 1KB Row-BDL": t_nat,
        "Coupled Hyperblocking": t_cap,
    }

    def make_ini_64b(cols: int, tccd_s: int, tccd_l: int, fifo: bool) -> str:
        txt = (
            base_fr.replace("columns = 64", f"columns = {cols}")
            .replace("device_width = 64", "device_width = 128")
            .replace("BL = 2", "BL = 4")
            .replace("bus_width = 64", "bus_width = 128")
            .replace("channel_size = 512", "channel_size = 1024")
            .replace("tCCD_S = 1", f"tCCD_S = {tccd_s}")
            .replace("tCCD_L = 2", f"tCCD_L = {tccd_l}")
        )
        if fifo:
            txt = txt.replace("cmd_queue_size = 8", "cmd_queue_size = 1").replace(
                "trans_queue_size = 32", "trans_queue_size = 1"
            )
        return txt

    out: Dict[str, Dict] = {}
    for cfg_name, cols, s, l in (
        ("1KB_row_64B_burst_32GBs", 32, 2, 4),
        ("stock_HBM2_8Gb_x128_2KB_row_32GBs", 64, 1, 2),
    ):
        cfg_res: Dict[str, Dict] = {}
        for pol_name, fifo in (("fifo", True), ("frfcfs", False)):
            ini_p = scratch / f"{cfg_name}_{pol_name}.ini"
            ini_p.write_text(make_ini_64b(cols, s, l, fifo), encoding="utf-8")
            pol_res: Dict[str, Dict] = {}
            for sch, tr in traces_64b.items():
                r = run_single_trace(runner_bin, ini_p, tr, scratch)
                # True physical 128-bit DDR HBM2 peak at tCK=1.0 ns is 32.0 GB/s (burst_cycle=BL/2=2)
                raw_32 = round(100.0 * r["achieved_bw_gbps"] / 32.0, 2)
                u_ratio, alloc_pct = useful_ratio_for_gemv(sch)
                pol_res[sch] = {
                    "exact_cycles": r["exact_cycles"],
                    "achieved_bw_gbps": r["achieved_bw_gbps"],
                    "pct_of_32gbps_peak": raw_32,
                    "useful_pct_of_32gbps_peak": round(raw_32 * u_ratio, 2),
                    "allocated_density_pct": alloc_pct,
                    "row_miss_pct": r["row_miss_pct"],
                    "num_act_cmds": r["num_act_cmds"],
                }
            cfg_res[pol_name] = pol_res
        out[cfg_name] = cfg_res
    return out


def _build_jedec_pch_32b_gemv_traces() -> Dict[str, List[int]]:
    """Build 32 B-burst INT4 GEMV traces (D=4096, 1 KB row, 131,072 bursts for 56-group layouts)."""
    num_tiles = 4096
    w_row_bytes = 2048
    num_k_blks = 16
    r_groups = 256
    s_base = 8 * 1024 * 1024

    t_sep, t_wave, t_roww, t_nat, t_cap = [], [], [], [], []
    for rg in range(r_groups):
        for kb in range(num_k_blks):
            kb_b = kb * 128
            for sub in range(4):
                for rs in range(7):
                    t_sep.append((rg * 7 + rs) * w_row_bytes + kb_b + sub * 32)
                t_sep.append(s_base + rg * w_row_bytes + kb_b + sub * 32)
    for wi, w in enumerate(range(0, num_tiles, 16)):
        for sub in range(4):
            for t in range(16):
                t_wave.append(s_base + (w + t) * 128 + sub * 32)
        for b in range(28):
            for t in range(16):
                t_wave.append((w + t) * 896 + b * 32)
        oct_id, sub_s = wi // 8, wi % 8
        for sub in range(4):
            for t in range(16):
                t_roww.append(s_base + (oct_id * 16 + t) * 1024 + sub_s * 128 + sub * 32)
        for b in range(28):
            for t in range(16):
                t_roww.append((w + t) * 1024 + b * 32)
        for b in range(32):
            for bk in range(16):
                t_cap.append((w + bk) * 1024 + b * 32)
    for wi, w in enumerate(range(0, 3584, 16)):
        oct_id, sub_s = wi // 8, wi % 8
        for sub in range(4):
            for t in range(16):
                t_nat.append(s_base + (oct_id * 16 + t) * 1024 + sub_s * 128 + sub * 32)
        for b in range(32):
            for t in range(16):
                t_nat.append((w + t) * 1024 + b * 32)

    return {
        "Separate W+S": t_sep,
        "Wave-Striped BDL": t_wave,
        "Row-Aligned Wave-BDL": t_roww,
        "Natural 1KB Row-BDL": t_nat,
        "Coupled Hyperblocking": t_cap,
    }


def run_jedec_pch_32b_check(runner_bin: Path, scratch: Path) -> Dict[str, Dict]:
    """
    Verify INT4 GEMV (D=4096) under physical JEDEC HBM2 Pseudo-Channel / Samsung FIMDRAM
    geometry: 64-bit bus, BL=4 -> 32 B column burst (32 columns per 1 KB row,
    tCCD_S=2, tCCD_L=4, 16.0 GB/s DDR peak at tCK=1.0 ns), plus 2 KB row control.
    """
    base_fr = INI_FRFCFS.read_text(encoding="utf-8")
    traces_32b = _build_jedec_pch_32b_gemv_traces()

    def make_ini_32b(cols: int, fifo: bool) -> str:
        txt = (
            base_fr.replace("columns = 64", f"columns = {cols}")
            .replace("BL = 2", "BL = 4")
            .replace("tCCD_S = 1", "tCCD_S = 2")
            .replace("tCCD_L = 2", "tCCD_L = 4")
        )
        if fifo:
            txt = txt.replace("cmd_queue_size = 8", "cmd_queue_size = 1").replace(
                "trans_queue_size = 32", "trans_queue_size = 1"
            )
        return txt

    out: Dict[str, Dict] = {}
    for cfg_name, cols in (("pch_512B_row_32B_burst_16GBs", 32), ("pch_1KB_row_32B_burst_16GBs", 64)):
        cfg_res: Dict[str, Dict] = {}
        for pol_name, fifo in (("fifo", True), ("frfcfs", False)):
            ini_p = scratch / f"{cfg_name}_{pol_name}.ini"
            ini_p.write_text(make_ini_32b(cols, fifo), encoding="utf-8")
            pol_res: Dict[str, Dict] = {}
            for sch, tr in traces_32b.items():
                r = run_single_trace(runner_bin, ini_p, tr, scratch)
                raw_16 = round(100.0 * r["achieved_bw_gbps"] / 16.0, 2)
                u_ratio, alloc_pct = useful_ratio_for_gemv(sch)
                pol_res[sch] = {
                    "exact_cycles": r["exact_cycles"],
                    "achieved_bw_gbps": r["achieved_bw_gbps"],
                    "pct_of_16gbps_peak": raw_16,
                    "useful_pct_of_16gbps_peak": round(raw_16 * u_ratio, 2),
                    "allocated_density_pct": alloc_pct,
                    "row_miss_pct": r["row_miss_pct"],
                    "num_act_cmds": r["num_act_cmds"],
                }
            cfg_res[pol_name] = pol_res
        out[cfg_name] = cfg_res
    return out


def run_jedec_pch_32b_kv_check(runner_bin: Path, scratch: Path) -> Dict[str, Dict]:
    """
    Replay Paged KV-Cache decode (L=4096, 8 KV heads, d_head=128, FP16, 1 KB row)
    under physical JEDEC HBM2 Pseudo-Channel 32 B column bursts (BL=4, tCCD_S=2,
    tCCD_L=4, 16 GB/s/ch, 128 GB/s 8-ch) across 1-ch (FIFO/FR-FCFS) and 8-ch
    (rorab/rochr x FIFO/FR-FCFS). Each trace has exactly 262,144 unique 32 B bursts (8.0 MiB).
    """
    def to_32b(trace_16b: List[int], label: str) -> List[int]:
        out_t = [a for a in trace_16b if (a & 31) == 0]
        assert len(out_t) == 262144, f"{label}: expected 262144 32B bursts, got {len(out_t)}"
        uniq = len({a >> 5 for a in out_t})
        assert uniq == 262144, f"{label}: duplicate 32B burst ({uniq} unique vs 262144)"
        return out_t

    def make_ini_32b_from(src_ini: Path) -> str:
        txt = src_ini.read_text(encoding="utf-8")
        return (
            txt.replace("BL = 2", "BL = 4")
            .replace("tCCD_S = 1", "tCCD_S = 2")
            .replace("tCCD_L = 2", "tCCD_L = 4")
        )

    ini_map_1ch = [
        ("fifo", INI_FIFO),
        ("frfcfs", INI_FRFCFS),
    ]
    ini_map_8ch = [
        ("fifo_8ch", INI_8CH_FIFO),
        ("fifo_8ch_rochrababgco", INI_8CH_ROCH_FIFO),
        ("frfcfs_8ch", INI_8CH_FRFCFS),
        ("frfcfs_8ch_rochrababgco", INI_8CH_ROCH_FRFCFS),
    ]

    kv_1ch_16 = build_kv_cache_traces(42)
    kv_8ch_16 = build_kv_cache_traces_8ch(42)
    # Build rochr-aware 8-ch bank-halves KV (ch=h, bank_k=b_loc in 0..7, bank_v=8+b_loc in 8..15)
    t_bh_rochr_8ch: List[int] = []
    for wave_idx in range(0, 128, 8):
        for r_sub in range(4):
            row_wave_id = (wave_idx // 8) * 4 + r_sub
            for off in range(0, 1024, 32):
                for b_loc in range(8):
                    for h in range(8):
                        kc = h * 16 + b_loc
                        t_bh_rochr_8ch.append(((row_wave_id * 128) + kc) * 1024 + off)
                    for h in range(8):
                        vc = h * 16 + (8 + b_loc)
                        t_bh_rochr_8ch.append(((row_wave_id * 128) + vc) * 1024 + off)
    assert len(t_bh_rochr_8ch) == 262144 and len({a >> 5 for a in t_bh_rochr_8ch}) == 262144

    res_1ch: Dict[str, Dict] = {}
    for pol_name, src_ini in ini_map_1ch:
        ini_p = scratch / f"kv32b_1ch_{pol_name}.ini"
        ini_p.write_text(make_ini_32b_from(src_ini), encoding="utf-8")
        for scheme, tr16 in kv_1ch_16.items():
            tr32 = to_32b(tr16, f"KV32B_1CH/{scheme}")
            r = run_single_trace(runner_bin, ini_p, tr32, scratch)
            pct = round(100.0 * r["achieved_bw_gbps"] / 16.0, 2)
            res_1ch.setdefault(scheme, {})[pol_name] = {
                "exact_cycles": r["exact_cycles"],
                "achieved_bw_gbps": r["achieved_bw_gbps"],
                "pct_of_16gbps_peak": pct,
                "pct_of_peak": pct,
                "useful_pct_of_peak": pct,
                "row_miss_pct": r["row_miss_pct"],
                "num_act_cmds": r["num_act_cmds"],
                "channel_imbalance_ratio": r["channel_imbalance_ratio"],
            }

    kv_8ch_32 = {k: to_32b(v, f"KV32B_8CH/{k}") for k, v in kv_8ch_16.items()}
    kv_8ch_32["Bank-Partitioned KV (rochr-aware)"] = t_bh_rochr_8ch

    res_8ch: Dict[str, Dict] = {}
    for pol_name, src_ini in ini_map_8ch:
        ini_p = scratch / f"kv32b_8ch_{pol_name}.ini"
        ini_p.write_text(make_ini_32b_from(src_ini), encoding="utf-8")
        for scheme, tr32 in kv_8ch_32.items():
            r = run_single_trace(runner_bin, ini_p, tr32, scratch)
            pct = round(100.0 * r["achieved_bw_gbps"] / 128.0, 2)
            res_8ch.setdefault(scheme, {})[pol_name] = {
                "exact_cycles": r["exact_cycles"],
                "achieved_bw_gbps": r["achieved_bw_gbps"],
                "pct_of_128gbps_peak": pct,
                "pct_of_peak": pct,
                "useful_pct_of_peak": pct,
                "row_miss_pct": r["row_miss_pct"],
                "num_act_cmds": r["num_act_cmds"],
                "channel_imbalance_ratio": r["channel_imbalance_ratio"],
            }

    return {"1ch": res_1ch, "8ch": res_8ch}


def run_jedec_pch_32b_queue_depth_sweep(runner_bin: Path, scratch: Path) -> Dict[str, List[Dict]]:
    """
    Sweep FR-FCFS reorder queue depth Q in {1, 2, 4, 8, 16, 32} (Q=1 equals FIFO)
    on physical JEDEC HBM2 Pseudo-Channel geometry (1 KB row, 64-bit bus, BL=4 -> 32 B
    column burst, tCCD_S=2, tCCD_L=4, 16.0 GB/s DDR peak at tCK=1.0 ns).
    """
    base_ini = (
        INI_FRFCFS.read_text(encoding="utf-8")
        .replace("BL = 2", "BL = 4")
        .replace("tCCD_S = 1", "tCCD_S = 2")
        .replace("tCCD_L = 2", "tCCD_L = 4")
    )
    gemv_tr = _build_jedec_pch_32b_gemv_traces()
    kv_16 = build_kv_cache_traces(42)

    def to_32b(trace_16b: List[int], label: str) -> List[int]:
        out_t = [a for a in trace_16b if (a & 31) == 0]
        assert len(out_t) == 262144 and len({a >> 5 for a in out_t}) == 262144, label
        return out_t

    kv_tr = {
        k: to_32b(kv_16[k], f"KV32B_QSWEEP/{k}")
        for k in ("Bank-XOR 1KB Sub-Paged KV", "Bank-Partitioned KV Hyperblocking")
    }

    depths = [1, 2, 4, 8, 16, 32]
    gemv_sweep: List[Dict] = []
    kv_sweep: List[Dict] = []

    for q_depth in depths:
        cmd_q = min(8, q_depth)
        ini_txt = base_ini.replace("cmd_queue_size = 8", f"cmd_queue_size = {cmd_q}").replace(
            "trans_queue_size = 32", f"trans_queue_size = {q_depth}"
        )
        ini_q = scratch / f"hbm2_1ch_32b_q{q_depth}.ini"
        ini_q.write_text(ini_txt, encoding="utf-8")

        g_row: Dict[str, object] = {"queue_depth": q_depth, "cmd_queue_size": cmd_q}
        for key, lbl in (
            ("Wave-Striped BDL", "wave_bdl"),
            ("Natural 1KB Row-BDL", "nat_1kb_bdl"),
            ("Coupled Hyperblocking", "coupled_ht"),
        ):
            r = run_single_trace(runner_bin, ini_q, gemv_tr[key], scratch)
            # Physical 64-bit DDR peak at tCK=1.0 ns is 16.0 GB/s (NOT run_single_trace's BL*width/tCK=32.0!)
            raw_16 = round(100.0 * r["achieved_bw_gbps"] / 16.0, 2)
            u_ratio, _ = useful_ratio_for_gemv(key)
            g_row[lbl] = {
                "raw_bw_pct": raw_16,
                "useful_bw_pct": round(raw_16 * u_ratio, 2),
                "miss_pct": r["row_miss_pct"],
            }
        gemv_sweep.append(g_row)

        k_row: Dict[str, object] = {"queue_depth": q_depth, "cmd_queue_size": cmd_q}
        for key, lbl in (
            ("Bank-XOR 1KB Sub-Paged KV", "bank_xor_1kb"),
            ("Bank-Partitioned KV Hyperblocking", "bank_part_ht"),
        ):
            r = run_single_trace(runner_bin, ini_q, kv_tr[key], scratch)
            pct_16 = round(100.0 * r["achieved_bw_gbps"] / 16.0, 2)
            k_row[lbl] = {"bw_pct": pct_16, "miss_pct": r["row_miss_pct"]}
        kv_sweep.append(k_row)

    return {"int4_gemv_D4096": gemv_sweep, "paged_kv_L4096": kv_sweep}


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
                res = run_single_trace(runner_bin, ini, tr, scratch)
                res["fetched_useful_pct"] = 100.0
                res["allocated_density_pct"] = 100.0
                res["useful_pct_of_peak"] = res["pct_of_peak"]
                kv_results[scheme][pol_name] = res
        for pol_name, _ in policies:
            base_cyc = kv_results["Contiguous Strided KV"][pol_name]["exact_cycles"]
            for scheme in kv_traces:
                cyc = kv_results[scheme][pol_name]["exact_cycles"]
                kv_results[scheme][pol_name]["speedup_vs_baseline"] = round(
                    base_cyc / cyc, 2
                )

        # Compute aggregate mean across D in {2048, 4096, 8192} for concise reporting
        gemv_schemes = (
            "Separate W+S",
            "Tiled Unpacked",
            "Single-Array BDL",
            "Wave-Striped BDL",
            "Row-Aligned Wave-BDL",
            "Natural 1KB Row-BDL",
            "Coupled Hyperblocking",
            "Coupled HT (63-burst useful)",
        )
        # Useful-payload storage efficiency per 1008 B useful data (896 B W + 112 B FP16 scales):
        # Row-Aligned Wave-BDL pays 1024 B W-row + 112 B S = 1136 B (88.73%; does not fetch the 128 B W-row pad),
        # while Coupled Hyperblocking co-locates W+S in one 1024 B row (1008/1024 = 98.44%).
        gemv_mean: Dict[str, Dict] = {}
        for scheme in gemv_schemes:
            u_ratio, alloc_pct = useful_ratio_for_gemv(scheme)
            gemv_mean[scheme] = {}
            for pol_name, _ in policies:
                rows = [gemv_results[f"D={d}"][scheme][pol_name] for d in (2048, 4096, 8192)]
                raw_bw = sum(r["pct_of_16gbps_peak"] for r in rows) / 3.0
                raw_gbps = sum(r["achieved_bw_gbps"] for r in rows) / 3.0
                gemv_mean[scheme][pol_name] = {
                    "row_miss_pct": round(sum(r["row_miss_pct"] for r in rows) / 3.0, 2),
                    "achieved_bw_gbps": round(raw_gbps, 3),
                    "useful_bw_gbps": round(raw_gbps * u_ratio, 3),
                    "pct_of_16gbps_peak": round(raw_bw, 2),
                    "useful_pct_of_peak": round(raw_bw * u_ratio, 2),
                    "fetched_useful_pct": round(100.0 * u_ratio, 2),
                    "allocated_density_pct": alloc_pct,
                    "avg_read_latency_cycles": round(sum(r["avg_read_latency_cycles"] for r in rows) / 3.0, 2),
                    "energy_pj_per_byte": round(sum(r["energy_pj_per_byte"] for r in rows) / 3.0, 2),
                    "speedup_vs_baseline": round(
                        sum(gemv_results[f"D={d}"]["Separate W+S"][pol_name]["exact_cycles"] for d in (2048, 4096, 8192))
                        / sum(r["exact_cycles"] for r in rows),
                        2,
                    ),
                }

        # 8-channel (128 bank, 128.0 GB/s raw peak) multi-channel stack validation
        policies_8ch = [
            ("fifo_8ch", INI_8CH_FIFO),
            ("fifo_8ch_rochrababgco", INI_8CH_ROCH_FIFO),
            ("frfcfs_8ch", INI_8CH_FRFCFS),
            ("frfcfs_8ch_rochrababgco", INI_8CH_ROCH_FRFCFS),
        ]
        gemv_8ch_results: Dict[str, Dict] = {}
        for d_dim in (2048, 4096, 8192):
            traces_8ch = build_gemv_traces_8ch(d_dim)
            d_key = f"D={d_dim}"
            gemv_8ch_results[d_key] = {}
            for scheme, tr in traces_8ch.items():
                gemv_8ch_results[d_key][scheme] = {}
                for pol_name, ini in policies_8ch:
                    gemv_8ch_results[d_key][scheme][pol_name] = run_single_trace(
                        runner_bin, ini, tr, scratch
                    )
            for pol_name, _ in policies_8ch:
                base_cyc = gemv_8ch_results[d_key]["Separate W+S"][pol_name]["exact_cycles"]
                for scheme in traces_8ch:
                    cyc = gemv_8ch_results[d_key][scheme][pol_name]["exact_cycles"]
                    gemv_8ch_results[d_key][scheme][pol_name]["speedup_vs_baseline"] = round(
                        base_cyc / cyc, 2
                    )

        gemv_8ch_mean: Dict[str, Dict] = {}
        for scheme in gemv_schemes:
            u_ratio, alloc_pct = useful_ratio_for_gemv(scheme)
            gemv_8ch_mean[scheme] = {}
            for pol_name, _ in policies_8ch:
                rows = [gemv_8ch_results[f"D={d}"][scheme][pol_name] for d in (2048, 4096, 8192)]
                raw_bw = sum(r["pct_of_peak"] for r in rows) / 3.0
                raw_gbps = sum(r["achieved_bw_gbps"] for r in rows) / 3.0
                gemv_8ch_mean[scheme][pol_name] = {
                    "row_miss_pct": round(sum(r["row_miss_pct"] for r in rows) / 3.0, 2),
                    "achieved_bw_gbps": round(raw_gbps, 3),
                    "useful_bw_gbps": round(raw_gbps * u_ratio, 3),
                    "pct_of_peak": round(raw_bw, 2),
                    "useful_pct_of_peak": round(raw_bw * u_ratio, 2),
                    "fetched_useful_pct": round(100.0 * u_ratio, 2),
                    "allocated_density_pct": alloc_pct,
                    "avg_read_latency_cycles": round(sum(r["avg_read_latency_cycles"] for r in rows) / 3.0, 2),
                    "energy_pj_per_byte": round(sum(r["energy_pj_per_byte"] for r in rows) / 3.0, 2),
                    "channel_imbalance_ratio": round(sum(r["channel_imbalance_ratio"] for r in rows) / 3.0, 3),
                    "speedup_vs_baseline": round(
                        sum(gemv_8ch_results[f"D={d}"]["Separate W+S"][pol_name]["exact_cycles"] for d in (2048, 4096, 8192))
                        / sum(r["exact_cycles"] for r in rows),
                        2,
                    ),
                }

        kv_8ch_traces = build_kv_cache_traces_8ch(42)
        kv_8ch_policies = [
            ("fifo_8ch", INI_8CH_FIFO),
            ("fifo_8ch_rochrababgco", INI_8CH_ROCH_FIFO),
            ("frfcfs_8ch", INI_8CH_FRFCFS),
            ("frfcfs_8ch_rochrababgco", INI_8CH_ROCH_FRFCFS),
        ]
        kv_8ch_results: Dict[str, Dict] = {}
        for scheme, tr in kv_8ch_traces.items():
            kv_8ch_results[scheme] = {}
            for pol_name, ini in kv_8ch_policies:
                res = run_single_trace(runner_bin, ini, tr, scratch)
                res["fetched_useful_pct"] = 100.0
                res["allocated_density_pct"] = 100.0
                res["useful_pct_of_peak"] = res["pct_of_peak"]
                kv_8ch_results[scheme][pol_name] = res
        for pol_name, _ in kv_8ch_policies:
            base_cyc = kv_8ch_results["Contiguous Strided KV"][pol_name]["exact_cycles"]
            for scheme in kv_8ch_traces:
                cyc = kv_8ch_results[scheme][pol_name]["exact_cycles"]
                kv_8ch_results[scheme][pol_name]["speedup_vs_baseline"] = round(
                    base_cyc / cyc, 2
                )

        ablation_results = run_layout_vs_schedule_ablation(runner_bin, scratch)
        queue_sweep_results = run_queue_depth_sweep(runner_bin, scratch)
        stock_64b_results = run_stock_hbm2_64b_check(runner_bin, scratch)
        pch_32b_results = run_jedec_pch_32b_check(runner_bin, scratch)
        pch_32b_kv_results = run_jedec_pch_32b_kv_check(runner_bin, scratch)
        queue_sweep_32b_results = run_jedec_pch_32b_queue_depth_sweep(runner_bin, scratch)

        # Cross-check Q=1 (FIFO) and Q=32 (FR-FCFS) endpoints of 32 B PC sweep
        p1k = pch_32b_results["pch_1KB_row_32B_burst_16GBs"]
        for qi, pol in ((0, "fifo"), (-1, "frfcfs")):
            gr = queue_sweep_32b_results["int4_gemv_D4096"][qi]
            for sch, lbl in (
                ("Wave-Striped BDL", "wave_bdl"),
                ("Natural 1KB Row-BDL", "nat_1kb_bdl"),
                ("Coupled Hyperblocking", "coupled_ht"),
            ):
                assert abs(gr[lbl]["raw_bw_pct"] - p1k[pol][sch]["pct_of_16gbps_peak"]) <= 0.01, (
                    f"32B PC GEMV Q={gr['queue_depth']} {lbl} mismatch: {gr[lbl]} vs {p1k[pol][sch]}"
                )
            kr = queue_sweep_32b_results["paged_kv_L4096"][qi]
            for sch, lbl in (
                ("Bank-XOR 1KB Sub-Paged KV", "bank_xor_1kb"),
                ("Bank-Partitioned KV Hyperblocking", "bank_part_ht"),
            ):
                assert abs(kr[lbl]["bw_pct"] - pch_32b_kv_results["1ch"][sch][pol]["pct_of_peak"]) <= 0.01, (
                    f"32B PC KV Q={kr['queue_depth']} {lbl} mismatch: {kr[lbl]} vs {pch_32b_kv_results['1ch'][sch][pol]}"
                )

    payload = {
        "config": {
            "simulator": "umd-memsys/DRAMSim3",
            "ini_preset": "hypothetical 64-bit 16 B fine-grained sub-burst sensitivity model (alongside 32 B JEDEC HBM2 PC / FIMDRAM and 64 B stock HBM2)",
            "protocol": "HBM",
            "channels": 1,
            "banks": 16,
            "bankgroups": 4,
            "banks_per_group": 4,
            "bus_width_bits": 64,
            "device_width_bits": 64,
            "burst_length": 2,
            "columns_ini": 64,
            "hbm_dual_cmd": True,
            "row_buffer_bytes": 1024,
            "burst_bytes": 16,
            "tCK_ns": 1.0,
            "data_rate_gbps_per_pin": 2.0,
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
        "layout_vs_schedule_ablation": ablation_results,
        "queue_depth_sweep_1ch": queue_sweep_results,
        "queue_depth_sweep_1ch_32B_pc": queue_sweep_32b_results,
        "jedec_pch_64b_32B_burst_check": pch_32b_results,
        "jedec_pch_32B_kv_cache_L4096": pch_32b_kv_results,
        "stock_hbm2_128b_64B_burst_check": stock_64b_results,
        "multi_channel_8ch_stack": {
            "config": {"channels": 8, "total_banks": 128, "raw_stack_peak_gbps": 128.0, "address_mappings": ["rorababgchco", "rochrababgco"]},
            "gemv_mean_2048_4096_8192": gemv_8ch_mean,
            "gemv_by_dimension": gemv_8ch_results,
            "paged_kv_cache_L4096": kv_8ch_results,
        },
    }
    OUT_JSON.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {OUT_JSON}")
    print("GEMV mean (1ch D=2048,4096,8192):", json.dumps(gemv_mean, indent=2))
    print("Paged KV (1ch L=4096):", json.dumps(kv_results, indent=2))
    print("Layout vs schedule ablation:", json.dumps(ablation_results, indent=2))
    print("GEMV mean (8ch 128GB/s stack):", json.dumps(gemv_8ch_mean, indent=2))
    print("Paged KV (8ch 128GB/s stack):", json.dumps(kv_8ch_results, indent=2))
    print("Queue-depth sweep (1ch):", json.dumps(queue_sweep_results, indent=2))
    print("Queue-depth sweep (1ch 32B PC):", json.dumps(queue_sweep_32b_results, indent=2))
    print("JEDEC 32B-burst PC/FIMDRAM check (1ch D=4096):", json.dumps(pch_32b_results, indent=2))
    print("Stock 64B-burst HBM2 check (1ch D=4096):", json.dumps(stock_64b_results, indent=2))


if __name__ == "__main__":
    main()
