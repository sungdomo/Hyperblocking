// Cycle-exact DRAMSim3 trace replay harness using MemorySystem directly so that
// ClockTick() stops on the exact cycle the final read callback completes
// (avoiding TraceBasedCPU fixed-cycle idle-tick dilution).

#include <cstdint>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

#include "dramsim3.h"

int main(int argc, char** argv) {
    if (argc != 4) {
        std::cerr << "Usage: " << argv[0]
                  << " <ini_path> <out_dir> <trace_bin_path>\n";
        return 1;
    }

    const std::string ini_path = argv[1];
    const std::string out_dir = argv[2];
    const std::string trace_path = argv[3];

    std::ifstream ifs(trace_path, std::ios::binary | std::ios::ate);
    if (!ifs) {
        std::cerr << "Failed to open trace binary: " << trace_path << "\n";
        return 1;
    }
    const std::streamsize byte_size = ifs.tellg();
    if (byte_size <= 0 || (byte_size % static_cast<std::streamsize>(sizeof(uint64_t))) != 0) {
        std::cerr << "Invalid trace binary size: " << byte_size << "\n";
        return 1;
    }
    ifs.seekg(0, std::ios::beg);
    std::vector<uint64_t> addrs(static_cast<size_t>(byte_size) / sizeof(uint64_t));
    if (!ifs.read(reinterpret_cast<char*>(addrs.data()), byte_size)) {
        std::cerr << "Failed to read trace binary.\n";
        return 1;
    }

    uint64_t completed_reads = 0;
    auto read_cb = [&completed_reads](uint64_t /*addr*/) { completed_reads++; };
    auto write_cb = [](uint64_t /*addr*/) {};

    dramsim3::MemorySystem* mem =
        dramsim3::GetMemorySystem(ini_path, out_dir, read_cb, write_cb);

    size_t issued = 0;
    uint64_t cycles = 0;
    const size_t total = addrs.size();

    while (completed_reads < total) {
        while (issued < total && mem->WillAcceptTransaction(addrs[issued], false)) {
            mem->AddTransaction(addrs[issued], false);
            issued++;
        }
        mem->ClockTick();
        cycles++;
    }

    mem->PrintStats();
    std::cout << "{\"exact_cycles\": " << cycles
              << ", \"completed_reads\": " << completed_reads
              << ", \"burst_bytes\": " << (mem->GetBusBits() / 8 * mem->GetBurstLength())
              << ", \"tCK_ns\": " << mem->GetTCK() << "}\n";
    delete mem;
    return 0;
}
