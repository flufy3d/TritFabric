// Interfaces of the G1 benchmark kernels.
#pragma once
#include <cstdint>
#include <vector>

#include "common.h"

enum class StreamKind { Read, Copy, Triad, CopyNT, TriadNT };

void run_stream(size_t n_doubles, int nthreads, int reps,
                const std::vector<StreamKind>& kinds, std::vector<tf::StreamRow>& out);

// int8 dot throughput (vpmaddubsw + vpmaddwd), per-thread working set is
// `per_thread_bytes`; variants differ only in that size.
void run_int8(size_t per_thread_bytes, double target_seconds, int nthreads, int reps,
              const char* variant, std::vector<tf::Int8Row>& out);

// PTQ1_0 GEMV at the real FFN shape. Builds the packed matrices, verifies the
// load-time reorder, runs the kernels and the parity checks.
struct GemvConfig {
    int     M = 17408;          // FFN rows per logical matrix
    int     K = 5120;           // contraction length
    int     replicas = 28;      // logical copies so packed weights exceed 512 MiB
    int     reps = 3;
    uint64_t seed = 0x5EED1234ull;
};
void run_gemv(const GemvConfig& cfg, std::vector<int> thread_counts,
              std::vector<tf::GemvRow>& out, std::vector<tf::ParityRow>& parity,
              std::string* layout_notes);

// PTQ1_0 helper: build packed matrices. Exposed for --selftest.
void build_ptq_arrays(const GemvConfig& cfg, int nthreads,
                      std::vector<uint8_t>& native, std::vector<uint8_t>& reordered,
                      int64_t* rows_out, int64_t* native_row_bytes, int64_t* reorder_row_bytes);
