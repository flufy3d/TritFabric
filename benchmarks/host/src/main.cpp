// G1 host microbenchmark driver.
//
// Prints a machine state snapshot (idle load, top CPU consumers, effective
// clock), runs STREAM / int8 dot / PTQ1_0 GEMV, checks parity against scalar
// references and writes results.json + results.csv.
#include <cstdarg>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "bench.h"
#include "common.h"
#include "ptq.h"

namespace {

struct Options {
    std::string out_dir = "runs/01-host-kernel";
    int  reps = 3;
    bool quick = false;
    std::string only;
    std::vector<int> threads;
};

std::string json_escape(const std::string& s) {
    std::string o;
    for (char c : s) {
        if (c == '"' || c == '\\') { o.push_back('\\'); o.push_back(c); }
        else if ((unsigned char)c < 0x20) { o.push_back(' '); }
        else o.push_back(c);
    }
    return o;
}

std::string timestamp() {
    SYSTEMTIME st;
    GetLocalTime(&st);
    char b[64];
    std::snprintf(b, sizeof(b), "%04d-%02d-%02dT%02d:%02d:%02d",
                  st.wYear, st.wMonth, st.wDay, st.wHour, st.wMinute, st.wSecond);
    return b;
}

bool make_dirs(const std::string& path) {
    std::string cur;
    for (size_t i = 0; i < path.size(); ++i) {
        const char c = path[i];
        cur.push_back(c);
        if (c == '/' || c == '\\') {
            std::string dir = cur.substr(0, cur.size() - 1);
            if (!dir.empty()) CreateDirectoryA(dir.c_str(), nullptr);
        }
    }
    CreateDirectoryA(cur.c_str(), nullptr);
    return GetFileAttributesA(path.c_str()) != INVALID_FILE_ATTRIBUTES;
}

// ------------------------------------------------------------- self test ---

int selftest() {
    int failures = 0;
    // (1) pack_from_trits -> dequantize must reproduce t * d exactly.
    for (int trial = 0; trial < 200; ++trial) {
        tf::SplitMix64 rng(0xABCDEFull + (uint64_t)trial);
        int8_t t[ptq::QK];
        for (int i = 0; i < ptq::QK; ++i) {
            const uint64_t r = rng.next();
            t[i] = (int8_t)((int)((r >> 3) % 3) - 1);
        }
        const float d = 0.02f * (0.5f + (float)rng.uniform());
        ptq::block b;
        ptq::pack_from_trits(t, tf::f32_to_f16(d), b);
        float out[ptq::QK];
        ptq::dequantize_row(&b, out, ptq::QK);
        const float dq = tf::f16_to_f32(b.d);
        for (int i = 0; i < ptq::QK; ++i) {
            const float expect = (float)t[i] * dq;
            if (out[i] != expect) {
                std::printf("  selftest(1) mismatch trial %d elem %d: %g vs %g\n", trial, i, out[i], expect);
                ++failures;
                break;
            }
        }
    }
    // (2) byte equality with the copied reference encoder for exactly
    //     representable ternary weights (d = 3 * 2^-7 is exact in fp16).
    for (int trial = 0; trial < 200; ++trial) {
        tf::SplitMix64 rng(0x13579ull + (uint64_t)trial);
        int8_t t[ptq::QK];
        for (int i = 0; i < ptq::QK; ++i) {
            const uint64_t r = rng.next();
            t[i] = (int8_t)((int)((r >> 3) % 3) - 1);
        }
        const float d = 0.0234375f;  // 3 * 2^-7
        float x[ptq::QK];
        for (int i = 0; i < ptq::QK; ++i) x[i] = (float)t[i] * d;
        ptq::block ref;
        ptq::quantize_row_ref(x, &ref, ptq::QK);
        ptq::block fast;
        ptq::pack_from_trits(t, tf::f32_to_f16(d), fast);
        if (std::memcmp(&ref, &fast, sizeof(ref)) != 0) {
            std::printf("  selftest(2) encoder byte mismatch at trial %d\n", trial);
            ++failures;
            break;
        }
        int8_t back[ptq::QK];
        ptq::block_trits(ref, back);
        if (std::memcmp(t, back, ptq::QK) != 0) {
            std::printf("  selftest(2) trit round-trip mismatch at trial %d\n", trial);
            ++failures;
            break;
        }
    }
    // (3) trit decode agrees with the float decoder.
    {
        tf::SplitMix64 rng(0x2468ull);
        int8_t t[ptq::QK];
        for (int i = 0; i < ptq::QK; ++i) t[i] = (int8_t)((int)(rng.next() % 3) - 1);
        ptq::block b;
        ptq::pack_from_trits(t, tf::f32_to_f16(0.5f), b);
        float f[ptq::QK];
        int8_t tt[ptq::QK];
        ptq::dequantize_row(&b, f, ptq::QK);
        ptq::block_trits(b, tt);
        for (int i = 0; i < ptq::QK; ++i) {
            if (f[i] != (float)tt[i] * 0.5f || tt[i] != t[i]) { ++failures; break; }
        }
    }
    std::printf("selftest: %s (%d failures)\n", failures ? "FAIL" : "PASS", failures);
    return failures ? 1 : 0;
}

// -------------------------------------------------------------- reporting ---

struct Report {
    std::string json;
    std::string csv;
    void j(const char* fmt, ...) {
        char buf[4096];
        va_list ap;
        va_start(ap, fmt);
        std::vsnprintf(buf, sizeof(buf), fmt, ap);
        va_end(ap);
        json += buf;
    }
};

}  // namespace

int main(int argc, char** argv) {
    setvbuf(stdout, nullptr, _IONBF, 0);  // keep output even if a kernel crashes
    SetPriorityClass(GetCurrentProcess(), HIGH_PRIORITY_CLASS);
    Options opt;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--out" && i + 1 < argc) opt.out_dir = argv[++i];
        else if (a == "--reps" && i + 1 < argc) opt.reps = std::atoi(argv[++i]);
        else if (a == "--quick") opt.quick = true;
        else if (a == "--threads" && i + 1 < argc) {
            opt.threads.clear();
            std::string list = argv[++i];
            size_t pos = 0;
            while (pos <= list.size()) {
                const size_t c = list.find(',', pos);
                const std::string tok = list.substr(pos, c == std::string::npos ? std::string::npos : c - pos);
                if (!tok.empty()) opt.threads.push_back(std::atoi(tok.c_str()));
                if (c == std::string::npos) break;
                pos = c + 1;
            }
        }
        else if (a == "--only" && i + 1 < argc) opt.only = argv[++i];
        else if (a == "--selftest") return selftest();
        else if (a == "--help" || a == "-h") {
            std::printf("usage: host_bench [--out DIR] [--reps N] [--threads 6,12] [--quick] "
                        "[--only stream|int8|gemv] [--selftest]\n");
            return 0;
        } else {
            std::fprintf(stderr, "unknown argument: %s\n", a.c_str());
            return 2;
        }
    }

    std::printf("=== TritFabric G1 host microbenchmarks ===\n");
    std::printf("build      : %s  flags=\"%s\"  msvc=%s  ndebug=%d\n",
                TF_BUILD_TYPE, TF_CXX_FLAGS, tf::msvc_version().c_str(),
#ifdef NDEBUG
                1
#else
                0
#endif
    );
    std::printf("engine pin : flufy3d/llama.cpp 18e1fa823b8bd2ad9459ad382ae080566ff5c106 "
                "(PTQ1_0 layout copied, not linked)\n");

    const bool release = std::strstr(TF_CXX_FLAGS, "/O2") != nullptr || std::strstr(TF_CXX_FLAGS, "-O2") != nullptr;
    std::printf("opt check  : %s\n", release ? "PASS (/O2 present)" : "FAIL (no /O2 in release flags)");

    // ---- machine state ----------------------------------------------------
    SYSTEM_INFO si;
    GetSystemInfo(&si);
    MEMORYSTATUSEX ms{};
    ms.dwLength = sizeof(ms);
    GlobalMemoryStatusEx(&ms);
    const tf::Topology& tp = tf::topology();
    std::printf("cpu        : %lu logical, %d physical cores, %d LPs\n",
                (unsigned long)si.dwNumberOfProcessors, (int)tp.cores.size(), tp.nlps);
    {
        const int probe[] = {1, 3, 6, 12};
        for (int nt : probe) {
            const std::vector<int> l = tf::pick_lps(nt);
            std::printf("  affinity %2d:", nt);
            for (int x : l) std::printf(" %d", x);
            std::printf("\n");
        }
    }

    std::printf("idle probe : sampling 2 s ...\n");
    std::fflush(stdout);
    const double idle_before = tf::cpu_idle_pct(2.0);
    double idle_min = idle_before;
    const std::vector<tf::ProcCpu> top = tf::top_cpu_consumers(1.0, 6);
    std::printf("idle       : %.1f%% of machine capacity idle before the run\n", idle_before);
    std::printf("top cpu    :");
    for (const auto& p : top) std::printf(" %s(%.1f%%)", p.name.c_str(), p.cpu_pct);
    std::printf("\n");
    const char* blocked[] = {"llama-cli.exe", "llama-server.exe", "llama-bench.exe",
                             "cl.exe", "link.exe", "msbuild.exe", "python.exe", "pythonw.exe",
                             "ffmpeg.exe", "nvcc.exe", "ninja.exe"};
    std::string blockers;
    for (const char* b : blocked) {
        if (tf::proc_running(b)) { blockers += b; blockers += " "; }
    }
    std::printf("blockers   : %s\n", blockers.empty() ? "none" : blockers.c_str());

    const double tsc = tf::tsc_ghz();
    const tf::ClockReading clk0 = tf::read_clock_mhz();
    std::printf("clock      : idle %.2f GHz max / %.2f mean over %d LPs; TSC %.2f GHz (nominal 3.30)\n",
                clk0.max_ghz, clk0.mean_ghz, clk0.cores, tsc);

    // ---- prepare results --------------------------------------------------
    std::vector<tf::StreamRow> stream;
    std::vector<tf::Int8Row>   int8;
    std::vector<tf::GemvRow>   gemv;
    std::vector<tf::ParityRow> parity;

    const bool do_stream = opt.only.empty() || opt.only == "stream";
    const bool do_int8   = opt.only.empty() || opt.only == "int8";
    const bool do_gemv   = opt.only.empty() || opt.only == "gemv";

    // ---- STREAM -----------------------------------------------------------
    std::vector<int> thread_counts = {6, 12};
    if (!opt.threads.empty()) thread_counts = opt.threads;
    if (do_stream) {
        std::printf("\n--- STREAM ---\n");
        const size_t n_doubles = opt.quick ? (size_t)(64ull << 20) / 8 : (size_t)(1ull << 30) / 8;
        const std::vector<StreamKind> kinds = {
            StreamKind::Read, StreamKind::Copy, StreamKind::Triad, StreamKind::TriadNT};
        for (int nt : thread_counts) {
            run_stream(n_doubles, nt, opt.reps, kinds, stream);
        }
        idle_min = std::min(idle_min, tf::cpu_idle_pct(1.0));
    }

    // ---- int8 dot ---------------------------------------------------------
    if (do_int8) {
        std::printf("\n--- int8 dot (vpmaddubsw + vpmaddwd) ---\n");
        struct V { const char* name; size_t bytes; };
        std::vector<V> variants = {
            {"l1",   opt.quick ? (8u << 10) : (8u << 10)},
            {"l2",   opt.quick ? (64u << 10) : (128u << 10)},
            {"dram", opt.quick ? (2u << 20) : (16u << 20)},
        };
        const double target = opt.quick ? 0.05 : 0.20;
        for (int nt : thread_counts) {
            for (const V& v : variants) {
                run_int8(v.bytes, target, nt, opt.reps, v.name, int8);
            }
        }
        idle_min = std::min(idle_min, tf::cpu_idle_pct(1.0));
    }

    // ---- PTQ1_0 GEMV ------------------------------------------------------
    std::string layout_notes;
    if (do_gemv) {
        std::printf("\n--- PTQ1_0 GEMV (M=17408, K=5120) ---\n");
        GemvConfig cfg;
        cfg.reps = opt.reps;
        if (opt.quick) cfg.replicas = 1;
        run_gemv(cfg, thread_counts, gemv, parity, &layout_notes);
        idle_min = std::min(idle_min, tf::cpu_idle_pct(1.0));
    }

    const tf::ClockReading clk1 = tf::read_clock_mhz();
    const double clock_boot = clk0.max_ghz;
    const double clock_hot  = clk1.max_ghz;
    const double clock_mean = clk1.mean_ghz;
    std::printf("\nclock      : %.2f GHz max / %.2f mean over %d LPs right after the run\n",
                clock_hot, clock_mean, clk1.cores);

    // ---- gate evaluation --------------------------------------------------
    double best_read = 0, best_read_6 = 0, best_read_12 = 0;
    for (const auto& r : stream) {
        if (std::strcmp(r.kernel, "read") == 0) {
            best_read = std::max(best_read, r.median_gbs);
            if (r.threads == 6)  best_read_6  = r.median_gbs;
            if (r.threads == 12) best_read_12 = r.median_gbs;
        }
    }
    double best_4q = 0, best_4q_6 = 0, best_4q_12 = 0;
    for (const auto& r : gemv) {
        if (r.nq == 4 && std::strcmp(r.kernel, "reorder2b_g128") == 0) {
            best_4q = std::max(best_4q, r.median_gmacs);
            if (r.threads == 6)  best_4q_6  = r.median_gmacs;
            if (r.threads == 12) best_4q_12 = r.median_gmacs;
        }
    }
    std::printf("\n--- gates ---\n");
    if (stream.empty()) {
        std::printf("G1 read >= 40 GB/s          : not measured\n");
    } else {
        std::printf("G1 read >= 40 GB/s          : %7.2f GB/s  %s  (6t %.2f, 12t %.2f)\n",
                    best_read, best_read >= 40.0 ? "PASS" : "FAIL", best_read_6, best_read_12);
    }
    if (gemv.empty()) {
        std::printf("G1 4-query >= 250 GMAC/s    : not measured\n");
    } else {
        std::printf("G1 4-query >= 250 GMAC/s    : %7.2f GMAC/s  %s  (6t %.1f, 12t %.1f)\n",
                    best_4q, best_4q >= 250.0 ? "PASS" : "FAIL", best_4q_6, best_4q_12);
    }

    // ---- write outputs ----------------------------------------------------
    if (!make_dirs(opt.out_dir)) {
        std::fprintf(stderr, "cannot create %s\n", opt.out_dir.c_str());
        return 2;
    }

    const std::string json_path = opt.out_dir + "/results.json";
    const std::string csv_path  = opt.out_dir + "/results.csv";

    {
        Report r;
        r.j("{\n");
        r.j("  \"schema\": 1,\n");
        r.j("  \"task\": \"01-host-kernel / G1\",\n");
        r.j("  \"generated\": \"%s\",\n", timestamp().c_str());
        r.j("  \"engine_pin\": \"18e1fa823b8bd2ad9459ad382ae080566ff5c106\",\n");
        r.j("  \"build\": {\"config\": \"%s\", \"flags\": \"%s\", \"msvc\": \"%s\", \"ndebug\": %s, \"o2\": %s, \"arch\": \"AVX2\", \"quick\": %s},\n",
            TF_BUILD_TYPE, json_escape(TF_CXX_FLAGS).c_str(), tf::msvc_version().c_str(),
#ifdef NDEBUG
            "true",
#else
            "false",
#endif
            release ? "true" : "false", opt.quick ? "true" : "false");
        r.j("  \"machine\": {\"cpu\": \"Intel i7-5820K\", \"cores\": %d, \"logical\": %d, "
            "\"ram_gb\": %.1f, \"l3_mb\": 15, \"isa\": \"AVX2/FMA3, no AVX-512, no VNNI\", "
            "\"gpu_used\": false},\n",
            (int)tp.cores.size(), tp.nlps,
            (double)ms.ullTotalPhys / 1073741824.0);
        r.j("  \"state\": {\"idle_pct_before\": %.2f, \"idle_pct_min_during\": %.2f, \"top_cpu\": [", idle_before, idle_min);
        for (size_t i = 0; i < top.size(); ++i) {
            r.j("%s{\"name\": \"%s\", \"cpu_pct\": %.2f}", i ? ", " : "",
                json_escape(top[i].name).c_str(), top[i].cpu_pct);
        }
        r.j("], \"blockers\": \"%s\", \"clock_ghz_idle_mean\": %.3f, "
            "\"clock_ghz_boot\": %.3f, \"clock_ghz_hot\": %.3f, \"clock_ghz_tsc\": %.3f, "
            "\"priority\": \"HIGH_PRIORITY_CLASS, workers THREAD_PRIORITY_HIGHEST pinned one per LP\"},\n",
            json_escape(blockers).c_str(), clock_mean, clock_boot, clock_hot, tsc);

        r.j("  \"mac_definition\": \"one MAC = one (weight, activation) product accumulated; "
            "vpmaddwd is a reduction step, not 16 extra MACs\",\n");

        r.j("  \"stream\": {\"results\": [\n");
        for (size_t i = 0; i < stream.size(); ++i) {
            const auto& s = stream[i];
            r.j("    {\"kernel\": \"%s\", \"threads\": %d, \"bytes_moved\": %.0f, \"reps\": [",
                s.kernel, s.threads, s.bytes_moved);
            for (size_t k = 0; k < s.reps.size(); ++k) {
                r.j("%s%.3f", k ? ", " : "", s.reps[k].gbs);
            }
            r.j("], \"median_gbs\": %.3f}%s\n", s.median_gbs, i + 1 == stream.size() ? "" : ",");
        }
        r.j("  ]},\n");

        r.j("  \"int8\": {\"results\": [\n");
        for (size_t i = 0; i < int8.size(); ++i) {
            const auto& s = int8[i];
            r.j("    {\"variant\": \"%s\", \"threads\": %d, \"working_set_mib\": %.1f, \"reps_gmacs\": [",
                s.variant, s.threads, s.working_set_bytes / 1048576.0);
            for (size_t k = 0; k < s.reps_gmacs.size(); ++k) r.j("%s%.2f", k ? ", " : "", s.reps_gmacs[k]);
            r.j("], \"reps_gbs\": [");
            for (size_t k = 0; k < s.reps_gbs.size(); ++k) r.j("%s%.2f", k ? ", " : "", s.reps_gbs[k]);
            r.j("], \"median_gmacs\": %.2f, \"median_gbs\": %.2f, \"maddubs_per_cycle_per_thread\": %.2f}%s\n",
                s.median_gmacs, s.median_gbs, s.maddubs_per_cycle_core,
                i + 1 == int8.size() ? "" : ",");
        }
        r.j("  ]},\n");

        r.j("  \"gemv\": {\"shape\": {\"M\": 17408, \"K\": 5120, \"replicas\": %d}, "
            "\"native_row_bytes\": 1120, \"reorder_row_bytes\": 1360, "
            "\"notes\": \"%s\", \"results\": [\n",
            opt.quick ? 1 : 28, json_escape(layout_notes).c_str());
        for (size_t i = 0; i < gemv.size(); ++i) {
            const auto& s = gemv[i];
            r.j("    {\"kernel\": \"%s\", \"format\": \"%s\", \"nq\": %d, \"threads\": %d, "
                "\"bytes_per_row\": %.0f, \"macs\": %.0f, \"reps_s\": [",
                s.kernel, s.format, s.nq, s.threads, s.bytes_per_row, s.macs);
            for (size_t k = 0; k < s.reps_s.size(); ++k) r.j("%s%.6f", k ? ", " : "", s.reps_s[k]);
            r.j("], \"median_s\": %.6f, \"median_gmacs\": %.2f, \"median_gbs\": %.2f}%s\n",
                s.median_s, s.median_gmacs, s.median_gbs, i + 1 == gemv.size() ? "" : ",");
        }
        r.j("  ]},\n");

        r.j("  \"parity\": [\n");
        for (size_t i = 0; i < parity.size(); ++i) {
            const auto& p = parity[i];
            r.j("    {\"kernel\": \"%s\", \"nq\": %d, \"rows\": %d, \"max_abs\": %.6e, "
                "\"max_rel\": %.6e, \"finite\": %s, \"pass\": %s}%s\n",
                p.kernel, p.nq, p.nrows, p.max_abs, p.max_rel,
                p.finite ? "true" : "false", p.pass ? "true" : "false",
                i + 1 == parity.size() ? "" : ",");
        }
        r.j("  ],\n");

        r.j("  \"gates\": {\"read_40_gbs\": {\"measured_max\": %.2f, \"threads6\": %.2f, "
            "\"threads12\": %.2f, \"pass\": %s}, "
            "\"gemv_4q_250_gmacs\": {\"measured_max\": %.2f, \"kernel\": \"reorder2b_g128\", "
            "\"threads6\": %.2f, \"threads12\": %.2f, \"pass\": %s}}\n",
            best_read, best_read_6, best_read_12, best_read >= 40.0 ? "true" : "false",
            best_4q, best_4q_6, best_4q_12, best_4q >= 250.0 ? "true" : "false");
        r.j("}\n");

        FILE* f = std::fopen(json_path.c_str(), "wb");
        if (!f) { std::fprintf(stderr, "cannot write %s\n", json_path.c_str()); return 2; }
        std::fwrite(r.json.data(), 1, r.json.size(), f);
        std::fclose(f);
    }

    {
        FILE* f = std::fopen(csv_path.c_str(), "wb");
        if (!f) { std::fprintf(stderr, "cannot write %s\n", csv_path.c_str()); return 2; }
        std::fprintf(f, "bench,kernel,format,nq,threads,rep,seconds,gbs,gmac_per_s,bytes_per_row,status\n");
        for (const auto& s : stream) {
            for (size_t k = 0; k < s.reps.size(); ++k) {
                std::fprintf(f, "stream,%s,-,0,%d,%d,%.6f,%.3f,,,%s\n",
                             s.kernel, s.threads, (int)k + 1, s.reps[k].seconds, s.reps[k].gbs, "ok");
            }
        }
        for (const auto& s : int8) {
            for (size_t k = 0; k < s.reps_gmacs.size(); ++k) {
                std::fprintf(f, "int8,%s,-,0,%d,%d,,%.3f,%.2f,,%s\n",
                             s.variant, s.threads, (int)k + 1, s.reps_gbs[k], s.reps_gmacs[k], "ok");
            }
        }
        for (const auto& s : gemv) {
            const double rows = s.macs / ((double)5120.0 * (double)s.nq);
            for (size_t k = 0; k < s.reps_s.size(); ++k) {
                const double gbs = rows * s.bytes_per_row / s.reps_s[k] / 1e9;
                const double gmacs = s.macs / s.reps_s[k] / 1e9;
                std::fprintf(f, "gemv,%s,%s,%d,%d,%d,%.6f,%.3f,%.2f,%.0f,%s\n",
                             s.kernel, s.format, s.nq, s.threads, (int)k + 1, s.reps_s[k],
                             gbs, gmacs, s.bytes_per_row, "ok");
            }
        }
        for (const auto& p : parity) {
            std::fprintf(f, "parity,%s,-,%d,0,0,,,,%.6e,%s\n",
                         p.kernel, p.nq, p.max_rel, p.pass ? "pass" : "fail");
        }
        std::fclose(f);
    }

    std::printf("\nwrote %s\nwrote %s\n", json_path.c_str(), csv_path.c_str());
    return 0;
}
