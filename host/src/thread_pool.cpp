// TritFabric — spin-barrier thread pool. See thread_pool.hpp.
#include "tritfabric/thread_pool.hpp"

#include <windows.h>

#include <immintrin.h>
#include <intrin.h>

#include <algorithm>
#include <cstdio>

namespace tritfabric {

static_assert(std::atomic<uint64_t>::is_always_lock_free && sizeof(std::atomic<uint64_t>) == 8,
              "WaitOnAddress needs a plain 64-bit word");

double tsc_ticks_per_us() {
    static const double ticks = [] {
        LARGE_INTEGER f, q0, q1;
        QueryPerformanceFrequency(&f);
        QueryPerformanceCounter(&q0);
        const uint64_t t0 = __rdtsc();
        const LONGLONG target = q0.QuadPart + f.QuadPart / 50;  // ~20 ms
        do {
            QueryPerformanceCounter(&q1);
        } while (q1.QuadPart < target);
        const uint64_t t1 = __rdtsc();
        const double us = static_cast<double>(q1.QuadPart - q0.QuadPart) * 1e6 / static_cast<double>(f.QuadPart);
        return static_cast<double>(t1 - t0) / us;
    }();
    return ticks;
}

namespace {

struct CoreMask {
    WORD group;
    KAFFINITY mask;
};

std::vector<CoreMask> enumerate_physical_cores() {
    std::vector<CoreMask> cores;
    DWORD len = 0;
    GetLogicalProcessorInformationEx(RelationProcessorCore, nullptr, &len);
    if (len == 0) return cores;
    std::vector<uint8_t> buf(len);
    auto* base = reinterpret_cast<SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX*>(buf.data());
    if (!GetLogicalProcessorInformationEx(RelationProcessorCore, base, &len)) return cores;
    for (DWORD off = 0; off < len;) {
        auto* info = reinterpret_cast<SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX*>(buf.data() + off);
        if (info->Relationship == RelationProcessorCore && info->Processor.GroupCount >= 1)
            cores.push_back({info->Processor.GroupMask[0].Group, info->Processor.GroupMask[0].Mask});
        off += info->Size;
    }
    return cores;
}

int nth_set_bit(KAFFINITY m, int n) {
    for (int b = 0; b < 64; ++b)
        if ((m >> b) & 1) {
            if (n-- == 0) return b;
        }
    return -1;
}

void pin_current_thread(uint64_t packed, GROUP_AFFINITY* prev) {
    GROUP_AFFINITY ga{};
    ga.Group = static_cast<WORD>(packed >> 8);
    ga.Mask = KAFFINITY{1} << (packed & 0xff);
    SetThreadGroupAffinity(GetCurrentThread(), &ga, prev);
}

}  // namespace

ThreadPool::ThreadPool(const ThreadPoolOptions& opt) {
    n_threads_ = std::max(1, opt.n_threads);
    n_active_ = n_threads_;
    set_spin_us(opt.spin_us);

    const std::vector<CoreMask> cores = enumerate_physical_cores();
    n_cores_ = cores.empty() ? 1 : static_cast<int>(cores.size());

    if (opt.pin_threads && !cores.empty()) {
        affinity_.resize(static_cast<size_t>(n_threads_));
        for (int t = 0; t < n_threads_; ++t) {
            // Primaries first (one per physical core), then HT siblings.
            const CoreMask& cm = cores[static_cast<size_t>(t % n_cores_)];
            const int n_smt = std::max(1, static_cast<int>(__popcnt64(cm.mask)));
            const int bit = nth_set_bit(cm.mask, (t / n_cores_) % n_smt);
            affinity_[static_cast<size_t>(t)] = (static_cast<uint64_t>(cm.group) << 8) | static_cast<uint64_t>(bit);
        }
        GROUP_AFFINITY prev{};
        pin_current_thread(affinity_[0], &prev);
        caller_pinned_ = true;
        caller_prev_mask_ = prev.Mask;
        caller_prev_group_ = prev.Group;
    }

    done_ = std::vector<DoneSlot>(static_cast<size_t>(n_threads_));
    threads_.reserve(static_cast<size_t>(n_threads_ - 1));
    for (int t = 1; t < n_threads_; ++t) threads_.emplace_back([this, t] { worker_main(t); });
}

ThreadPool::~ThreadPool() {
    ctrl_.store(kStopBit, std::memory_order_seq_cst);
    WakeByAddressAll(&ctrl_);
    for (auto& th : threads_) th.join();
    if (caller_pinned_) {
        GROUP_AFFINITY ga{};
        ga.Group = caller_prev_group_;
        ga.Mask = static_cast<KAFFINITY>(caller_prev_mask_);
        SetThreadGroupAffinity(GetCurrentThread(), &ga, nullptr);
    }
}

void ThreadPool::set_spin_us(int us) {
    spin_ticks_.store(static_cast<uint64_t>(std::max(0, us) * tsc_ticks_per_us()), std::memory_order_relaxed);
}

void ThreadPool::run_slice(int tid, int active) {
    const int64_t n = job_n_;
    const int64_t q = n / active;
    const int64_t r = n % active;
    const int64_t begin = tid * q + std::min<int64_t>(tid, r);
    const int64_t end = begin + q + (tid < r ? 1 : 0);
    job_call_(job_ctx_, begin, end, tid);
}

void ThreadPool::dispatch(int64_t n_items, int active, void* ctx, Trampoline call) {
    active = clamp_active(active);
    if (n_items < 0) n_items = 0;
    job_ctx_ = ctx;
    job_call_ = call;
    job_n_ = n_items;
    if (active == 1) {
        call(ctx, 0, n_items, 0);
        return;
    }

    if (++gen_ == 0) gen_ = 1;  // done slots start at 0; never publish gen 0
    const uint64_t c = static_cast<uint64_t>(gen_) | (static_cast<uint64_t>(active) << 32);
    // seq_cst store + seq_cst load of sleepers_ form a Dekker pair with the
    // worker's sleepers_ increment + ctrl_ re-check: no lost wake-ups.
    ctrl_.store(c, std::memory_order_seq_cst);
    if (sleepers_.load(std::memory_order_seq_cst) > 0) {
        WakeByAddressAll(&ctrl_);
        ++wakes_;
    }

    run_slice(0, active);

    for (int t = 1; t < active; ++t)
        while (done_[static_cast<size_t>(t)].gen.load(std::memory_order_acquire) != gen_) _mm_pause();
}

uint64_t ThreadPool::wait_for_change(uint64_t seen) {
    const uint64_t budget = spin_ticks_.load(std::memory_order_relaxed);
    const uint64_t t0 = __rdtsc();
    for (;;) {
        for (int i = 0; i < 64; ++i) {
            const uint64_t c = ctrl_.load(std::memory_order_acquire);
            if (c != seen) return c;
            _mm_pause();
        }
        if (__rdtsc() - t0 > budget) break;
    }

    sleepers_.fetch_add(1, std::memory_order_seq_cst);
    uint64_t c;
    for (;;) {
        c = ctrl_.load(std::memory_order_seq_cst);
        if (c != seen) break;
        WaitOnAddress(&ctrl_, &seen, sizeof(seen), INFINITE);
    }
    sleepers_.fetch_sub(1, std::memory_order_seq_cst);
    return c;
}

void ThreadPool::worker_main(int tid) {
    if (!affinity_.empty()) pin_current_thread(affinity_[static_cast<size_t>(tid)], nullptr);
    uint64_t seen = 0;
    for (;;) {
        const uint64_t c = wait_for_change(seen);
        seen = c;
        if (c & kStopBit) return;
        const int active = static_cast<int>((c >> 32) & 0xffff);
        if (tid < active) {
            run_slice(tid, active);
            done_[static_cast<size_t>(tid)].gen.store(static_cast<uint32_t>(c), std::memory_order_release);
        }
    }
}

}  // namespace tritfabric
