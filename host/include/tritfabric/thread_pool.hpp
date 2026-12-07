// TritFabric — low-latency spin-barrier thread pool for the i7-5820K.
//
// * The calling thread is worker 0; n_threads-1 OS threads are spawned.
// * Thread t is pinned to physical core t's first logical CPU for t < n_cores,
//   then to HT siblings — so any active count <= 6 uses distinct physical cores.
// * Dispatch publishes {generation, active} in one 64-bit atomic word; each
//   worker acknowledges completion in its own cache line (no shared RMW on the
//   join path). Workers spin with _mm_pause() for a configurable budget after
//   their last job, then sleep in WaitOnAddress, so an idle pool burns no CPU.
// * parallel_for() is allocation-free: the callable is type-erased through a
//   stack pointer + trampoline; the job descriptor lives inside the pool.
// * Partitioning is static and contiguous => deterministic per (n, active).
// * parallel_for() must be called from a single dispatcher thread at a time
//   (the thread that owns the pool), and is not re-entrant.
#pragma once

#include <atomic>
#include <cstdint>
#include <thread>
#include <type_traits>
#include <vector>

namespace tritfabric {

// Calibrated TSC frequency (ticks per microsecond), measured once per process.
double tsc_ticks_per_us();

struct ThreadPoolOptions {
    int  n_threads = 6;        // total including the caller
    int  spin_us = 2000;       // busy-wait budget after the last job before sleeping
    bool pin_threads = true;   // physical-core affinity (workers and caller)
};

class ThreadPool {
public:
    explicit ThreadPool(const ThreadPoolOptions& opt = {});
    ~ThreadPool();
    ThreadPool(const ThreadPool&) = delete;
    ThreadPool& operator=(const ThreadPool&) = delete;

    // Threads a default dispatch (active = 0) runs on; set_active() lowers it at run time (e.g. a
    // different decode / prefill thread count) without re-creating the pool. max_threads() is the
    // size the pool (and every per-thread buffer sized from it at construction) was built with.
    int n_threads() const { return n_active_; }
    int max_threads() const { return n_threads_; }
    void set_active(int n) { n_active_ = n <= 0 || n > n_threads_ ? n_threads_ : n; }
    int n_physical_cores() const { return n_cores_; }
    void set_spin_us(int us);

    // fn(begin, end, tid) is invoked on `active` threads (clamped to
    // [1, n_threads]) over a contiguous static split of [0, n_items).
    // Threads whose range is empty are still invoked (begin == end) so that
    // per-thread setup/reduction code can rely on tid coverage.
    template <class F>
    void parallel_for(int64_t n_items, F&& fn, int active = 0) {
        using Fn = std::remove_reference_t<F>;
        dispatch(n_items, active, const_cast<void*>(static_cast<const void*>(&fn)),
                 [](void* ctx, int64_t b, int64_t e, int tid) { (*static_cast<Fn*>(ctx))(b, e, tid); });
    }

    // Runs fn(tid, n_active) on every active thread.
    template <class F>
    void run(F&& fn, int active = 0) {
        const int a = clamp_active(active);
        parallel_for(a, [&fn, a](int64_t, int64_t, int tid) { fn(tid, a); }, a);
    }

    // Number of times a dispatch had to wake sleeping workers (diagnostics).
    uint64_t wake_count() const { return wakes_; }

private:
    using Trampoline = void (*)(void*, int64_t, int64_t, int);

    struct alignas(64) DoneSlot {
        std::atomic<uint32_t> gen{0};
    };

    static constexpr uint64_t kStopBit = 1ull << 63;

    int clamp_active(int active) const {
        return active <= 0 || active > n_active_ ? n_active_ : active;
    }
    void dispatch(int64_t n_items, int active, void* ctx, Trampoline call);
    void worker_main(int tid);
    uint64_t wait_for_change(uint64_t seen);
    void run_slice(int tid, int active);

    int n_threads_ = 1;
    int n_active_ = 1;
    int n_cores_ = 1;

    // Hot, read-mostly control word (gen | active << 32 | stop).
    alignas(64) std::atomic<uint64_t> ctrl_{0};
    alignas(64) std::atomic<int32_t> sleepers_{0};
    alignas(64) std::atomic<uint64_t> spin_ticks_{0};

    // Job descriptor: written by the dispatcher before publishing ctrl_.
    alignas(64) void* job_ctx_ = nullptr;
    Trampoline job_call_ = nullptr;
    int64_t job_n_ = 0;
    uint32_t gen_ = 0;  // dispatcher-private
    uint64_t wakes_ = 0;

    std::vector<DoneSlot> done_;
    std::vector<std::thread> threads_;
    std::vector<uint64_t> affinity_;  // packed (group << 8 | cpu) per tid; empty if unpinned
    bool caller_pinned_ = false;
    uint64_t caller_prev_mask_ = 0;
    uint16_t caller_prev_group_ = 0;
};

}  // namespace tritfabric
