// TritFabric — static 64-byte-aligned arena for the forward pass.
//
// One VirtualAlloc at startup (optionally backed by 2 MiB large pages when the
// process holds SeLockMemoryPrivilege; silently falls back otherwise). During
// inference the forward pass only bump-allocates and reset()s — no malloc/new.
// Allocation order is deterministic, so the same graph always yields the same
// addresses (useful for oracle diffing and PGO stability).
#pragma once

#include <windows.h>

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <new>
#include <utility>

namespace tritfabric {

inline constexpr size_t kCacheLine = 64;

class Workspace {
public:
    Workspace() = default;

    // Reserves and commits `bytes` (rounded up to page / large-page size).
    // Throws std::bad_alloc if even the regular-page allocation fails.
    explicit Workspace(size_t bytes, bool try_large_pages = false) {
        if (bytes == 0) bytes = kCacheLine;
        if (try_large_pages) {
            const size_t lp = GetLargePageMinimum();
            if (lp != 0) {
                const size_t sz = round_up(bytes, lp);
                void* p = VirtualAlloc(nullptr, sz, MEM_RESERVE | MEM_COMMIT | MEM_LARGE_PAGES, PAGE_READWRITE);
                if (p) {
                    base_ = static_cast<uint8_t*>(p);
                    capacity_ = sz;
                    large_pages_ = true;
                    return;
                }
            }
        }
        SYSTEM_INFO si;
        GetSystemInfo(&si);
        const size_t sz = round_up(bytes, si.dwPageSize);
        void* p = VirtualAlloc(nullptr, sz, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
        if (!p) throw std::bad_alloc();
        base_ = static_cast<uint8_t*>(p);
        capacity_ = sz;
    }

    ~Workspace() { release(); }

    Workspace(const Workspace&) = delete;
    Workspace& operator=(const Workspace&) = delete;
    Workspace(Workspace&& o) noexcept { swap(o); }
    Workspace& operator=(Workspace&& o) noexcept {
        if (this != &o) {
            release();
            swap(o);
        }
        return *this;
    }

    // Bump allocation; `align` must be a power of two (>= 64 enforced).
    // Returns nullptr when the arena is exhausted.
    void* try_alloc_bytes(size_t bytes, size_t align = kCacheLine) noexcept {
        if (align < kCacheLine) align = kCacheLine;
        const size_t off = round_up(used_, align);
        if (off > capacity_ || bytes > capacity_ - off) return nullptr;
        used_ = off + bytes;
        if (used_ > high_water_) high_water_ = used_;
        return base_ + off;
    }

    // Exhaustion is a sizing bug in the static plan, not a runtime condition:
    // report and abort rather than return a pointer the caller must check.
    void* alloc_bytes(size_t bytes, size_t align = kCacheLine) noexcept {
        void* p = try_alloc_bytes(bytes, align);
        if (!p) {
            std::fprintf(stderr, "Workspace exhausted: need %zu B, used %zu / %zu B\n", bytes, used_, capacity_);
            std::abort();
        }
        return p;
    }

    template <class T>
    T* alloc(size_t n, size_t align = kCacheLine) noexcept {
        static_assert(alignof(T) <= 4096, "over-aligned type");
        return static_cast<T*>(alloc_bytes(n * sizeof(T), align < alignof(T) ? alignof(T) : align));
    }

    // Scoped sub-allocation: rewind to a previous mark.
    size_t mark() const noexcept { return used_; }
    void rewind(size_t m) noexcept { used_ = m <= used_ ? m : used_; }
    void reset() noexcept { used_ = 0; }

    // Touch every page so the forward pass never takes a first-touch fault.
    void prefault() noexcept {
        constexpr size_t kPage = 4096;
        for (size_t off = 0; off < capacity_; off += kPage) base_[off] = 0;
    }

    uint8_t* base() const noexcept { return base_; }
    size_t capacity() const noexcept { return capacity_; }
    size_t used() const noexcept { return used_; }
    size_t high_water() const noexcept { return high_water_; }
    bool large_pages() const noexcept { return large_pages_; }

private:
    static constexpr size_t round_up(size_t v, size_t a) noexcept { return (v + a - 1) & ~(a - 1); }

    void release() noexcept {
        if (base_) VirtualFree(base_, 0, MEM_RELEASE);
        base_ = nullptr;
        capacity_ = used_ = high_water_ = 0;
        large_pages_ = false;
    }
    void swap(Workspace& o) noexcept {
        std::swap(base_, o.base_);
        std::swap(capacity_, o.capacity_);
        std::swap(used_, o.used_);
        std::swap(high_water_, o.high_water_);
        std::swap(large_pages_, o.large_pages_);
    }

    uint8_t* base_ = nullptr;
    size_t capacity_ = 0;
    size_t used_ = 0;
    size_t high_water_ = 0;
    bool large_pages_ = false;
};

}  // namespace tritfabric
