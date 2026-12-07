// TritFabric — shared Xbyak scaffolding for the WP-1.3c trunk microkernels (bf16_jit.cpp,
// q4k_q6k_jit.cpp): Win64 frame (callee-saved GPRs + xmm6..15), stack arguments, prefetch hint
// selection and a 32-byte constant pool helper. Private to host/src/xbyak.
#pragma once

#include <cstddef>
#include <cstdint>

#if defined(__clang__)
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wshadow"
#endif
#include "xbyak/xbyak.h"
#if defined(__clang__)
#pragma clang diagnostic pop
#endif

namespace tritfabric::xjit::detail {

class JitBase : public Xbyak::CodeGenerator {
public:
    size_t loop_begin = 0, loop_end = 0;  // hot inner loop (for llvm-mca dumps)

protected:
    static constexpr int kXmmSave = 160;
    static constexpr int kFrame = 8 * 8 + kXmmSave + 8;  // 8 GPR pushes + xmm6..15 + align

    explicit JitBase(size_t max_size = 1 << 16) : Xbyak::CodeGenerator(max_size, Xbyak::DontSetProtectRWE) {}

    void prologue() {
        push(rbx);
        push(rbp);
        push(rsi);
        push(rdi);
        push(r12);
        push(r13);
        push(r14);
        push(r15);
        sub(rsp, kXmmSave + 8);
        for (int i = 0; i < 10; ++i) vmovdqu(ptr[rsp + 16 * i], Xbyak::Xmm(6 + i));
    }
    void epilogue() {
        vzeroupper();
        for (int i = 0; i < 10; ++i) vmovdqu(Xbyak::Xmm(6 + i), ptr[rsp + 16 * i]);
        add(rsp, kXmmSave + 8);
        pop(r15);
        pop(r14);
        pop(r13);
        pop(r12);
        pop(rdi);
        pop(rsi);
        pop(rbp);
        pop(rbx);
        ret();
    }
    // i-th integer argument (i >= 4 lives on the caller's stack above the shadow space);
    // valid right after prologue() (before any further rsp adjustment)
    Xbyak::Address stack_arg(int i) { return qword[rsp + kFrame + 8 + 8 * i]; }

    void prefetch(const Xbyak::Address& a, int hint) {
        switch (hint) {
            case 0: prefetcht0(a); break;
            case 1: prefetcht1(a); break;
            case 2: prefetcht2(a); break;
            default: prefetchnta(a); break;
        }
    }

    void bytes32(Xbyak::Label& l, const uint8_t (&b)[32]) {
        L(l);
        for (uint8_t v : b) db(v);
    }
    void dwords8(Xbyak::Label& l, const uint32_t (&d)[8]) {
        L(l);
        for (uint32_t v : d) dd(v);
    }
};

}  // namespace tritfabric::xjit::detail
