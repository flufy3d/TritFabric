#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#include <winioctl.h>
#include <setupapi.h>
#include <initguid.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "pcie_bar.h"

namespace {

double qpc_freq_hz() {
    LARGE_INTEGER f{};
    QueryPerformanceFrequency(&f);
    return static_cast<double>(f.QuadPart);
}

int64_t qpc_now() {
    LARGE_INTEGER t{};
    QueryPerformanceCounter(&t);
    return t.QuadPart;
}

HANDLE open_fpga_bar(std::string& out_path) {
    const GUID iface = GUID_DEVINTERFACE_PCIE_BAR;
    HDEVINFO set = SetupDiGetClassDevsA(&iface, nullptr, nullptr,
                                        DIGCF_PRESENT | DIGCF_DEVICEINTERFACE);
    if (set == INVALID_HANDLE_VALUE) {
        std::fprintf(stderr, "SetupDiGetClassDevsA failed: %lu\n", GetLastError());
        return INVALID_HANDLE_VALUE;
    }

    SP_DEVICE_INTERFACE_DATA ifd{};
    ifd.cbSize = sizeof(ifd);
    HANDLE h = INVALID_HANDLE_VALUE;
    for (DWORD i = 0; SetupDiEnumDeviceInterfaces(set, nullptr, &iface, i, &ifd); ++i) {
        DWORD need = 0;
        SetupDiGetDeviceInterfaceDetailA(set, &ifd, nullptr, 0, &need, nullptr);
        if (need == 0) continue;
        std::vector<uint8_t> buf(need);
        auto* detail = reinterpret_cast<SP_DEVICE_INTERFACE_DETAIL_DATA_A*>(buf.data());
        detail->cbSize = sizeof(*detail);
        if (SetupDiGetDeviceInterfaceDetailA(set, &ifd, detail, need, nullptr, nullptr)) {
            h = CreateFileA(detail->DevicePath, GENERIC_READ | GENERIC_WRITE,
                            FILE_SHARE_READ | FILE_SHARE_WRITE, nullptr,
                            OPEN_EXISTING, 0, nullptr);
            if (h != INVALID_HANDLE_VALUE) {
                out_path = detail->DevicePath;
                break;
            }
        }
    }
    SetupDiDestroyDeviceInfoList(set);
    return h;
}

bool bar_read32(HANDLE h, ULONG offset, ULONG& val) {
    PCIE_BAR_ACCESS req{offset, 0};
    DWORD ret = 0;
    if (!DeviceIoControl(h, IOCTL_PCIE_BAR_READ32, &req, sizeof(req),
                         &req, sizeof(req), &ret, nullptr)) {
        return false;
    }
    val = req.Value;
    return true;
}

bool bar_write32(HANDLE h, ULONG offset, ULONG val) {
    PCIE_BAR_ACCESS req{offset, val};
    DWORD ret = 0;
    return DeviceIoControl(h, IOCTL_PCIE_BAR_WRITE32, &req, sizeof(req),
                           &req, sizeof(req), &ret, nullptr) != 0;
}

double decode_a10_temp_c(ULONG reg) {
    // Arria 10 Temperature Sensor IP: low 10 bits code, T(C) = (code * 693 / 1024) - 265?
    // Lab formula (cap_temp.c): let's match exact raw code & degC from lab:
    // code=467 -> 51.0 C, code=468 -> 51.7 C -> (code * 693.0 / 1024.0) - 265.0 = 51.03 C!
    const uint32_t code = reg & 0x3FFu;
    return (static_cast<double>(code) * 693.0 / 1024.0) - 265.0;
}

struct Stats {
    double med_us;
    double p95_us;
    double p99_us;
    double mean_us;
};

Stats compute_stats(std::vector<double>& samples) {
    std::sort(samples.begin(), samples.end());
    double sum = 0.0;
    for (double v : samples) sum += v;
    const size_t n = samples.size();
    return Stats{
        samples[n / 2],
        samples[(n * 95) / 100],
        samples[(n * 99) / 100],
        sum / static_cast<double>(n),
    };
}

}  // namespace

int main() {
    SetPriorityClass(GetCurrentProcess(), HIGH_PRIORITY_CLASS);

    std::string path;
    HANDLE h = open_fpga_bar(path);
    if (h == INVALID_HANDLE_VALUE) {
        std::fprintf(stderr, "Failed to open FPGA 1768 PCIe BAR0 device.\n");
        return 1;
    }

    PCIE_BAR_INFO info{};
    DWORD ret = 0;
    if (!DeviceIoControl(h, IOCTL_PCIE_BAR_GET_INFO, nullptr, 0,
                         &info, sizeof(info), &ret, nullptr)) {
        std::fprintf(stderr, "IOCTL_PCIE_BAR_GET_INFO failed: %lu\n", GetLastError());
        CloseHandle(h);
        return 2;
    }

    PCIE_DMA_INFO dinfo{};
    const bool has_dma_info = DeviceIoControl(h, IOCTL_PCIE_BAR_DMA_INFO, nullptr, 0,
                                              &dinfo, sizeof(dinfo), &ret, nullptr) != 0;

    ULONG shell_id = 0, caps = 0, id = 0, temp0 = 0, scratch_orig = 0;
    bar_read32(h, 0x00, shell_id);
    bar_read32(h, 0x04, caps);
    bar_read32(h, 0x40, id);
    bar_read32(h, 0x50, temp0);
    bar_read32(h, 0x10, scratch_orig);

    std::printf("=== FPGA 1768 Live WP-2.0 Probe ===\n");
    std::printf("Device : %s\n", path.c_str());
    std::printf("PCI ID : %04lX:%04lX  BAR0=0x%llX len=0x%lX mapped=%lu\n",
                info.VendorId, info.DeviceId,
                static_cast<unsigned long long>(info.BarPhysicalAddress),
                info.BarLength, info.Mapped);
    std::printf("Regs   : SHELL_ID=0x%08lX CAPS=0x%08lX ID=0x%08lX TEMP=0x%08lX (%.1f C)\n",
                shell_id, caps, id, temp0, decode_a10_temp_c(temp0));
    if (has_dma_info) {
        std::printf("Driver : DMA ver=0x%08lX enabled=%lu chunk=%lu B max_chunks=%lu cmd=0x%04lX\n",
                    dinfo.Version, dinfo.DmaEnabled, dinfo.ChunkBytes,
                    dinfo.MaxChunks, dinfo.CommandRegister);
    }

    const double freq = qpc_freq_hz();
    constexpr int REPS = 3;
    constexpr int ITERS = 10000;

    // 1. Measure IOCTL_PCIE_BAR_READ32 latency (3 reps x 10,000 iters)
    std::vector<double> r_meds, w_meds, rw_meds;
    for (int r = 0; r < REPS; ++r) {
        std::vector<double> samples(ITERS);
        ULONG v = 0;
        for (int i = 0; i < 500; ++i) bar_read32(h, 0x30, v);
        for (int i = 0; i < ITERS; ++i) {
            const int64_t t0 = qpc_now();
            bar_read32(h, 0x30, v);
            const int64_t t1 = qpc_now();
            samples[i] = static_cast<double>(t1 - t0) * 1e6 / freq;
        }
        const Stats st = compute_stats(samples);
        r_meds.push_back(st.med_us);
        std::printf("[READ32 rep %d]  med=%.3f us  p95=%.3f us  p99=%.3f us  mean=%.3f us\n",
                    r, st.med_us, st.p95_us, st.p99_us, st.mean_us);
    }

    // 2. Measure IOCTL_PCIE_BAR_WRITE32 latency on SCRATCH (0x10)
    for (int r = 0; r < REPS; ++r) {
        std::vector<double> samples(ITERS);
        for (int i = 0; i < 500; ++i) bar_write32(h, 0x10, static_cast<ULONG>(i));
        for (int i = 0; i < ITERS; ++i) {
            const int64_t t0 = qpc_now();
            bar_write32(h, 0x10, static_cast<ULONG>(0xA5000000u | i));
            const int64_t t1 = qpc_now();
            samples[i] = static_cast<double>(t1 - t0) * 1e6 / freq;
        }
        const Stats st = compute_stats(samples);
        w_meds.push_back(st.med_us);
        std::printf("[WRITE32 rep %d] med=%.3f us  p95=%.3f us  p99=%.3f us  mean=%.3f us\n",
                    r, st.med_us, st.p95_us, st.p99_us, st.mean_us);
    }

    // 3. Measure WRITE32 + READ32 doorbell-ack round-trip on SCRATCH (0x10)
    for (int r = 0; r < REPS; ++r) {
        std::vector<double> samples(ITERS);
        ULONG v = 0;
        for (int i = 0; i < ITERS; ++i) {
            const ULONG pat = static_cast<ULONG>(0x5A000000u | i);
            const int64_t t0 = qpc_now();
            bar_write32(h, 0x10, pat);
            bar_read32(h, 0x10, v);
            const int64_t t1 = qpc_now();
            if (v != pat) {
                std::fprintf(stderr, "SCRATCH mismatch: wrote 0x%08lX read 0x%08lX\n", pat, v);
                bar_write32(h, 0x10, scratch_orig);
                CloseHandle(h);
                return 3;
            }
            samples[i] = static_cast<double>(t1 - t0) * 1e6 / freq;
        }
        const Stats st = compute_stats(samples);
        rw_meds.push_back(st.med_us);
        std::printf("[WR+RD rep %d]   med=%.3f us  p95=%.3f us  p99=%.3f us  mean=%.3f us\n",
                    r, st.med_us, st.p95_us, st.p99_us, st.mean_us);
    }
    bar_write32(h, 0x10, scratch_orig);

    // 4. Live DMA common-buffer pool allocation check (4 x 4 MB = 16 MB)
    PCIE_DMA_ALLOC alloc_req{4};
    PCIE_DMA_CHUNKS chunks{};
    const int64_t da0 = qpc_now();
    const bool alloc_ok = DeviceIoControl(h, IOCTL_PCIE_BAR_DMA_ALLOC,
                                          &alloc_req, sizeof(alloc_req),
                                          &chunks, sizeof(chunks), &ret, nullptr) != 0;
    const int64_t da1 = qpc_now();
    if (!alloc_ok) {
        std::fprintf(stderr, "IOCTL_PCIE_BAR_DMA_ALLOC failed: %lu\n", GetLastError());
        CloseHandle(h);
        return 4;
    }
    std::printf("[DMA_ALLOC] allocated %lu chunks x %lu B in %.2f ms\n",
                chunks.Count, chunks.ChunkBytes,
                static_cast<double>(da1 - da0) * 1e3 / freq);
    for (ULONG i = 0; i < chunks.Count; ++i) {
        auto* p = reinterpret_cast<volatile uint64_t*>(chunks.Chunk[i].UserAddress);
        p[0] = 0xCAFEBABE00000000ULL | i;
        p[511] = 0xDEADBEEF00000000ULL | i;
        const bool ok = (p[0] == (0xCAFEBABE00000000ULL | i)) &&
                        (p[511] == (0xDEADBEEF00000000ULL | i));
        std::printf("  chunk[%lu] user=0x%llX bus=0x%llX (>4GB=%d) rw_ok=%d\n",
                    i,
                    static_cast<unsigned long long>(chunks.Chunk[i].UserAddress),
                    static_cast<unsigned long long>(chunks.Chunk[i].BusAddress),
                    chunks.Chunk[i].BusAddress >= (1ULL << 32) ? 1 : 0,
                    ok ? 1 : 0);
    }
    DeviceIoControl(h, IOCTL_PCIE_BAR_DMA_FREE, nullptr, 0, nullptr, 0, &ret, nullptr);
    std::printf("[DMA_FREE]  released cleanly.\n");

    // 5. 30-second live thermal trace (every 5 s)
    std::printf("[THERMAL] 30 s sample:");
    double tmin = 1e9, tmax = -1e9;
    for (int s = 0; s <= 6; ++s) {
        ULONG tr = 0;
        bar_read32(h, 0x50, tr);
        const double tc = decode_a10_temp_c(tr);
        tmin = std::min(tmin, tc);
        tmax = std::max(tmax, tc);
        std::printf(" %ds=%.1fC", s * 5, tc);
        std::fflush(stdout);
        if (s < 6) Sleep(5000);
    }
    std::printf("  (min=%.1fC max=%.1fC)\n", tmin, tmax);

    std::sort(r_meds.begin(), r_meds.end());
    std::sort(w_meds.begin(), w_meds.end());
    std::sort(rw_meds.begin(), rw_meds.end());
    std::printf("=== SUMMARY (3-rep medians) ===\n");
    std::printf("IOCTL READ32  : %.3f us\n", r_meds[1]);
    std::printf("IOCTL WRITE32 : %.3f us\n", w_meds[1]);
    std::printf("IOCTL WR+RD   : %.3f us\n", rw_meds[1]);
    std::printf("Thermal (30s) : %.1f - %.1f C\n", tmin, tmax);

    CloseHandle(h);
    return 0;
}
