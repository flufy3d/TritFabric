// TritFabric — WP-3.1a Win32 PCIe transport for the FPGA 1768 (tf_shell.sof) through the installed,
// signed Lab KMDF driver 1.1.0.0 (projects/02_pcie_pio/driver/pcie_bar.h): BAR0 READ32 / WRITE32
// and the pinned 4 MiB common-buffer pool (DMA_INFO / DMA_ALLOC / DMA_FREE). No kernel changes.
//
// The pool belongs to the handle that allocated it; the driver frees it on DMA_FREE or when the
// handle closes. Every hot-path doorbell is one IOCTL_PCIE_BAR_WRITE32 (measured 2.70 us); the
// completion is observed in pinned host RAM, never by an MMIO read.
#include "tritfabric/fpga_transport.hpp"

#include <windows.h>
#include <winioctl.h>

#include <cstdio>
#include <stdexcept>
#include <string>
#include <vector>

#if defined(TRITFABRIC_HAVE_PCIE_BAR_H)
#include <setupapi.h>
#include <initguid.h>

#include "pcie_bar.h"
#endif

namespace tritfabric::fpga {

namespace {
std::string last_error(const char* what) { return std::string(what) + " failed (GetLastError " + std::to_string(GetLastError()) + ")"; }
}  // namespace

Win32PcieTransport::Win32PcieTransport(const Win32Options& opt) : opt_(opt), handle_(INVALID_HANDLE_VALUE) {}

Win32PcieTransport::~Win32PcieTransport() { close(); }

bool Win32PcieTransport::is_open() const noexcept { return handle_ != INVALID_HANDLE_VALUE && handle_ != nullptr; }

#if defined(TRITFABRIC_HAVE_PCIE_BAR_H)

void Win32PcieTransport::open() {
    if (is_open()) return;
    const GUID iface = GUID_DEVINTERFACE_PCIE_BAR;
    HDEVINFO set = SetupDiGetClassDevsA(&iface, nullptr, nullptr, DIGCF_PRESENT | DIGCF_DEVICEINTERFACE);
    if (set == INVALID_HANDLE_VALUE) throw std::runtime_error(last_error("SetupDiGetClassDevsA(GUID_DEVINTERFACE_PCIE_BAR)"));
    SP_DEVICE_INTERFACE_DATA ifd{};
    ifd.cbSize = sizeof(ifd);
    HANDLE h = INVALID_HANDLE_VALUE;
    std::string path;
    for (DWORD i = 0; SetupDiEnumDeviceInterfaces(set, nullptr, &iface, i, &ifd); ++i) {
        DWORD need = 0;
        SetupDiGetDeviceInterfaceDetailA(set, &ifd, nullptr, 0, &need, nullptr);
        if (need == 0) continue;
        std::vector<uint8_t> buf(need);
        auto* detail = reinterpret_cast<SP_DEVICE_INTERFACE_DETAIL_DATA_A*>(buf.data());
        detail->cbSize = sizeof(*detail);
        if (!SetupDiGetDeviceInterfaceDetailA(set, &ifd, detail, need, nullptr, nullptr)) continue;
        h = CreateFileA(detail->DevicePath, GENERIC_READ | GENERIC_WRITE, FILE_SHARE_READ | FILE_SHARE_WRITE, nullptr,
                        OPEN_EXISTING, 0, nullptr);
        if (h != INVALID_HANDLE_VALUE) {
            path = detail->DevicePath;
            break;
        }
    }
    SetupDiDestroyDeviceInfoList(set);
    if (h == INVALID_HANDLE_VALUE) throw std::runtime_error("Win32PcieTransport: no GUID_DEVINTERFACE_PCIE_BAR device (Lab driver 1.1 not bound?)");
    handle_ = h;
    path_ = path;

    PCIE_BAR_INFO info{};
    DWORD got = 0;
    if (!DeviceIoControl(h, IOCTL_PCIE_BAR_GET_INFO, nullptr, 0, &info, sizeof(info), &got, nullptr)) {
        const std::string e = last_error("IOCTL_PCIE_BAR_GET_INFO");
        close();
        throw std::runtime_error("Win32PcieTransport: " + e);
    }
    bar_phys_ = info.BarPhysicalAddress;
    if (info.VendorId != kPcieVendorId || info.DeviceId != kPcieDeviceId || !info.Mapped || info.BarLength < reg::kBar0Bytes) {
        char msg[200];
        std::snprintf(msg, sizeof(msg), "Win32PcieTransport: device %04lX:%04lX BAR0 %lu B mapped=%lu (want 1172:E003, 64 KiB, ID match)",
                      info.VendorId, info.DeviceId, info.BarLength, info.Mapped);
        close();
        throw std::runtime_error(msg);
    }
    PCIE_DMA_INFO di{};
    if (!DeviceIoControl(h, IOCTL_PCIE_BAR_DMA_INFO, nullptr, 0, &di, sizeof(di), &got, nullptr) ||
        di.Version < PCIE_DMA_INFO_VERSION || di.ChunkBytes != kChunkBytes || !di.DmaEnabled || !(di.CommandRegister & 4u)) {
        close();
        throw std::runtime_error("Win32PcieTransport: driver 1.1 DMA interface unavailable (old driver, no 64-bit DMA enabler or bus master off)");
    }
    if (opt_.validate_contract) {
        const Bar0Check c = check_bar0_contract(*this);
        if (!c.ok) {
            close();
            throw std::runtime_error("Win32PcieTransport: BAR0 contract: " + c.error);
        }
    }
}

void Win32PcieTransport::close() noexcept {
    if (!is_open()) return;
    dma_free();
    CloseHandle(static_cast<HANDLE>(handle_));
    handle_ = INVALID_HANDLE_VALUE;
}

uint32_t Win32PcieTransport::read32(uint32_t offset) {
    PCIE_BAR_ACCESS req{offset, 0};
    DWORD got = 0;
    if (!DeviceIoControl(static_cast<HANDLE>(handle_), IOCTL_PCIE_BAR_READ32, &req, sizeof(req), &req, sizeof(req), &got, nullptr))
        throw std::runtime_error(last_error("IOCTL_PCIE_BAR_READ32"));
    return req.Value;
}

void Win32PcieTransport::write32(uint32_t offset, uint32_t value) {
    PCIE_BAR_ACCESS req{offset, value};
    DWORD got = 0;
    if (!DeviceIoControl(static_cast<HANDLE>(handle_), IOCTL_PCIE_BAR_WRITE32, &req, sizeof(req), &req, sizeof(req), &got, nullptr))
        throw std::runtime_error(last_error("IOCTL_PCIE_BAR_WRITE32"));
}

std::span<const DmaChunk> Win32PcieTransport::dma_alloc(uint32_t n_chunks) {
    if (!is_open()) throw std::logic_error("Win32PcieTransport::dma_alloc: not open");
    if (n_chunks < 1 || n_chunks > PCIE_DMA_MAX_CHUNKS) throw std::invalid_argument("Win32PcieTransport::dma_alloc: 1..64 chunks");
    dma_free();
    PCIE_DMA_ALLOC req{n_chunks};
    std::vector<uint8_t> rsp_buf(sizeof(PCIE_DMA_CHUNKS), 0);
    auto* rsp = reinterpret_cast<PCIE_DMA_CHUNKS*>(rsp_buf.data());
    DWORD got = 0;
    if (!DeviceIoControl(static_cast<HANDLE>(handle_), IOCTL_PCIE_BAR_DMA_ALLOC, &req, sizeof(req), rsp, sizeof(*rsp), &got, nullptr))
        throw std::runtime_error(last_error("IOCTL_PCIE_BAR_DMA_ALLOC"));
    if (rsp->Count != n_chunks || rsp->ChunkBytes != kChunkBytes) {
        DeviceIoControl(static_cast<HANDLE>(handle_), IOCTL_PCIE_BAR_DMA_FREE, nullptr, 0, nullptr, 0, &got, nullptr);
        throw std::runtime_error("Win32PcieTransport::dma_alloc: driver returned " + std::to_string(rsp->Count) + " chunks of " +
                                 std::to_string(rsp->ChunkBytes) + " B");
    }
    chunks_.resize(n_chunks);
    for (uint32_t i = 0; i < n_chunks; ++i) {
        chunks_[i].va = reinterpret_cast<uint8_t*>(static_cast<uintptr_t>(rsp->Chunk[i].UserAddress));
        chunks_[i].bus = rsp->Chunk[i].BusAddress;
    }
    return chunks_;
}

void Win32PcieTransport::dma_free() noexcept {
    if (chunks_.empty() || !is_open()) {
        chunks_.clear();
        return;
    }
    DWORD got = 0;
    DeviceIoControl(static_cast<HANDLE>(handle_), IOCTL_PCIE_BAR_DMA_FREE, nullptr, 0, nullptr, 0, &got, nullptr);
    chunks_.clear();
}

#else  // built without the Lab driver header: every call reports the missing dependency

void Win32PcieTransport::open() {
    throw std::runtime_error("Win32PcieTransport: built without MS-FPGA1768-Hardware-Lab pcie_bar.h (TRITFABRIC_LAB_DIR)");
}
void Win32PcieTransport::close() noexcept { handle_ = INVALID_HANDLE_VALUE; }
uint32_t Win32PcieTransport::read32(uint32_t) { throw std::runtime_error("Win32PcieTransport: not available"); }
void Win32PcieTransport::write32(uint32_t, uint32_t) { throw std::runtime_error("Win32PcieTransport: not available"); }
std::span<const DmaChunk> Win32PcieTransport::dma_alloc(uint32_t) { throw std::runtime_error("Win32PcieTransport: not available"); }
void Win32PcieTransport::dma_free() noexcept { chunks_.clear(); }

#endif

}  // namespace tritfabric::fpga
