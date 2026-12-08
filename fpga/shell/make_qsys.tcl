# --------------------------------------------------------------------------
# make_qsys.tcl - Platform Designer system tf_shell_sys for the TritFabric flat shell
# (Microsoft 1768 / Arria 10 10AXF40AA, Quartus Prime Pro 25.1).
#
# Run from this directory (gen_qsys.ps1 does it):
#   qsys-script --script=make_qsys.tcl --quartus-project=tf_shell.qpf
#
# Source: E:\Projects\SRU\board\shell\make_qsys.tcl (which merged MS-FPGA1768-Hardware-Lab
# projects/05_ddr4 + projects/07_dma; both verified on this card). Kept verbatim:
#   - the PCIe hard IP configuration of 07_dma (Gen3 x8, 256-bit Avalon-MM with DMA, external
#     descriptor controller, max payload 256, 64-bit TXS, 1172:E003, 64-bit prefetchable BAR0)
#   - add_emif (all EMIF parameters of 05_ddr4: DDR4-2133, 72-bit, ECC off, calibrated on board)
#   - altera_temp_sense, export_all
# Changes from the SRU shell:
#   - no PR controller (flat bitstream), no 50 MHz clock, no core register window
#   - BAR0 0x0000-0x7FFF -> regs_br (TritFabric register file, PCIe core clock)
#     BAR0 0x8000-0xFFFF -> 32 KiB scratch RAM (PCIe core clock: no clock crossing)
#   - the IOPLL makes one clock, clk_core (CORE_MHZ, default 200.0) for tf_matrix_core
# --------------------------------------------------------------------------

package require -exact qsys 25.1

# matrix-core clock in MHz (gen_qsys.ps1 writes tf_shell_cfg.tcl from -CoreMHz)
set CORE_MHZ 200.0
if {[file exists tf_shell_cfg.tcl]} { source tf_shell_cfg.tcl }

create_system
set_project_property DEVICE_FAMILY "Arria 10"
set_project_property DEVICE 10AXF40AA

# board 100 MHz (AP20)
add_instance clk_100 clock_source
set_instance_parameter_value clk_100 clockFrequency 100000000
set_instance_parameter_value clk_100 clockFrequencyKnown true

# Arria 10 PCIe hard IP: Gen3 x8, 256-bit, Avalon-MM with DMA, external descriptor controller
add_instance pcie altera_pcie_a10_hip
set_instance_parameter_value pcie device_family "Arria 10"
set_instance_parameter_value pcie part_trait_device 10AXF40AA
set_instance_parameter_value pcie targeted_devkit_hwtcl "Arria 10 GX FPGA Development Kit"
set_instance_parameter_value pcie interface_type_hwtcl "Avalon-MM with DMA"
set_instance_parameter_value pcie select_design_example_hwtcl "DMA"
set_instance_parameter_value pcie internal_controller_hwtcl 0
set_instance_parameter_value pcie enable_example_design_qii_hwtcl 0
set_instance_parameter_value pcie enable_example_design_sim_hwtcl 0
set_instance_parameter_value pcie enable_example_design_synth_hwtcl 0
set_instance_parameter_value pcie enable_example_design_tb_hwtcl 0
set_instance_parameter_value pcie wrala_hwtcl 0
set_instance_parameter_value pcie vendor_id_hwtcl 4466
set_instance_parameter_value pcie device_id_hwtcl 57347
set_instance_parameter_value pcie class_code_hwtcl 16711680
set_instance_parameter_value pcie bar0_type_hwtcl "64-bit prefetchable memory"
set_instance_parameter_value pcie bar1_type_hwtcl "Disabled"
set_instance_parameter_value pcie bar2_type_hwtcl "Disabled"
set_instance_parameter_value pcie maximum_payload_size_hwtcl 256
set_instance_parameter_value pcie avmm_addr_width_hwtcl 64
set_instance_parameter_value pcie user_txs_addr_width_hwtcl 64
set_instance_parameter_value pcie rx_buffer_credit_alloc_hwtcl "Low"
set_instance_parameter_value pcie pcie_spec_version_hwtcl "3.0"

# on-die temperature sensor
add_instance temp altera_temp_sense

# IOPLL: outclk0 = clk_core
add_instance pll altera_iopll
set_instance_parameter_value pll gui_reference_clock_frequency 100.0
set_instance_parameter_value pll gui_number_of_clocks 1
set_instance_parameter_value pll gui_output_clock_frequency0 $CORE_MHZ
set_instance_parameter_value pll gui_use_locked true

# 32 KiB scratch RAM at BAR0 + 0x8000 (sizes BAR0 to 64 KiB; host self-test)
add_instance scratch_ram altera_avalon_onchip_memory2
set_instance_parameter_value scratch_ram dataWidth 32
set_instance_parameter_value scratch_ram memorySize 32768
set_instance_parameter_value scratch_ram initMemContent false
set_instance_parameter_value scratch_ram dualPort false
set_instance_parameter_value scratch_ram singleClockOperation false
set_instance_parameter_value scratch_ram writable true

# BAR0 bridge to the TritFabric register file (0x0000-0x7FFF, byte addresses)
add_instance regs_br altera_avalon_mm_bridge
set_instance_parameter_value regs_br DATA_WIDTH 32
set_instance_parameter_value regs_br SYMBOL_WIDTH 8
set_instance_parameter_value regs_br ADDRESS_WIDTH 15
set_instance_parameter_value regs_br ADDRESS_UNITS SYMBOLS
set_instance_parameter_value regs_br MAX_BURST_SIZE 1
set_instance_parameter_value regs_br MAX_PENDING_RESPONSES 4
set_instance_parameter_value regs_br PIPELINE_COMMAND 1
set_instance_parameter_value regs_br PIPELINE_RESPONSE 1
set_instance_parameter_value regs_br USE_RESPONSE 0

# PCIe core clock and application reset for the shell RTL
add_instance pcie_clk_br altera_clock_bridge
set_instance_parameter_value pcie_clk_br EXPLICIT_CLOCK_RATE 250000000
add_connection pcie.coreclkout_hip pcie_clk_br.in_clk
add_instance pcie_rst_br altera_reset_bridge
set_instance_parameter_value pcie_rst_br ACTIVE_LOW_RESET 1
set_instance_parameter_value pcie_rst_br SYNCHRONOUS_EDGES "deassert"
add_connection pcie.coreclkout_hip    pcie_rst_br.clk
add_connection pcie.app_nreset_status pcie_rst_br.in_reset

# clk_core for tf_matrix_core
add_instance clk_core_br altera_clock_bridge
set_instance_parameter_value clk_core_br EXPLICIT_CLOCK_RATE [expr {int($CORE_MHZ * 1000000.0 + 0.5)}]
add_connection pll.outclk0 clk_core_br.in_clk

# --------------------------------------------------------------------------
# Two DDR4 EMIFs. add_emif is copied verbatim from MS-FPGA1768-Hardware-Lab
# projects/05_ddr4/make_qsys.tcl (through the SRU shell): ECC off, 72-bit data port, both
# channels calibrated and full-capacity tested on this card (2026-11-19). Do not change values.
# --------------------------------------------------------------------------
proc add_emif {name} {
    add_instance $name altera_emif
    set p [list \
        PROTOCOL_ENUM                           PROTOCOL_DDR4 \
        PHY_DDR4_CONFIG_ENUM                    CONFIG_PHY_AND_HARD_CTRL \
        PHY_DDR4_MEM_CLK_FREQ_MHZ               1066.667 \
        PHY_DDR4_DEFAULT_REF_CLK_FREQ           false \
        PHY_DDR4_USER_REF_CLK_FREQ_MHZ          266.667 \
        PHY_DDR4_RATE_ENUM                      RATE_QUARTER \
        PHY_DDR4_IO_VOLTAGE                     1.2 \
        PHY_DDR4_DEFAULT_IO                     true \
        PHY_DDR4_USER_PING_PONG_EN              false \
        MEM_DDR4_FORMAT_ENUM                    MEM_FORMAT_DISCRETE \
        MEM_DDR4_DQ_WIDTH                       72 \
        MEM_DDR4_DQ_PER_DQS                     8 \
        MEM_DDR4_DISCRETE_CS_WIDTH              1 \
        MEM_DDR4_CK_WIDTH                       1 \
        MEM_DDR4_ROW_ADDR_WIDTH                 15 \
        MEM_DDR4_COL_ADDR_WIDTH                 10 \
        MEM_DDR4_BANK_ADDR_WIDTH                2 \
        MEM_DDR4_BANK_GROUP_WIDTH               1 \
        MEM_DDR4_DM_EN                          true \
        MEM_DDR4_READ_DBI                       true \
        MEM_DDR4_WRITE_DBI                      false \
        MEM_DDR4_ALERT_PAR_EN                   true \
        MEM_DDR4_ALERT_N_DQS_GROUP              0 \
        MEM_DDR4_DISCRETE_MIRROR_ADDRESSING_EN  false \
        MEM_DDR4_NUM_OF_DIMMS                   1 \
        MEM_DDR4_RANKS_PER_DIMM                 1 \
        MEM_DDR4_RTT_NOM_ENUM                   DDR4_RTT_NOM_RZQ_4 \
        MEM_DDR4_DRV_STR_ENUM                   DDR4_DRV_STR_RZQ_7 \
        MEM_DDR4_SPEEDBIN_ENUM                  DDR4_SPEEDBIN_2133 \
        MEM_DDR4_TCL                            15 \
        MEM_DDR4_WTCL                           12 \
        MEM_DDR4_TIS_PS                         60 \
        MEM_DDR4_TIS_AC_MV                      100 \
        MEM_DDR4_TIH_PS                         95 \
        MEM_DDR4_TIH_DC_MV                      75 \
        MEM_DDR4_TDQSQ_UI                       0.16 \
        MEM_DDR4_TQH_UI                         0.76 \
        MEM_DDR4_TDSS_CYC                       0.18 \
        MEM_DDR4_TDSH_CYC                       0.18 \
        MEM_DDR4_TRCD_NS                        14.06 \
        MEM_DDR4_TRP_NS                         14.06 \
        MEM_DDR4_TRAS_NS                        33.0 \
        MEM_DDR4_TWR_NS                         15.0 \
        MEM_DDR4_TRFC_NS                        260.0 \
        MEM_DDR4_TREFI_US                       7.8 \
        MEM_DDR4_TFAW_NS                        30.0 \
        MEM_DDR4_TRRD_S_CYC                     6 \
        MEM_DDR4_TRRD_L_CYC                     7 \
        MEM_DDR4_TCCD_S_CYC                     4 \
        MEM_DDR4_TCCD_L_CYC                     6 \
        PHY_DDR4_USER_AC_IO_STD_ENUM            IO_STD_SSTL_12 \
        PHY_DDR4_USER_AC_MODE_ENUM              OUT_OCT_40_CAL \
        PHY_DDR4_USER_CK_IO_STD_ENUM            IO_STD_SSTL_12 \
        PHY_DDR4_USER_CK_MODE_ENUM              OUT_OCT_40_CAL \
        PHY_DDR4_USER_DATA_IO_STD_ENUM          IO_STD_POD_12 \
        PHY_DDR4_USER_DATA_OUT_MODE_ENUM        OUT_OCT_34_CAL \
        PHY_DDR4_USER_DATA_IN_MODE_ENUM         IN_OCT_120_CAL \
        PHY_DDR4_USER_RZQ_IO_STD_ENUM           IO_STD_CMOS_12 \
        BOARD_DDR4_USE_DEFAULT_SLEW_RATES       true \
        BOARD_DDR4_USE_DEFAULT_ISI_VALUES       true \
        BOARD_DDR4_BRD_SKEW_WITHIN_DQS_NS       0.02 \
        BOARD_DDR4_PKG_BRD_SKEW_WITHIN_DQS_NS   0.02 \
        BOARD_DDR4_BRD_SKEW_WITHIN_AC_NS        0.02 \
        BOARD_DDR4_PKG_BRD_SKEW_WITHIN_AC_NS    0.02 \
        BOARD_DDR4_DQS_TO_CK_SKEW_NS            0.02 \
        BOARD_DDR4_SKEW_BETWEEN_DIMMS_NS        0.05 \
        BOARD_DDR4_SKEW_BETWEEN_DQS_NS          0.02 \
        BOARD_DDR4_AC_TO_CK_SKEW_NS             0.0 \
        BOARD_DDR4_MAX_CK_DELAY_NS              0.6 \
        BOARD_DDR4_MAX_DQS_DELAY_NS             0.6 \
        BOARD_DDR4_IS_SKEW_WITHIN_DQS_DESKEWED  true \
        BOARD_DDR4_IS_SKEW_WITHIN_AC_DESKEWED   false \
        CTRL_DDR4_ECC_EN                        false \
        CTRL_DDR4_ECC_AUTO_CORRECTION_EN        false \
        CTRL_DDR4_MMR_EN                        false \
        CTRL_DDR4_REORDER_EN                    true \
        CTRL_DDR4_STARVE_LIMIT                  10 \
        CTRL_DDR4_AUTO_PRECHARGE_EN             false \
        CTRL_DDR4_USER_REFRESH_EN               false \
        DIAG_DDR4_EXPORT_SEQ_AVALON_MASTER      false \
        DIAG_DDR4_CAL_FULL_CAL_ON_RESET         true \
    ]
    foreach {k v} $p {
        set_instance_parameter_value $name $k $v
    }
}
add_emif emif_top
add_emif emif_bot

# --------------------------------------------------------------------------
# BAR0 decode
# --------------------------------------------------------------------------
add_connection pcie.rxm_bar0 regs_br.s0
set_connection_parameter_value pcie.rxm_bar0/regs_br.s0 baseAddress 0x0000
add_connection pcie.rxm_bar0 scratch_ram.s1
set_connection_parameter_value pcie.rxm_bar0/scratch_ram.s1 baseAddress 0x8000

# --------------------------------------------------------------------------
# clocks and resets
# --------------------------------------------------------------------------
add_connection pcie.coreclkout_hip    regs_br.clk
add_connection pcie.app_nreset_status regs_br.reset
add_connection pcie.coreclkout_hip    scratch_ram.clk1
add_connection pcie.app_nreset_status scratch_ram.reset1
add_connection clk_100.clk            pll.refclk

# --------------------------------------------------------------------------
# exported interfaces
# --------------------------------------------------------------------------
add_interface clk_100 clock end
set_interface_property clk_100 EXPORT_OF clk_100.clk_in
add_interface reset reset end
set_interface_property reset EXPORT_OF clk_100.clk_in_reset

add_interface pcie_refclk clock end
set_interface_property pcie_refclk EXPORT_OF pcie.refclk
add_interface pcie_npor conduit end
set_interface_property pcie_npor EXPORT_OF pcie.npor
add_interface pcie_hip_serial conduit end
set_interface_property pcie_hip_serial EXPORT_OF pcie.hip_serial

add_interface pcie_coreclk clock start
set_interface_property pcie_coreclk EXPORT_OF pcie_clk_br.out_clk
add_interface pcie_app_nreset reset start
set_interface_property pcie_app_nreset EXPORT_OF pcie_rst_br.out_reset

foreach i {rd_ast_rx wr_ast_rx} {
    add_interface pcie_$i avalon_streaming end
    set_interface_property pcie_$i EXPORT_OF pcie.$i
}
foreach i {rd_ast_tx wr_ast_tx} {
    add_interface pcie_$i avalon_streaming start
    set_interface_property pcie_$i EXPORT_OF pcie.$i
}
foreach i {dma_rd_master dma_wr_master} {
    add_interface pcie_$i avalon start
    set_interface_property pcie_$i EXPORT_OF pcie.$i
}
add_interface pcie_txs avalon end
set_interface_property pcie_txs EXPORT_OF pcie.txs

foreach i [get_instance_interfaces temp] {
    add_interface temp_$i conduit end
    set_interface_property temp_$i EXPORT_OF temp.$i
}

add_interface pll_locked conduit end
set_interface_property pll_locked EXPORT_OF pll.locked
# driven by the shell top's power-on pulse (Quartus does not accept a constant)
add_interface pll_reset reset end
set_interface_property pll_reset EXPORT_OF pll.reset
add_interface clk_core clock start
set_interface_property clk_core EXPORT_OF clk_core_br.out_clk

add_interface regs_br_m0 avalon start
set_interface_property regs_br_m0 EXPORT_OF regs_br.m0

# EMIF: every interface except the clock / reset sinks is exported (export_all from 05_ddr4)
proc export_all {inst} {
    foreach i [get_instance_interfaces $inst] {
        set cls [get_instance_interface_property $inst $i CLASS_NAME]
        switch -glob -- $cls {
            clock_sink     { set t {clock end} }
            clock_source   { set t {clock start} }
            reset_sink     { set t {reset end} }
            reset_source   { set t {reset start} }
            avalon_slave   { set t {avalon end} }
            avalon_master  { set t {avalon start} }
            default        { set t {conduit end} }
        }
        # qsys-script runs Jacl (no {*} expansion)
        add_interface ${inst}_$i [lindex $t 0] [lindex $t 1]
        set_interface_property ${inst}_$i EXPORT_OF $inst.$i
    }
}
export_all emif_top
export_all emif_bot

save_system tf_shell_sys.qsys
