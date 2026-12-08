# tf_shell.sdc - timing constraints of the TritFabric flat shell (Quartus Prime Pro 25.1)
#
# Clocks, PERST#, LEDs and the temperature-sensor exceptions follow the shells proven on this
# card (MS-FPGA1768-Hardware-Lab projects/05_ddr4 ddr4.sdc, 07_dma dma.sdc, SRU sru_shell.sdc).
# The EMIF reference / user / PHY clocks, the IOPLL output (clk_core) and every PCIe hard-IP
# clock are created by the IP SDC files (the PCIe SDC calls derive_pll_clocks from clk_pcie1).

# board 100 MHz (AP20): power-on pulses, temperature sensor, LEDs, IOPLL reference
create_clock -name clk_100 -period 10.000 [get_ports clk_100]

# PCIe #1 reference clock (AN29/AN28). The hard-IP core clock is 2.5 x refclk; the lab host
# (ASUS X99-E) runs its reference at about 102.0 MHz (07_dma measured a 255.02 MHz core clock).
# Constrain the reference at 102.4 MHz so every derived clock is timed with margin, in particular
# coreclkout_hip (wys~CORE_CLK_OUT / pld_clk) at 256 MHz = 3.906 ns.
create_clock -name clk_pcie1 -period 9.765 [get_ports clk_pcie1]

# PERST# is an asynchronous input of the hard IP; LEDs are static indicators
set_false_path -from [get_ports pcie1_perstn]
set_false_path -to [get_ports {led[*]}]

derive_clock_uncertainty

# --------------------------------------------------------------------------------------------
# Clock-domain crossings. Every crossing between clk_100, the PCIe core clock, clk_core and the
# two EMIF user clocks goes through one of these structures (and nothing else):
#   shell (fpga/rtl/shell/tf_shell_prims.sv):
#     tfcdc_s0              first stage of tf_cdc_sync (single bits, Gray pointers / counters)
#     tfcdc_hold -> tfcdc_bdata   held word captured on a synchronized toggle (tf_cdc_word,
#                           tf_core_link descriptor hand-off); stable >= 2 destination cycles
#     tfaf_mem -> tfaf_rdata      async-FIFO MLAB read into the output register; a word is read
#                           only after its Gray write pointer passed a 2-flop synchronizer
#   matrix core (fpga/rtl/core/ddr_burst_streamer.sv, per channel g_ch[c].u_ch):
#     u_st / u_wg / u_rel|u_ack / u_rel|u_req  first tf_sync stages (start toggle, Gray written
#                           count, release-bus handshake)
#     u_rel|hold -> u_rel|b_data   release pointer snapshot (tf_cdc_bus)
#     u_core|cfg_* -> u_str        streamer configuration, quasi-static, captured in the channel
#                           clock on the synchronized start toggle
# Each pattern must match: an empty collection is reported as a critical warning.
# --------------------------------------------------------------------------------------------
proc tf_need {col what} {
    if {[get_collection_size $col] == 0} {
        catch {post_message -type critical_warning "tf_shell.sdc: CDC pattern '$what' matched nothing"}
    }
    return $col
}

set_false_path -to [tf_need [get_registers -nowarn {*tfcdc_s0[*]}] tfcdc_s0]
set_false_path -from [tf_need [get_registers -nowarn {*tfcdc_hold[*]}] tfcdc_hold] \
               -to   [tf_need [get_registers -nowarn {*tfcdc_bdata[*]}] tfcdc_bdata]
set_false_path -from [tf_need [get_keepers -nowarn {*tfaf_mem*}] tfaf_mem] \
               -to   [tf_need [get_registers -nowarn {*tfaf_rdata[*]}] tfaf_rdata]

set_false_path -to [tf_need [get_registers -nowarn {*u_core|u_str|*u_st|s[0]*}] u_st]
set_false_path -to [tf_need [get_registers -nowarn {*u_core|u_str|*u_wg|s[0]*}] u_wg]
set_false_path -to [tf_need [get_registers -nowarn {*u_core|u_str|*u_rel|u_ack|s[0]*}] u_ack]
set_false_path -to [tf_need [get_registers -nowarn {*u_core|u_str|*u_rel|u_req|s[0]*}] u_req]
set_false_path -from [tf_need [get_registers -nowarn {*u_core|u_str|*u_rel|hold[*]}] u_rel_hold] \
               -to   [tf_need [get_registers -nowarn {*u_core|u_str|*u_rel|b_data[*]}] u_rel_b_data]
set_false_path -from [tf_need [get_registers -nowarn {*u_core|cfg_*}] cfg] \
               -to   [tf_need [get_registers -nowarn {*u_core|u_str|*}] u_str]

# temperature sensor (internal ~1 MHz clock): sampled through two flops, code latched only after
# end-of-conversion has been stable for 128 cycles (same as 05_ddr4 / 07_dma / SRU)
set_false_path -to [get_registers -nowarn {ts_raw_m[*]}]
set_false_path -to [get_registers -nowarn {ts_eoc_sync[0]}]
