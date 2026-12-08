# tf_shell_fit.sdc - fitter-only over-constraint of the TritFabric shell (Quartus Prime Pro 25.1)
#
# Listed in tf_shell.qsf after the IP_FILE assignments, so it is read after the IP SDC files that
# create these clocks (PCIe hard-IP core clock, EMIF user clocks, IOPLL output = clk_core).
# Only quartus_fit sees the extra setup uncertainty: the fitter places and routes these domains
# against tighter targets (the PCIe AVMM DMA soft logic and the shell executor share 3.906 ns with
# long hops on a 70 %-full device). Sign-off timing (quartus_sta) uses the real constraints of
# tf_shell.sdc and the IP SDC files unchanged.
if {[info exists ::TimeQuestInfo(nameofexecutable)] && $::TimeQuestInfo(nameofexecutable) eq "quartus_fit"} {
  foreach {pat ns} {
    {u_sys|pcie|wys~CORE_CLK_OUT}          0.300
    {u_sys|emif_top|emif_top_core_usr_clk} 0.200
    {u_sys|emif_bot|emif_bot_core_usr_clk} 0.200
    {u_sys|pll|pll|outclk0}                0.200
  } {
    set c [get_clocks -nowarn $pat]
    if {[get_collection_size $c] > 0} {
      set_clock_uncertainty -setup -add -to $c $ns
      post_message -type info "tf_shell_fit.sdc: fitter over-constraint +$ns ns setup on $pat"
    } else {
      post_message -type critical_warning "tf_shell_fit.sdc: clock $pat not found (read before the IP SDC files?)"
    }
  }
}
