# sta_report.tcl - timing review of the TritFabric shell (run after quartus_fit):
#   quartus_sta -t sta_report.tcl [project] [revision]      (default tf_shell tf_shell)
# Writes logs/sta_review.txt: clocks, per-clock worst setup / hold / recovery / removal slack in
# every operating corner, Fmax summary, top-10 setup paths of the user clock domains,
# unconstrained paths, clock-transfer table, and the CDC exception counts of tf_shell.sdc.
set proj [expr {[llength $quartus(args)] > 0 ? [lindex $quartus(args) 0] : "tf_shell"}]
set rev  [expr {[llength $quartus(args)] > 1 ? [lindex $quartus(args) 1] : $proj}]
project_open $proj -revision $rev
create_timing_netlist
read_sdc
update_timing_netlist

file mkdir logs
set fh [open "logs/sta_review.txt" w]
proc out {s} { global fh; puts $fh $s; puts $s }

out "=== clocks"
foreach_in_collection c [get_clocks] {
  out [format "%-70s %8.3f ns" [get_clock_info -name $c] [get_clock_info -period $c]]
}

set corners [get_available_operating_conditions]
foreach oc $corners {
  set_operating_conditions $oc
  update_timing_netlist
  out "\n=== corner $oc"
  foreach kind {setup hold recovery removal} {
    set r [create_timing_summary -$kind -panel_name "tf $kind $oc"]
  }
  foreach_in_collection c [get_clocks] {
    set n [get_clock_info -name $c]
    foreach kind {setup hold} {
      set p [get_timing_paths -$kind -to_clock $c -npaths 1]
      foreach_in_collection q $p {
        out [format "%-6s %-70s slack %8.3f  from %s" $kind $n [get_path_info -slack $q] [get_node_info -name [get_path_info -from $q]]]
      }
    }
  }
}

set_operating_conditions [lindex $corners 0]
update_timing_netlist
out "\n=== Fmax"
report_clock_fmax_summary -panel_name "tf fmax" -file logs/sta_fmax.txt
set ff [open logs/sta_fmax.txt r]; out [read $ff]; close $ff

out "\n=== worst setup paths per user clock (slow corner)"
foreach pat {*CORE_CLK_OUT *pll|pll|outclk0 *emif_top_core_usr_clk *emif_bot_core_usr_clk clk_100} {
  set cl [get_clocks -nowarn $pat]
  if {[get_collection_size $cl] == 0} { out "(no clock $pat)"; continue }
  report_timing -setup -to_clock $cl -npaths 10 -detail summary -file logs/sta_tmp.txt -panel_name "tf top $pat"
  set ff [open logs/sta_tmp.txt r]; out [read $ff]; close $ff
}

out "\n=== unconstrained paths"
report_ucp -summary -file logs/sta_tmp.txt -panel_name "tf ucp"
set ff [open logs/sta_tmp.txt r]; out [read $ff]; close $ff

out "\n=== clock transfers"
report_clock_transfers -file logs/sta_tmp.txt -panel_name "tf xfers"
set ff [open logs/sta_tmp.txt r]; out [read $ff]; close $ff

out "\n=== CDC exception collections (tf_shell.sdc)"
foreach {pat} {*tfcdc_s0[*] *tfcdc_hold[*] *tfcdc_bdata[*] *tfaf_rdata[*] *u_core|u_str|*u_st|s[0]* *u_core|u_str|*u_wg|s[0]* *u_core|u_str|*u_rel|u_ack|s[0]* *u_core|u_str|*u_rel|u_req|s[0]* *u_core|u_str|*u_rel|hold[*] *u_core|u_str|*u_rel|b_data[*] *u_core|cfg_*} {
  out [format "%-45s %6d registers" $pat [get_collection_size [get_registers -nowarn $pat]]]
}
out [format "%-45s %6d keepers" "*tfaf_mem*" [get_collection_size [get_keepers -nowarn {*tfaf_mem*}]]]
close $fh
delete_timing_netlist
project_close
