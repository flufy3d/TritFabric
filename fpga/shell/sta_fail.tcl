# sta_fail.tcl - timing-closure helper for the TritFabric shell (run after quartus_fit):
#   quartus_sta -t sta_fail.tcl [project] [revision] [depth]     (defaults tf_shell tf_shell 4)
# For every clock, collects the failing setup (slow corners) and hold (fast corners) endpoints
# (one worst path per endpoint, up to 50000 per clock) and groups them by the hierarchy of
# their source and destination registers (first <depth> instance levels). Writes
# logs/sta_fail.txt: per group the endpoint count, worst slack, worst data delay and logic
# levels, plus one example path (from / to) - the work list for the next RTL / SDC iteration.
set proj  [expr {[llength $quartus(args)] > 0 ? [lindex $quartus(args) 0] : "tf_shell"}]
set rev   [expr {[llength $quartus(args)] > 1 ? [lindex $quartus(args) 1] : $proj}]
set depth [expr {[llength $quartus(args)] > 2 ? [lindex $quartus(args) 2] : 4}]
project_open $proj -revision $rev
create_timing_netlist
read_sdc
update_timing_netlist

file mkdir logs
set fh [open "logs/sta_fail.txt" w]
proc out {s} { global fh; puts $fh $s; puts $s }

# instance prefix of a register name: drop the last component (the register itself)
proc hier {name depth} {
  set parts [split $name "|"]
  if {[llength $parts] > 1} { set parts [lrange $parts 0 end-1] }
  if {[llength $parts] > $depth} { set parts [lrange $parts 0 [expr {$depth - 1}]] }
  return [join $parts "|"]
}

foreach oc [get_available_operating_conditions] {
  set_operating_conditions $oc
  update_timing_netlist
  out "\n######## corner $oc"
  # setup is checked on the slow corners, hold on the fast ones (the limiting cases)
  set kinds [expr {[string match -nocase "*slow*" $oc] ? {setup} : {hold}}]
  foreach kind $kinds {
    foreach_in_collection c [get_clocks] {
      set cn [get_clock_info -name $c]
      set paths [get_timing_paths -$kind -to_clock $c -npaths 50000 -nworst 1 -less_than_slack 0.0]
      set n [get_collection_size $paths]
      if {$n == 0} { continue }
      array unset g
      foreach_in_collection p $paths {
        set from [get_node_info -name [get_path_info -from $p]]
        set to   [get_node_info -name [get_path_info -to $p]]
        set fclk ""
        set fc [get_path_info -from_clock $p]
        if {$fc ne ""} { set fclk [get_clock_info -name $fc] }
        set key "[hier $from $depth]  ->  [hier $to $depth]  ($fclk)"
        set s  [get_path_info -slack $p]
        set dd [get_path_info -data_delay $p]
        set ll [get_path_info -num_logic_levels $p]
        if {![info exists g($key)]} {
          set g($key) [list 1 $s $dd $ll $from $to]
        } else {
          lassign $g($key) k ws wd wl ef et
          incr k
          if {$s < $ws} { set ws $s; set ef $from; set et $to }
          if {$dd > $wd} { set wd $dd }
          if {$ll > $wl} { set wl $ll }
          set g($key) [list $k $ws $wd $wl $ef $et]
        }
      }
      out [format "\n=== %s %s: %d failing endpoints" $kind $cn $n]
      set rows {}
      foreach key [array names g] { lappend rows [concat [list $key] $g($key)] }
      foreach r [lsort -real -index 2 $rows] {
        lassign $r key k ws wd wl ef et
        out [format "%7.3f ns  %6d ep  delay %6.3f  levels %3d  %s" $ws $k $wd $wl $key]
        out [format "              e.g. %s\n                -> %s" $ef $et]
      }
    }
  }
}
close $fh
delete_timing_netlist
project_close
