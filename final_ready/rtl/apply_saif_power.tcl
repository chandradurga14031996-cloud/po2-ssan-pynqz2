open_checkpoint ./standalone_routed.dcp
read_saif ./ssan_switching_activity.saif -strip_path tb_ssan_saif/uut
report_power -file ./standalone_saif_power.rpt
close_design
puts "\nDONE: Standalone post-route SAIF power report generated!"
