# ==============================================================================
# FINAL READY: STANDALONE ACCELERATOR OUT-OF-CONTEXT ROUTE + FUNCSIM EXPORT
# Generates routed DCP + post-route functional netlist for 100%-net-matched SAIF
# ==============================================================================

set_param general.maxThreads 8

read_verilog ./ssan_accelerator_top.v
synth_design -top ssan_accelerator_top -part xc7z020clg400-1 -mode out_of_context
create_clock -period 10.000 -name clk [get_ports clk]

opt_design
place_design
route_design

write_checkpoint -force ./standalone_routed.dcp
write_verilog -force -mode funcsim ./ssan_funcsim.v

report_utilization -file ./standalone_utilization.rpt
report_timing_summary -file ./standalone_timing.rpt

puts "\nDONE: Standalone OOC routed netlist and funcsim exported!"
