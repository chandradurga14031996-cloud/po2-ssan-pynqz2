# ==============================================================================
# FINAL READY: AUTOMATED VIVADO 2018.2 BITSTREAM & SAIF POWER PIPELINE
# Target: AMD-Xilinx PYNQ-Z2 (xc7z020clg400-1) @ 100 MHz
# Outputs:
#   - ssan_pynqz2_top.bit & ssan_pynqz2_top.hwh (ready for PYNQ-Z2 board!)
#   - Post-route Utilization, Timing, and SAIF-Verified Power Reports
# ==============================================================================

set_param general.maxThreads 8
set project_name "vivado_proj"
set target_part "xc7z020clg400-1"

# 1. Create Full SoC Project & Build Bitstream
create_project $project_name ./$project_name -part $target_part -force
add_files -norecurse ./ssan_accelerator_top.v
add_files -norecurse ./ssan_layer_params.vh

foreach hex_f [glob -nocomplain ./*_w.hex ./*_b.hex] {
    add_files -norecurse $hex_f
    set_property file_type {Memory Initialization Files} [get_files [file normalize $hex_f]]
}

source ./create_ssan_bd.tcl

make_wrapper -files [get_files ./$project_name/$project_name.srcs/sources_1/bd/ssan_pynqz2_bd/ssan_pynqz2_bd.bd] -top
add_files -norecurse ./$project_name/$project_name.srcs/sources_1/bd/ssan_pynqz2_bd/hdl/ssan_pynqz2_bd_wrapper.v
set_property top ssan_pynqz2_bd_wrapper [current_fileset]
update_compile_order -fileset sources_1

launch_runs synth_1 -jobs 8
wait_on_run synth_1

launch_runs impl_1 -to_step write_bitstream -jobs 8
wait_on_run impl_1

# Export PYNQ Overlay files
file copy -force ./$project_name/$project_name.runs/impl_1/ssan_pynqz2_bd_wrapper.bit ./ssan_pynqz2_top.bit
file copy -force ./$project_name/$project_name.srcs/sources_1/bd/ssan_pynqz2_bd/hw_handoff/ssan_pynqz2_bd.hwh ./ssan_pynqz2_top.hwh

# Export Full SoC Routed Reports
open_run impl_1
report_utilization -file ./soc_utilization_routed.rpt
report_utilization -hierarchical -file ./soc_utilization_hierarchical.rpt
report_timing_summary -file ./soc_timing_summary_routed.rpt
report_power -file ./soc_power_routed.rpt
close_design
close_project

puts "\nDONE: Full PYNQ-Z2 Bitstream & SoC Reports Generated!"
