open_checkpoint ./vivado_proj/vivado_proj.runs/impl_1/ssan_pynqz2_bd_wrapper_routed.dcp
report_timing -max_paths 200 -slack_lesser_than 0.5 -path_type summary -file ./near_fail_paths.rpt
close_design
