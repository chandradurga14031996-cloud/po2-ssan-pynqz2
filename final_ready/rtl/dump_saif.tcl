open_saif ssan_switching_activity.saif
log_saif [get_objects -r /tb_ssan_saif/uut/*]
run all
close_saif
exit
