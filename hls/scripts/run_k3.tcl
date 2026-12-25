set script_dir [file dirname [file normalize [info script]]]
set repo_root [file normalize "$script_dir/../.."]
if {![info exists ::env(RDA_VEC_ROOT)]} {
    set ::env(RDA_VEC_ROOT) "$repo_root/vectors"
}
file mkdir "$repo_root/hls/work"
file mkdir "$repo_root/hls/reports"
cd "$repo_root/hls/work"

set cflags "-I$repo_root/hls/include -std=c++17 -DRDA_SIZE_S"

open_project -reset proj_k3_S
set_top k3_param_loader
add_files "$repo_root/hls/kernels/k3_param_loader.cpp" -cflags $cflags
add_files -tb "$repo_root/hls/tb/tb_k3.cpp" -cflags $cflags
open_solution -reset "sol1"
set_part {xcku5p-ffvb676-2-e}
create_clock -period 3.333 -name default

csim_design
csynth_design
cosim_design -O

set rpt_src "$repo_root/hls/work/proj_k3_S/sol1/syn/report/k3_param_loader_csynth.rpt"
if {[file exists $rpt_src]} {
    file copy -force $rpt_src "$repo_root/hls/reports/k3_S_csynth.rpt"
}
set cosim_src "$repo_root/hls/work/proj_k3_S/sol1/sim/report/k3_param_loader_cosim.rpt"
if {[file exists $cosim_src]} {
    file copy -force $cosim_src "$repo_root/hls/reports/k3_S_cosim.rpt"
}
exit
