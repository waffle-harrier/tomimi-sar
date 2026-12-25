set script_dir [file dirname [file normalize [info script]]]
set repo_root [file normalize "$script_dir/../.."]
if {![info exists ::env(RDA_VEC_ROOT)]} {
    set ::env(RDA_VEC_ROOT) "$repo_root/vectors"
}
file mkdir "$repo_root/hls/work"
file mkdir "$repo_root/hls/reports"
cd "$repo_root/hls/work"

set size_mode "S"
if {[info exists ::env(RDA_SIZE)]} {
    set size_mode $::env(RDA_SIZE)
}
set run_cosim 0
if {[info exists ::env(RDA_COSIM)]} {
    set run_cosim $::env(RDA_COSIM)
}
set run_csynth 1
if {[info exists ::env(RDA_CSYNTH)]} {
    set run_csynth $::env(RDA_CSYNTH)
}
set csim_opt 0
if {[info exists ::env(RDA_CSIM_OPT)]} {
    set csim_opt $::env(RDA_CSIM_OPT)
}

set cflags "-I$repo_root/hls/include -std=c++17"
if {$size_mode eq "S"} {
    set cflags "$cflags -DRDA_SIZE_S"
}

set proj_name "proj_k2_${size_mode}"
if {[info exists ::env(RDA_PROJ_NAME)]} {
    set proj_name $::env(RDA_PROJ_NAME)
}
open_project -reset $proj_name
set_top k2_azimuth_focus
add_files "$repo_root/hls/kernels/k2_azimuth_focus.cpp" -cflags $cflags
add_files -tb "$repo_root/hls/tb/tb_k2.cpp" -cflags $cflags
add_files -tb "$repo_root/hls/kernels/k1_range_compress.cpp" -cflags $cflags
add_files -tb "$repo_root/hls/kernels/k3_param_loader.cpp" -cflags $cflags
add_files -tb "$repo_root/hls/tb/k2_azimuth_focus_ref.cpp" -cflags $cflags
open_solution -reset "sol1"
set_part {xcku5p-ffvb676-2-e}
create_clock -period 3.333 -name default

if {$csim_opt == 1} {
    csim_design -O
} else {
    csim_design
}
if {$run_csynth == 1} {
    csynth_design
}
if {$run_cosim == 1} {
    cosim_design -O
}

set rpt_src "$repo_root/hls/work/$proj_name/sol1/syn/report/k2_azimuth_focus_csynth.rpt"
if {[file exists $rpt_src]} {
    file copy -force $rpt_src "$repo_root/hls/reports/k2_${size_mode}_csynth.rpt"
}
set cosim_src "$repo_root/hls/work/$proj_name/sol1/sim/report/k2_azimuth_focus_cosim.rpt"
if {[file exists $cosim_src]} {
    file copy -force $cosim_src "$repo_root/hls/reports/k2_${size_mode}_cosim.rpt"
}
exit
