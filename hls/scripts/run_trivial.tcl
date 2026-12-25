set script_dir [file dirname [file normalize [info script]]]
set repo_root [file normalize "$script_dir/../.."]
file mkdir "$repo_root/hls/work"
cd "$repo_root/hls/work"

open_project -reset proj_trivial
set_top trivial_check
add_files "$repo_root/hls/kernels/trivial_check.cpp"
add_files -tb "$repo_root/hls/tb/tb_trivial_check.cpp"
open_solution -reset "sol1"
set_part {xcku5p-ffvb676-2-e}
create_clock -period 3.333 -name default
csim_design
exit
