#include "k3_param_loader.hpp"

void k3_param_loader(
    const float *fdc_in,
    const float *ka_in,
    const float *r0_in,
    hls::stream<range_param_t> &param_out
) {
#pragma HLS INTERFACE m_axi port=fdc_in offset=slave bundle=gmem_p depth=N_RANGE max_read_burst_length=64
#pragma HLS INTERFACE m_axi port=ka_in offset=slave bundle=gmem_p depth=N_RANGE max_read_burst_length=64
#pragma HLS INTERFACE m_axi port=r0_in offset=slave bundle=gmem_p depth=N_RANGE max_read_burst_length=64
#pragma HLS INTERFACE axis port=param_out
#pragma HLS INTERFACE s_axilite port=fdc_in
#pragma HLS INTERFACE s_axilite port=ka_in
#pragma HLS INTERFACE s_axilite port=r0_in
#pragma HLS INTERFACE s_axilite port=return

LOAD_PARAMS_LOOP:
    for (int r = 0; r < N_RANGE; ++r) {
#pragma HLS PIPELINE II=1
        range_param_t pkt;
        pkt.f_dc = fdc_in[r];
        pkt.ka = ka_in[r];
        pkt.r0 = r0_in[r];
        param_out.write(pkt);
    }
}
