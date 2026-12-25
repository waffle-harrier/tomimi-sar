#ifndef K3_PARAM_LOADER_HPP
#define K3_PARAM_LOADER_HPP

#include "rda_params.hpp"
#include <hls_stream.h>

void k3_param_loader(
    const float *fdc_in,
    const float *ka_in,
    const float *r0_in,
    hls::stream<range_param_t> &param_out
);

#endif // K3_PARAM_LOADER_HPP
