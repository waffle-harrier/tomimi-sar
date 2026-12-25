#include <ap_int.h>

void trivial_check(ap_int<16> a, ap_int<16> b, ap_int<16> *sum) {
#pragma HLS INTERFACE s_axilite port=a
#pragma HLS INTERFACE s_axilite port=b
#pragma HLS INTERFACE s_axilite port=sum
#pragma HLS INTERFACE s_axilite port=return
    *sum = a + b;
}
