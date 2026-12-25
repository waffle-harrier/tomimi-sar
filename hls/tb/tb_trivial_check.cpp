#include <iostream>
#include <ap_int.h>

void trivial_check(ap_int<16> a, ap_int<16> b, ap_int<16> *sum);

int main() {
    ap_int<16> sum = 0;
    trivial_check(12, 30, &sum);
    std::cout << "trivial_check(12, 30) = " << sum << std::endl;
    if (sum != 42) {
        std::cerr << "FAIL: expected 42" << std::endl;
        return 1;
    }
    std::cout << "PASS" << std::endl;
    return 0;
}
