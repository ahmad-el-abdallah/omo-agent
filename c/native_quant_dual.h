#ifndef OMEGA_NATIVE_QUANT_DUAL_H
#define OMEGA_NATIVE_QUANT_DUAL_H

#include "tensor.h"

int omega_fp4_dual_matvec_ref(float *output_a, float *output_b,
                             const OmegaTensorView *weight_a,
                             const OmegaTensorView *weight_b,
                             const float *input);
int omega_fp8_dual_matvec_ref(float *output_a, float *output_b,
                             const OmegaTensorView *weight_a,
                             const OmegaTensorView *weight_b,
                             const float *input);

#endif
