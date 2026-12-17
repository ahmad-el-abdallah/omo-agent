#ifndef OMEGA_TENSOR_H
#define OMEGA_TENSOR_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Storage/execution formats understood by a model backend.  A view describes
 * bytes owned by a model or ExpertStore; it never owns or frees those bytes. */
typedef enum {
    OMEGA_TENSOR_F32 = 0,
    OMEGA_TENSOR_Q8_ROW,
    OMEGA_TENSOR_Q4_ROW,
    OMEGA_TENSOR_Q2_ROW,
    OMEGA_TENSOR_FP8_E4M3_BLOCK,
    OMEGA_TENSOR_FP4_NATIVE_BLOCK,
    OMEGA_TENSOR_INT8_BLOCK,
    OMEGA_TENSOR_INT4_BLOCK,
    OMEGA_TENSOR_GGML      /* GGML blocks; block_columns holds the actual stored type
                           * (ggml_quants.h GQ_*), including GQ_*_R16 for CPU
                           * interleaved rows. Never label repacked bytes with
                           * their original on-disk type. */
} OmegaTensorFormat;

typedef enum {
    OMEGA_SCALE_NONE = 0,
    OMEGA_SCALE_F32,
    OMEGA_SCALE_UE8M0
} OmegaScaleFormat;

typedef struct {
    OmegaTensorFormat format;
    OmegaScaleFormat scale_format;
    const void *data;
    const void *scales;
    size_t data_bytes;
    size_t scale_bytes;
    int64_t rows;
    int64_t columns;
    uint32_t block_rows;
    uint32_t block_columns;
    /* Optional backend-resident mirror of this weight (e.g. a Dsv4CudaTensor*).
     * NULL on the CPU-only paths; owned and freed by the backend tier, never by
     * the view. */
    void *gpu;
} OmegaTensorView;

#ifdef __cplusplus
}
#endif

#endif
