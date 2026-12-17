#ifndef OMEGA_BACKEND_VULKAN_H
#define OMEGA_BACKEND_VULKAN_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Opaque persistent device copy of one resident quantized tensor,
 * mirroring backend_cuda.h. On Strix Halo the "upload" writes into
 * host-visible memory (vk_memtype.h) — same physical RAM the iGPU reads,
 * so there is no PCIe copy, unlike the discrete-CUDA path. */
typedef struct OmegaVkTensor OmegaVkTensor;

/* Bring up instance/device/queue/pipeline. Returns 1 on success.
 * spv_path points at the compiled qmatmul.spv. */
int  omega_vk_init(const char *spv_path);
void omega_vk_shutdown(void);
int  omega_vk_available(void);
void omega_vk_mem_info(size_t *used_bytes, size_t *tensor_count);
/* GLM-5.3 SwiGLU clamp for the fused gate_up kernel. 0 disables (GLM-5.2). */
void omega_vk_set_swiglu_limit(float limit);

/* VRAM pressure-proofing (both no-ops when the extension is absent):
 * alloc_priority sets the eviction-priority class of SUBSEQUENT weight uploads
 * (VK_EXT_memory_priority; scratches and the KV mirror pin themselves at 1.0) —
 * the engine brackets the bulk expert-tier fill at 0.4 so an oversubscribed heap
 * evicts cold experts, never the per-token attention working set.
 * mem_budget reports usage/budget of the device memory in GB (VK_EXT_memory_budget);
 * returns 0 if unavailable. */
int  omega_vk_mem_budget(double *used_gb, double *budget_gb);

/* Device memory books (docs/vulkan.md, "A partial chain"). Every device memory allocation
 * of the backend and of the chain is counted per device when it comes from device memory.
 * OMEGA_VK_DEVICE_CAP_MB=n (tests; n may be a fraction) limits the device to n MiB:
 * an allocation past it fails as out of device memory, and omega_vk_mem_budget (and
 * _budget2, omega_vk_free_bytes, omega_vk_device_local_bytes) report the cap and this
 * process's bytes, so a CPU device behaves like a small card.
 *   omega_vk_device_cap      the cap in bytes (0: none)
 *   omega_vk_device_used     bytes of device memory this process has allocated on the device
 *   omega_vk_free_bytes      free device memory now: the cap less what is held, else the
 *                           budget less its usage (VK_EXT_memory_budget), else the size of
 *                           the device memory less what is held
 *   omega_vk_block_bytes     the block size a memory pool of `def` bytes takes (smaller
 *                           under the cap, at most about 4096 blocks to fill it)
 *   omega_vk_mem_alloc/free  vkAllocateMemory / vkFreeMemory through the books (vk_chain.c):
 *                           info is a VkMemoryAllocateInfo *, memory a VkDeviceMemory *;
 *                           the result is a VkResult */
size_t omega_vk_device_cap(void);
size_t omega_vk_device_used(void);
size_t omega_vk_free_bytes(void);
size_t omega_vk_block_bytes(size_t def);
size_t omega_vk_block_bytes_dev(int dev, size_t def);   /* the same for device 0 or OMEGA_VK_DEV2's (1) */
int    omega_vk_mem_alloc(void *device, const void *info, void *memory);
void   omega_vk_mem_free(void *device, const void *memory);
/* OMEGA_VK_STAGED_FAULT (tests): whether a point is set, and how many times it was reached. */
int    omega_vk_fault_set(void);
unsigned long long omega_vk_fault_reached(void);

/* y[S,O] = (x[S,I] @ dequant(W[O,I])^T) * scale[O].
 * fmt matches QT in glm.c: 1=int8, 2=int4. (0=f32,3=int2 fall back to CPU.)
 * fmt 10 = plain f32 weights and 11 = bf16 weights (low half = even column): no
 * scales, pass NULL. Numbered apart from QT's 0 (f32), which keeps falling back.
 * First call uploads W+scales; later calls reuse the resident copy.
 * Returns 1 on success, 0 if unavailable / unsupported fmt. */
int  omega_vk_matmul(OmegaVkTensor **tensor,
                    float *y, const float *x,
                    const void *weights, const float *scales,
                    int fmt, int S, int I, int O, int gs);

/* Fused first half of the expert MLP in ONE dispatch (VK equivalent of
 * grouped_hidden_w4_dual): hidden[s,o] = silu(gate(x)) * up(x), reading x once for both
 * projections. D = input (hidden) dim, I = moe_inter. gate/up upload on first call.
 * Returns 0 if unavailable (no gate_up shader) / unsupported fmt so the caller falls back. */
int  omega_vk_gate_up(OmegaVkTensor **gate, OmegaVkTensor **up,
                     float *hidden, const float *x,
                     const void *gw, const float *gs,
                     const void *uw, const float *us,
                     int fmt, int S, int D, int I, int grp);

/* Full batched expert MLP for `count` experts in ONE submit, hidden staying on-device:
 * for each c, y_c = down_c(silu(gate_c(x_c)) * up_c(x_c)). x/y packed [sum(rows)*D];
 * experts are resident (gate/up: D->I, down: I->D). Mirrors omega_cuda_expert_group.
 * Returns 0 -> caller falls back to CPU. */
int  omega_vk_expert_group(OmegaVkTensor *const *gates, OmegaVkTensor *const *ups,
                          OmegaVkTensor *const *downs, const int *rows, int count,
                          float *y, const float *x);
/* Async form: _issue submits the group and returns immediately (one in flight max);
 * the caller computes its CPU share, then _take joins and reads back the packed y.
 * Both return 0 on failure (caller computes those experts on the CPU instead). */
int  omega_vk_expert_group_issue(OmegaVkTensor *const *gates, OmegaVkTensor *const *ups,
                                OmegaVkTensor *const *downs, const int *rows, int count,
                                const float *x);
int  omega_vk_expert_group_take(float *y);

/* Upload a resident tensor without computing (expert tier: gate/up/down uploaded once,
 * then driven by omega_vk_expert_group). Returns 0 on failure/unsupported fmt.
 * fmt 14 = f16 weights (low half = even column), no scales, like 10 and 11. */
int  omega_vk_tensor_ensure(OmegaVkTensor **tensor, const void *weights, const float *scales, int fmt, int I, int O, int grp);
/* The same tensor with its rows read where the host keeps them (VK_EXT_external_memory_host),
 * no device copy: for a device that shares the CPU's RAM, where a copy would hold the
 * matrix twice. weights must be aligned to omega_vk_import_alignment() and its allocation
 * (alloc_bytes) must cover the rows rounded up to that alignment; the rows must need no
 * padding (cpu row bytes a multiple of 4). The host memory must outlive the tensor
 * (omega_vk_tensor_free first). 0 = not possible here: the caller uploads a copy instead.
 * omega_vk_import_alignment() is 0 where imports are not possible (no extension, staged
 * uploads); omega_vk_imported_bytes() the rows read in place now. */
int    omega_vk_tensor_import(OmegaVkTensor **tensor, const void *weights, size_t alloc_bytes, const float *scales,
                             int fmt, int I, int O, int gs);
size_t omega_vk_import_alignment(void);
/* Host memory a shader reads in place (VK_EXT_external_memory_host, where
 * omega_vk_import_alignment() is not 0): the pages around [ptr, ptr + bytes) as a storage
 * buffer of the primary device (VkBuffer, VkDeviceMemory as void *), *off the byte
 * offset of ptr in it. 0 when the device refuses. The pages must stay mapped until
 * omega_vk_host_buffer_free (bytes: the buffer's, ptr's page-rounded range), after the
 * last submission that read them. */
int    omega_vk_host_buffer(const void *ptr, size_t bytes, void **buf, void **mem, size_t *off);
void   omega_vk_host_buffer_free(void *buf, void *mem, size_t bytes);
size_t omega_vk_imported_bytes(void);

/* SECOND DEVICE (OMEGA_VK_DEV2): a self-contained context on another Vulkan GPU that
 * hosts ONLY tier experts and runs ONLY the async expert-group path. devidx: -1 =
 * auto (best real GPU that is not device 0), >=0 = enumeration index (the same
 * physical device is allowed with a warning — pre-hardware test mode). Its group
 * may be in flight simultaneously with device 0's. Tensors remember their device
 * (omega_vk_tensor_dev); free/bytes work on either. */
int  omega_vk_init_dev2(const char *spv_path, int devidx);
int  omega_vk_dev2_available(void);
int  omega_vk_tensor_dev(const OmegaVkTensor *t);
int  omega_vk_mem_budget2(double *used_gb, double *budget_gb);
int  omega_vk_tensor_ensure2(OmegaVkTensor **tensor, const void *weights, const float *scales, int fmt, int I, int O, int grp);
int  omega_vk_expert_group_issue2(OmegaVkTensor *const *gates, OmegaVkTensor *const *ups,
                                 OmegaVkTensor *const *downs, const int *rows, int count,
                                 const float *x);
int  omega_vk_expert_group_take2(float *y);
/* MLA absorb attention core (decode). The KV latent/rope caches live in persistent
 * per-layer device buffers: _ensure allocates a layer's cache at max_rows (once; resize
 * via _reset); _grow gives it room for `need` rows, growing in powers of two up to
 * max_rows (1: it had them, 2: a new buffer, its rows to mirror again from 0, 0: no room
 * on the device); _row mirrors one host row (absolute position), _reset drops all layers.
 * The caller keeps a valid-watermark and re-mirrors rows after any invalidation.
 * absorb runs S causal query rows over cache rows [st0, T) in one submit:
 * q [S,H*(Q+R)] roped, kv_b [H*(Q+V), K] uploads once (fmt 1=int8/2=int4),
 * ctx out [S,H*V]. Returns 0 -> caller falls back to CPU. */
int  omega_vk_kv_ensure(int layer, int max_rows, int K, int Rd);
int  omega_vk_kv_grow(int layer, int need, int max_rows, int K, int Rd);
int  omega_vk_kv_row(int layer, int pos, const float *L, const float *R);
void omega_vk_kv_reset(void);
int  omega_vk_attention_absorb(OmegaVkTensor **kvb, const void *w, const float *sc, int fmt, int grp,
                              float *ctx, const float *q, int layer, int S, int H,
                              int Q, int R, int V, int K, int st0, int T, float scale);
/* Two resident matmuls sharing one input x in ONE submit (q_a + kv_a prologue pair).
 * Returns 0 -> caller falls back to single-matmul calls. */
/* q-prep chain: [q_a+kv_a pair] -> rmsnorm(q latent) -> q_b in ONE submit (needs
 * rmsnorm.spv next to the main shader; returns 0 without it -> 3-submit path).
 * lnw = the q-latent RMS-norm weights [Oqa], resident per layer after first call. */
int  omega_vk_attn_qprep(int layer,
                        OmegaVkTensor **qa,  const void *wqa,  const float *sqa,  int Oqa,
                        OmegaVkTensor **kva, const void *wkva, const float *skva, int Okva,
                        OmegaVkTensor **qb,  const void *wqb,  const float *sqb,  int Oqb,
                        int fmt, int grp, const float *lnw, float eps,
                        const float *x, int S, int I, float *q_out, float *kv_out,
                        float *lat_out /* normed q latent [S,Oqa], NULLable — DSA indexer input */);
int  omega_vk_matmul_pair(OmegaVkTensor **t1p, float *y1, const void *w1, const float *s1, int O1,
                         OmegaVkTensor **t2p, float *y2, const void *w2, const float *s2, int O2,
                         int fmt, const float *x, int S, int I, int grp);

/* Fused variant: absorb + resident o-projection ([Dout, H*V]) in one submit; ctx stays
 * on-device, only out [S,Dout] is read back. Falls back like absorb (returns 0). */
int  omega_vk_attention_absorb_project(OmegaVkTensor **kvb, const void *w, const float *sc, int fmt, int grp,
                              OmegaVkTensor **ot, const void *ow, const float *osc, int ofmt, int ogrp,
                              float *out, const float *q, int layer, int S, int H,
                              int Q, int R, int V, int K, int st0, int T, float scale, int Dout);

/* Frees the tensor and gives its device memory back to its pool (the next upload
 * reuses it). Safe from any thread; a free while async work is in flight on the
 * tensor's device takes effect when that work has been joined. */
void   omega_vk_tensor_free(OmegaVkTensor *t);
size_t omega_vk_tensor_bytes(const OmegaVkTensor *t);

/* ---- weight memory -----------------------------------------------------------
 * Resident tensors live in a few big device-memory blocks per pool, handed out by
 * an offset allocator (vk_alloc.h) that takes freed ranges back. Pool 0 holds every
 * engine's resident weights (what omega_vk_mem_info counts), pool 1 the routed-expert
 * tier's experts, pool 2 OMEGA_VK_DEV2's registry (omega_glm.c), pool 3 the tier's experts
 * on OMEGA_VK_DEV2's device. */
typedef struct {
    int blocks, live;                 /* device-memory blocks; ranges handed out */
    size_t total, used, free;         /* block bytes; in ranges; between them */
    size_t largest_free, peak_used;
    size_t limit;                     /* the pool's byte limit (0 = none) */
    size_t tensors, payload;          /* live tensors and their row + scale bytes */
    unsigned long long allocs, frees, refusals;   /* refusals: a block over the limit */
    double frag;                      /* 1 - largest free extent / free bytes */
} OmegaVkPoolStats;
void omega_vk_pool_stats(int pool, OmegaVkPoolStats *st);
/* The expert tier's budget: its pool never holds more block bytes than this. */
void omega_vk_tier_pool_limit(size_t bytes);
void omega_vk_tier_pool_limit_dev(int dev, size_t bytes);   /* dev 1: OMEGA_VK_DEV2's pool (3); dev 2: the host pool (5) */
/* The tier's host pool (pool 5): system RAM the primary device reads by address over PCIe,
 * for the experts its own memory has no room for, so the dense chain computes a layer's
 * routed experts in its frame with none on the host (vk_dmoe.h). A tensor in it is
 * omega_vk_tier_tensor_pad's with dev 2: the primary device's (its dev is 0), filled
 * through its mapping, never staged. 1 when the device can: a discrete card with
 * bufferDeviceAddress and a host-visible type in system RAM. */
int  omega_vk_tier_host_pool(void);
size_t omega_vk_tier_host_heap_room(void);   /* what the driver leaves in that pool's system-RAM heap (0: unknown) */
/* The tier's extra layers (an MTP head's experts, another size than the main ones'):
 * a pool of their own on the primary device (pool 4), its budget, and a tensor in it
 * (as omega_vk_tier_tensor). */
void omega_vk_tier_extra_pool_limit(size_t bytes);
int  omega_vk_tier_tensor_extra(OmegaVkTensor **t, int fmt, int I, int O, int gs,
                               uint8_t **rows, size_t *stride, float **scales);
/* A tensor in the tier's pool, to fill in place: O rows of omega_vk_tensor_row_bytes
 * at *stride apart (padding zeroed) and omega_vk_tensor_scale_count floats of scales
 * (fmt 10/11: one, set it to 1), then omega_vk_tensor_commit. Thread-safe. Returns 0
 * at the budget or when the device is out of memory. */
int    omega_vk_tier_tensor(OmegaVkTensor **t, int fmt, int I, int O, int gs,
                           uint8_t **rows, size_t *stride, float **scales);
/* Staged uploads (a discrete card without Resizable BAR, or OMEGA_VK_STAGED=1; see
 * docs/vulkan.md, "Memory placement without Resizable BAR"): the tier's tensors live in
 * device memory the host does not map, so the rows and scales omega_vk_tier_tensor hands
 * out are a host image, which this copies to the device (all n before it returns) and
 * frees. With mapped memory it does nothing. Thread-safe; the n tensors on one device.
 * 0 = the copy failed (the device is lost): free the tensors. */
int    omega_vk_tensor_commit(OmegaVkTensor *const *t, int n);
/* A tier tensor on device dev with the layout of src, a tensor of the host pool (a
 * promotion: the tier copies its host pool expert up). Staged uploads: empty, then
 * omega_vk_tensor_copy fills the n of them from their sources by the device's copy engine
 * (none of the bytes through the CPU); mapped memory: filled here, and the copy does
 * nothing. 0 = no room, no memory, or (the copy) the device is lost: free them. */
int    omega_vk_tier_tensor_like(int dev, OmegaVkTensor **t, const OmegaVkTensor *src, size_t pad_w, size_t pad_s);
int    omega_vk_tensor_copy(OmegaVkTensor *const *dst, OmegaVkTensor *const *src, int n);
/* 1 when omega_vk_tensor_copy also goes the other way, a staged device tensor of device 0 into a host
 * pool tensor of its layout (a partial host pool's promotions, OMEGA_VK_TIER_PROMOTE_PARTIAL): staged
 * uploads and no second device */
int    omega_vk_tier_copies_down(void);
/* omega_vk_tensor_copy into tier tensors with room for their sources (the streaming's slots,
 * omega_vk_tier_tensor_pad's): each takes its source's format and shape first, as
 * omega_vk_tensor_refill_as does; with mapped memory the CPU copies. All n before it
 * returns. 0 = a source not in the host pool, no room, or the copy failed. */
int    omega_vk_tensor_copy_as(OmegaVkTensor *const *dst, OmegaVkTensor *const *src, int n);
/* omega_vk_tensor_copy_as without a wait: with staged uploads the copies go at the head of
 * sub-batch half h's next submit (omega_vk_xb_sub_issue / _step), a barrier between them and
 * its dispatches, so the engine thread goes on and the bus runs beside the device's batch
 * before; mapped memory copies here. The dsts must not be read by a batch in flight.
 * omega_vk_xb_sub_copy_drop forgets the copies no submit took (a step that ended early). */
int    omega_vk_xb_sub_copy(int h, OmegaVkTensor *const *dst, OmegaVkTensor *const *src, int n);
void   omega_vk_xb_sub_copy_drop(void);
int    omega_vk_staged(void);   /* 1 = resident data goes to the device through staged uploads */
size_t omega_vk_tensor_row_bytes(int fmt, int I);
int omega_vk_block_elems(int fmt);   /* block formats (100 + ggml type, 200-203): elements per block; else 0 */
void *omega_vk_block_table_dev(int dev);   /* the VkBuffer their GEMVs read at binding 2 (blockdec_table.h), NULL without it */
uint64_t omega_vk_block_table_addr(int dev);   /* that table's device address (bufferDeviceAddress), 0 without one */
size_t omega_vk_block_table_bytes(int dev);   /* the bytes that table holds in the weight pool, 0 before the first block matrix */
int omega_vk_set_vq2_books(const int8_t *a, const int8_t *b);   /* fmt 203's codebooks (256 x 8 int8 each) */
/* What omega_vk_tensor_ensure(fmt, I, O, gs) adds to omega_vk_mem_info's bytes: the rows
 * at their padded stride and the scales (0 for a grouped format without a group size). */
size_t omega_vk_tensor_payload(int fmt, int I, int O, int gs);
/* An f32 matrix [O x I] on the device in 2 bytes a value when that holds it exactly: bf16
 * (fmt 11) when every float is a bf16 widened, as a bf16 checkpoint read into f32 gives;
 * f16 (fmt 14) when every float is one an f16 holds, as an f16 checkpoint gives; f32
 * (fmt 10) otherwise. omega_vk_f32_fmt is the format it takes, omega_vk_f32_payload its
 * bytes (fmt 10's without w). ensure_f32: an existing tensor is fine at any of the three;
 * dev2 = on the second device. matmul_f32: omega_vk_matmul for such a matrix, w NULL once
 * it is up. */
int    omega_vk_f32_fmt(const float *w, size_t n);
size_t omega_vk_f32_payload(const float *w, int I, int O);
int    omega_vk_tensor_ensure_f32(OmegaVkTensor **tensor, const float *w, int I, int O, int dev2);
int    omega_vk_matmul_f32(OmegaVkTensor **tensor, float *y, const float *x, const float *w, int S, int I, int O);
size_t omega_vk_buffer_alignment(void);   /* where a weight range may start (bytes) */
size_t omega_vk_tensor_scale_count(int fmt, int I, int O, int gs);

/* ---- async expert batch (the routed-expert tier) ------------------------------
 * One layer step of resident experts in one submit on the tier queue (a second
 * queue when the device has one, so the synchronous dense matmuls do not wait
 * behind it). Every expert: hidden = act(gate(x), up(x)), y = down(hidden), for
 * each of its rows. act: OMEGA_VK_ACT_SWIGLU (silu(g)*u, limit > 0 clamps the gate
 * from above and up to [-limit, limit]) or OMEGA_VK_ACT_SITU (a*tanh(g/a)*sigmoid(g) *
 * b*tanh(u/b)). One geometry per process: hidden D, intermediate I.
 * Threading: engine thread only, except where noted. */
#define OMEGA_VK_ACT_SWIGLU 0
#define OMEGA_VK_ACT_SITU   1
/* DeepSeek V4's expert, with the roundings its CPU kernel makes: gate and up rounded
 * to bf16, the clamped SwiGLU, times the row's route weight (omega_vk_xb_issue_w) and
 * rounded to bf16, then quantized to E4M3 and back with one power-of-two scale per
 * 128 inputs before down (expert_act_v4.spv beside the main shader). The rows given
 * are already E4M3-rounded by the caller, as the CPU kernel rounds x; down's output
 * comes back in f32 for the caller's own bf16 rounding. */
#define OMEGA_VK_ACT_SWIGLU_V4 2
typedef struct OmegaVkExpert OmegaVkExpert;
int  omega_vk_xb_init(int D, int I, int act, float limit, float a, float b);   /* again: same D, I, new act */
int  omega_vk_xb_ready(void);
int  omega_vk_xb_queue_shared(void);   /* 1 = the batch shares the main queue */
/* A resident expert from three tensors (gate/up [I x D] in one format, down [D x I]
 * in any): writes its descriptor sets once. NULL when the shapes do not match the
 * geometry. Not while a batch is in flight. */
OmegaVkExpert *omega_vk_xb_expert(OmegaVkTensor *gate, OmegaVkTensor *up, OmegaVkTensor *down);
/* Its sets and its three tensors. Not while a batch is in flight. */
void omega_vk_xb_expert_free(OmegaVkExpert *e);
/* Its entry in the expert table the dense chain reads (vk_chain.h, vkc_moe), the
 * OMEGA_VK_XB_ENTRY words of chain_moe.comp: [0..1] gate's rows by device address, [2..3]
 * its scales, [4..7] up's, [8..11] down's, [12..14] gate and up's fmt, row words and gs,
 * [15..17] down's, [18] 1, the rest 0 ([19] and [20]: an engine's scales outside the matrices,
 * which vk_dmoe.h writes in its copy of the table, chain_moe.comp's). 0 (nothing written) when the device cannot read
 * them by address: bufferDeviceAddress off, the second device, a tensor outside a pool. */
#define OMEGA_VK_XB_ENTRY 32
int omega_vk_xb_expert_entry(const OmegaVkExpert *e, uint32_t *entry);
/* The same entry for three tensors outside the tier (an MTP head's expert, say): 0 when the
 * device cannot read one of them by address. Valid while the tensors are. */
int omega_vk_tensor_xb_entry(const OmegaVkTensor *gate, const OmegaVkTensor *up, const OmegaVkTensor *down, uint32_t *entry);
/* The lanes chain_moe_gv.comp gives a row of n inputs in format fmt (1 int8, else 4-bit): a
 * power of two near n's 16-byte steps / 8, 1 to 32. The chain's decode experts (vk_chain.c)
 * and the tier's small experts (the expert batch) both take it from here: a row's partial
 * sums, and so its bits, depend on it. */
static inline int omega_vk_gv_lanes(int fmt, int n) {
    int steps = n / (fmt == 1 ? 16 : 32), l = 1;
    while (l < 32 && l * 2 * 8 <= steps) l *= 2;
    return l;
}
/* Submit and return: count experts, rows[c] activation rows each, the rows given as
 * sum(rows) pointers to D floats, expert by expert. 0 = nothing was submitted (the
 * caller computes those experts itself). One batch in flight at a time. */
int  omega_vk_xb_issue(OmegaVkExpert *const *ex, const int *rows, int count, const float *const *xrows);
/* The same with one weight per input row (same order as xrows, NULL = 1), which
 * OMEGA_VK_ACT_SWIGLU_V4 applies before down; the other activations ignore it. */
int  omega_vk_xb_issue_w(OmegaVkExpert *const *ex, const int *rows, int count, const float *const *xrows,
                        const float *wrows);
/* Wait for it: yrows[j] points at the D outputs of input row j (same order), valid
 * until the next issue; *device_ms is its device time when timestamps exist (else 0).
 * 0 = the batch failed (device lost): the caller computes those rows itself. */
int  omega_vk_xb_join(const float **yrows, double *device_ms);
typedef struct {
    unsigned long long batches, experts, rows, gemm_experts;
    unsigned long long grouped_batches;   /* batches that took the grouped GEMM (qmatmul_grp.comp) */
    unsigned long long gemv_batches;      /* batches that took the grouped GEMV (qmatmul_grp_gemv.comp) */
    unsigned long long chain_gemv_batches;   /* batches whose small experts took chain_moe_gv.comp */
    double device_ms;                 /* summed batch device time (timestamps) */
    int timestamps, queue_shared, gemm_rows;
    size_t scratch_bytes;
    unsigned long long sub_batches, sub_experts, sub_rows, sub_gemm;   /* omega_vk_xb_sub_* */
    double sub_ms;
    unsigned long long cooperative_matmuls; /* all projections, including sub-batches */
} OmegaVkXbStats;
void omega_vk_xb_stats(OmegaVkXbStats *st);
/* A big step's whole-step buffers on the primary device (the grouped GEMM): the step's
 * S token rows x[S*D] uploaded once; returns its S*K output rows (s*K + k, host-readable)
 * or NULL when the device cannot (the tier then packs and copies as before). Sub-batches
 * of the step go through omega_vk_xb_sub_issue_step (assign[j]: packed row j's s*K + k)
 * and land in those rows; omega_vk_xb_step_sum then adds a token's used rows in rank order
 * (w[i] * row i as an fma chain from 0) on the device and returns S*D rows, valid until
 * the next step. omega_vk_xb_step_end closes the step either way. */
float *omega_vk_xb_step_begin(int S, int K, const float *x);
int   omega_vk_xb_sub_issue_step(int h, OmegaVkExpert *const *ex, const int *rows, int count, const int *assign,
                                const float *wrows);   /* wrows: as omega_vk_xb_sub_issue's (a batch off the grouped route) */
const float *omega_vk_xb_step_sum(const float *w, const uint8_t *use, double *device_ms);
void  omega_vk_xb_step_end(void);
/* Sub-batches, for a prefill step too big for one batch (vk_tier.c's streaming): batch k
 * of a step goes to half k % 2 of the scratch, so two run at once and the host fills one
 * while the device computes the other. _reserve sizes each half for a batch of up to
 * `rows` rows over at most `experts` experts (not while any batch is in flight; it may
 * move the scratch). _issue submits one into half h and returns (0: nothing submitted);
 * _join waits for it and copies the D outputs of its row j to yout[j], same order as
 * xrows; *device_ms its device time when timestamps exist. The single batch above and
 * the sub-batches do not overlap: neither starts while the other is in flight. */
/* Largest sub-batch up to rows that can grow all five buffers within extra_budget
 * and half each heap's free budget; does not allocate. Zero means no row fits. */
int  omega_vk_xb_sub_fit(int rows, int experts, size_t extra_budget);
int  omega_vk_xb_sub_reserve(int rows, int experts);
int  omega_vk_xb_sub_issue(int h, OmegaVkExpert *const *ex, const int *rows, int count, const float *const *xrows,
                          const float *wrows);
int  omega_vk_xb_sub_join(int h, float *const *yout, double *device_ms);
int  omega_vk_xb_sub_busy(int h);
/* A tier tensor (omega_vk_tier_tensor) to fill again in place: rows and scales as
 * omega_vk_tier_tensor hands them out, then omega_vk_tensor_commit. 0 = no memory. Not
 * while a batch that reads it is in flight. */
int  omega_vk_tensor_refill(OmegaVkTensor *t, uint8_t **rows, size_t *stride, float **scales);
/* omega_vk_tensor_refill in another format, when the tensor's ranges hold it (one made by
 * omega_vk_tier_tensor_pad with room for it). 0 = no room or no memory. */
int  omega_vk_tensor_refill_as(OmegaVkTensor *t, int fmt, int I, int O, int gs,
                              uint8_t **rows, size_t *stride, float **scales);
/* omega_vk_tier_tensor_dev whose rows' range is at least pad_w bytes and the scales' at
 * least pad_s: a tier whose layers mix formats sizes every tensor of a role alike. */
int  omega_vk_tier_tensor_pad(int dev, OmegaVkTensor **t, int fmt, int I, int O, int gs, size_t pad_w, size_t pad_s,
                             uint8_t **rows, size_t *stride, float **scales);
/* The bytes a tensor's rows take on the device, and (scale_bytes) its scales'. */
size_t omega_vk_tensor_alloc_bytes(int fmt, int I, int O, int gs, size_t *scale_bytes);

/* ---- the batch on the second device (OMEGA_VK_DEV2) --------------------------------
 * The routed-expert tier can hold experts on a second device too (vk_tier.c). dev 0
 * is the device the calls above use, dev 1 OMEGA_VK_DEV2's: there the batch has its own
 * context (pipelines, scratch, the device's one queue), the GEMV and fp32 GEMM routes
 * and no cooperative-matrix one, and no sub-batches. A step can have a batch in flight
 * on each device at once. An expert belongs to the device of its tensors
 * (omega_vk_xb_expert); a batch takes experts of its device only.
 *   omega_vk_dev2_open_env  OMEGA_VK_DEV2=auto|<index>: the second device up (1), with the
 *                          shaders device 0 was opened with; 0 when unset or unusable
 *   omega_vk_dev_info       what the tier sizes itself by, for either device
 *   omega_vk_tier_tensor_dev  omega_vk_tier_tensor in that device's tier pool
 *   omega_vk_xb_*_dev       omega_vk_xb_init/_ready/_issue_w/_join/_stats on that device;
 *                          _busy_dev: a batch (or a sub-batch) in flight there */
typedef struct {
    const char *name;
    int integrated, shares_ram;       /* shares_ram: an integrated GPU or a CPU device */
    size_t local_bytes;               /* the largest device-local heap (the cap under OMEGA_VK_DEVICE_CAP_MB) */
    int has_budget;                   /* free_bytes is the cap or VK_EXT_memory_budget's */
    size_t free_bytes;                /* free now; else the heap less what this process holds */
    size_t buf_align;                 /* where a weight range starts */
} OmegaVkDevInfo;
int  omega_vk_dev2_open_env(void);
int  omega_vk_dev_info(int dev, OmegaVkDevInfo *out);
int  omega_vk_tier_tensor_dev(int dev, OmegaVkTensor **t, int fmt, int I, int O, int gs,
                             uint8_t **rows, size_t *stride, float **scales);
int  omega_vk_xb_init_dev(int dev, int D, int I, int act, float limit, float a, float b);
int  omega_vk_xb_ready_dev(int dev);
int  omega_vk_xb_issue_dev(int dev, OmegaVkExpert *const *ex, const int *rows, int count, const float *const *xrows,
                          const float *wrows);
int  omega_vk_xb_join_dev(int dev, const float **yrows, double *device_ms);
int  omega_vk_xb_busy_dev(int dev);
/* 1 if the selected device is an integrated GPU (shares physical memory with
 * the host), 0 otherwise or when no device is selected. */
int omega_vk_device_integrated(void);
/* 1 if the selected device is an integrated GPU with many active compute units
 * (OMEGA_VK_IGPU_MANY_CU, vk_igpu_threshold.h), 0 otherwise or when it reports none. */
int omega_vk_device_igpu_many_cu(void);
/* 1 for an integrated GPU or a CPU device (Lavapipe): device memory is host RAM. */
int omega_vk_device_shares_ram(void);
/* VK_KHR_shader_integer_dot_product on the primary device: 0 none, 1 supported, 2 with
 * the packed 4 x 8 signed dot accelerated (OMEGA_VK_IDOT=0 leaves the extension off). */
int omega_vk_idot(void);
/* Timeline semaphores on the primary device (the dense chain's hybrid steps). */
int omega_vk_timeline(void);
/* A tensor of the tier's host pool as the CPU reads it: its rows in system RAM (and its
 * scales, for a format that has them), the layout of its format; NULL for any other. */
const void *omega_vk_tensor_host_rows(const OmegaVkTensor *t, const void **scales);
/* An expert's three tensors (gate, up, down), for omega_vk_tensor_host_rows. */
void omega_vk_xb_expert_tensors(const OmegaVkExpert *e, OmegaVkTensor **g, OmegaVkTensor **u, OmegaVkTensor **d);
/* The tier pool on the primary device as vkt_give_back sees it: its block indices' bytes into
 * bytes[0 .. max) (0 for an index whose block was released; bytes NULL: only the count), the
 * number of indices; and the blocks of that pool an expert's tensors sit in (at most max). */
int  omega_vk_tier_pool_blocks(uint64_t *bytes, int max);
int  omega_vk_xb_expert_blocks(const OmegaVkExpert *e, int *blk, int max);
/* The size of the device memory in bytes (for a budget without VK_EXT_memory_budget). */
size_t omega_vk_device_local_bytes(void);
const char *omega_vk_device_name(void);

/* For engines: OMEGA_VULKAN=1 opens the device with the shaders found by
 * omega_vk_shader_path() and prints one line naming the engine and where its dense
 * matrices go (omega_vk_dense_decide below); 0 (and one line) when Vulkan is not asked
 * for or no device is usable, so the engine stays on the CPU. tier_on: the engine is
 * about to start the routed-expert tier (vk_tier.c); omega_vk_init_env(engine) is
 * omega_vk_init_env_tier(engine, 0). */
int omega_vk_init_env(const char *engine);
int omega_vk_init_env_tier(const char *engine, int tier_on);
/* Trunk-first placement (backend_vulkan.c, vk_window_decide): an engine whose dense
 * trunk is placed on the device before the mapped-weights window is asked. Call before
 * omega_vk_init — the window's ask is then deferred (the chain fit reads the device's
 * real free memory, not the hole a 9/10-of-the-heap probe leaves in the budget) — and
 * omega_vk_window_trunk_ask() once the trunk is placed, before the expert tier sizes
 * itself: the ask is the host-visible device-local heap less what the trunk took and
 * OMEGA_VK_FREE_RESERVE_GB (1 GiB), not 9/10 of the heap. An engine that never asks
 * keeps the order and the ask as before. */
void omega_vk_window_trunk_first(void);
void omega_vk_window_trunk_ask(void);
/* 1 when the trunk-first ask ran and kept the mapped path on this device: the tier runs
 * inside the window beside the trunk (vk_tier.c's host pool defaults off there). */
int  omega_vk_window_trunk_first_on(void);
/* "[VK] <engine>: OMEGA_VULKAN is not set: the Vulkan device stays unused", once a process
 * (omega_vk_init_env_tier says it; an engine that skips the call says it itself) */
void omega_vk_say_unused(const char *engine);
/* Where an engine's dense (resident, non-expert) matrices run, the one rule every
 * engine follows. OMEGA_VK_DENSE set and non-empty: 0 keeps them on the CPU, any other
 * number puts them on the device. Unset: the engine's default `def`, except that with
 * the routed-expert tier on (tier_on) a device that shares the CPU's RAM (an
 * integrated GPU, or a CPU device such as Lavapipe) keeps them on the CPU: there the
 * dense matmuls, one synchronous call each, cost more than the tier gains (measured
 * on a Radeon 780M, docs/vulkan.md). The decision is kept for omega_vk_dense(); with
 * an engine name it is printed as a [VK] line when it changes (NULL: silent). */
int omega_vk_dense_decide(const char *engine, int tier_on, int def);
int omega_vk_dense(void);   /* the last decision; 1 before any */
/* Whether the dense weights the device holds keep a host copy (docs/vulkan.md, "Dense
 * weights on the device only"). With the dense part on the device (dense_on_device: the
 * chain on, or the per-matrix path on), an engine in this mode uploads each resident
 * dense matrix once, drops its host copy, and reads it back from disk only when the CPU
 * needs it (a lost device, a step the device declines). OMEGA_VK_DENSE_HOST set and
 * non-empty: 0 device only, any other number keeps the host copies. Unset: device only
 * on an integrated GPU (its memory is the same RAM) and on a discrete GPU whose free
 * memory, less 1 GiB, holds dense_bytes; host copies kept on a CPU device (Lavapipe)
 * and when the dense part runs on the CPU. Printed as a [VK] line with an engine name;
 * with the dense part on the device, one more at exit: in the mode, what was dropped and
 * read back, and the resident set either way. Returns 1 for device only. */
int  omega_vk_dense_host_decide(const char *engine, int dense_on_device, size_t dense_bytes);
int  omega_vk_dense_device_only(void);          /* the last decision; 0 before any */
void omega_vk_dense_host_dropped(size_t bytes); /* a host copy given back after its upload */
void omega_vk_dense_host_reloaded(size_t bytes);/* a host copy read back from disk for the CPU */
/* One [VK] line once the engine has placed its dense matrices: how many are on the device
 * only, the RAM given back, and what stays on the host (kept: NULL or a short note). */
void omega_vk_dense_host_placed(const char *engine, const char *kept);
unsigned long long omega_vk_dense_host_dropped_bytes(void);
/* A partial chain (vk_chain.h, vkc_fit): only the first `on_device` of `layers` layers drop
 * their host copies; the placed and exit lines then say so (nothing changes when
 * on_device == layers, or before any call). Call it before omega_vk_dense_host_placed. The
 * bytes the engine passes omega_vk_dense_host_decide are those layers' only. */
void omega_vk_dense_host_layers(int on_device, int layers);
/* OMEGA_VK_SHADERS (the .spv or its directory), else shaders/ next to the binary, else
 * shaders/ in the working directory. buf holds the result when it is not a literal. */
const char *omega_vk_shader_path(char *buf, size_t n);
/* How many omega_vk_matmul calls ran on the device: a check that a path is really used. */
unsigned long long omega_vk_matmul_calls(void);

/* ---- the dense chain (vk_chain.h) ----------------------------------------------
 * Whether an engine runs its layers' dense chain on the device (OMEGA_VK_CHAIN): set,
 * 0 off, 2 prompts only, else on; unset, on for a discrete GPU, `igpu` (the engine's
 * measured choice) on an integrated GPU with the expert tier on, off otherwise. With an
 * engine name the decision is printed as a [VK] line. */
#define OMEGA_VK_CHAIN_OFF     0
#define OMEGA_VK_CHAIN_ON      1
#define OMEGA_VK_CHAIN_PREFILL 2   /* forwards of more than two rows only */
#define OMEGA_VK_CHAIN_UNMEASURED 3 /* as `igpu`: not measured on an integrated GPU, so off there */
int omega_vk_chain_decide(const char *engine, int tier_on, int igpu);
/* The device as the chain sees it: Vulkan handles as void * (VkInstance,
 * VkPhysicalDevice, VkDevice, VkQueue), the memory types the backend picked, the
 * shader directory's qmatmul.spv and the fp32 GEMM's tiles. 0 before omega_vk_init. */
typedef struct {
    void *instance, *phys, *device, *queue;
    uint32_t qfam, memtype_host, memtype_cached, memtype_dev;
    size_t ssbo_align, ssbo_range;
    const char *spv_path;
    int gemm_tiles, gemm_tile[4][6];      /* bm, bn, bk, tm, tn, pf */
    int gemm_min_s, gemm_min_so;
    int has_prio, integrated, shares_ram;
    int coop_sg;                          /* subgroup size the cooperative-matrix shaders run at; 0 = none */
    int pin_sg;                           /* the subgroup size every chain pipeline requires; 0 = the driver's */
    int bda;                              /* bufferDeviceAddress on: the chain reads the tier's experts by address */
} OmegaVkCore;
int  omega_vk_core(OmegaVkCore *out);
/* A resident tensor's buffers (VkBuffer as void *) and layout; 0 for a OMEGA_VK_DEV2 one. */
typedef struct { void *wbuf, *sbuf; int fmt, I, O, rowWords, gs; int wide; } OmegaVkTensorInfo;   /* wide: off the f16 cooperative-matrix GEMMs */
int  omega_vk_tensor_info(const OmegaVkTensor *t, OmegaVkTensorInfo *out);
/* The chain's fence wait failed: the device is lost, the backend stops. */
void omega_vk_mark_lost(void);
/* vkQueueSubmit(queue, 1, submit_info, fence) as the backend submits (a VkResult): the
 * staged uploader may share the main queue from its own thread. */
int  omega_vk_queue_submit(void *queue, const void *submit_info, void *fence);
/* The same for either device: d = 0 the primary (as the calls above), d = 1 OMEGA_VK_DEV2's,
 * whose context the chain opens for the layers it places there (vk_chain.c). The core of
 * device 1 carries the primary's shader path and GEMM tiles. omega_vk_tensor_info_dev
 * reports a tensor on either device and which (omega_vk_tensor_info: device 0's only). */
int    omega_vk_core_dev(int d, OmegaVkCore *out);
int    omega_vk_available_dev(int d);
void   omega_vk_mark_lost_dev(int d);
int    omega_vk_queue_submit_dev(int d, void *queue, const void *submit_info, void *fence);
int    omega_vk_tensor_info_dev(const OmegaVkTensor *t, OmegaVkTensorInfo *out, int *dev);
int    omega_vk_mem_budget_dev(int d, double *used_gb, double *budget_gb);
size_t omega_vk_device_used_dev(int d);
size_t omega_vk_device_local_bytes_dev(int d);
size_t omega_vk_free_bytes_dev(int d);
size_t omega_vk_buffer_alignment_dev(int d);
void   omega_vk_mem_info_dev(int d, size_t *used_bytes, size_t *tensor_count);   /* dense weights on device d */

#ifdef __cplusplus
}
#endif

#endif
