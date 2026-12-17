#ifndef OMEGA_SEGMENT_ADAPTERS_H
#define OMEGA_SEGMENT_ADAPTERS_H

/*
 * Explicit registration entry points for Omega Agent's built-in model adapters.
 *
 * Each engine owns its implementation and is normally linked as a separate
 * executable/object.  A Segment consumer links the engines it wants and calls
 * the matching functions before the first adapter lookup.  The ordinary
 * Omega Agent CLI/server paths do not call these functions, so adding an adapter
 * cannot change standalone inference or initialization order.
 */

#ifdef __cplusplus
extern "C" {
#endif

int omega_glm_segment_adapter_register(void);
int omega_glm53_segment_adapter_register(void);
int omega_inkling_segment_adapter_register(void);
int omega_kimi_segment_adapter_register(void);
int omega_olmoe_segment_adapter_register(void);
int omega_qwen36_segment_adapter_register(void);
int omega_qwen38_segment_adapter_register(void);
int omega_deepseek_v4_segment_adapter_register(void);

#ifdef __cplusplus
}
#endif

#endif /* OMEGA_SEGMENT_ADAPTERS_H */
