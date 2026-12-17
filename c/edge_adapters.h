#ifndef OMEGA_EDGE_ADAPTERS_H
#define OMEGA_EDGE_ADAPTERS_H

/* Explicit registration keeps the ordinary Omega Agent CLI initialization and
 * Windows/MSVC builds independent from the distributed Edge runtime. */

#ifdef __cplusplus
extern "C" {
#endif

int omega_glm_edge_adapter_register(void);
int omega_glm53_edge_adapter_register(void);
int omega_inkling_edge_adapter_register(void);
int omega_kimi_edge_adapter_register(void);
int omega_olmoe_edge_adapter_register(void);
int omega_qwen36_edge_adapter_register(void);
int omega_qwen38_edge_adapter_register(void);
int omega_deepseek_v4_edge_adapter_register(void);

#ifdef __cplusplus
}
#endif

#endif /* OMEGA_EDGE_ADAPTERS_H */
