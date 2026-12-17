#ifndef OMEGA_DEEPSEEK_V4_H
#define OMEGA_DEEPSEEK_V4_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* ---- config ---- */

#define OMEGA_V4_MAX_LAYERS 128

typedef struct {
    int hidden_size;
    int num_hidden_layers;
    int num_attention_heads;
    int head_dim;
    int q_lora_rank;
    int qk_rope_head_dim;
    int o_groups;
    int o_lora_rank;
    int sliding_window;
    int index_n_heads;
    int index_head_dim;
    int index_topk;
    int n_routed_experts;
    int num_experts_per_tok;
    int n_shared_experts;
    int moe_intermediate_size;
    int num_hash_layers;
    int num_nextn_predict_layers;
    int dspark_block_size;
    int dspark_noise_token_id;
    int dspark_markov_rank;
    int hc_mult;
    int hc_sinkhorn_iters;
    int vocab_size;
    int max_position_embeddings;
    int original_max_position_embeddings;
    int compress_ratio_count;
    int compress_ratios[OMEGA_V4_MAX_LAYERS];
    float rms_norm_eps;
    float hc_eps;
    float routed_scaling_factor;
    float swiglu_limit;
    float rope_theta;
    float rope_factor;
    float compress_rope_theta;
    int rope_beta_fast;
    int rope_beta_slow;
} OmegaDeepSeekV4Config;

int omega_v4_config_parse(OmegaDeepSeekV4Config *config, const char *json,
                         char *error, size_t error_size);
int omega_v4_config_load(OmegaDeepSeekV4Config *config, const char *model_dir,
                        char *error, size_t error_size);

/* ---- prompt ---- */

typedef enum {
    OMEGA_V4_PROMPT_CHAT,
    OMEGA_V4_PROMPT_THINKING,
    OMEGA_V4_PROMPT_RAW,
} OmegaDeepSeekV4PromptMode;

int omega_v4_prompt_build(char **output, size_t *output_length,
                         const char *user_message, const char *system_message,
                         OmegaDeepSeekV4PromptMode mode);

/* ---- experimental public engine API ---- */
/*
 * The API is scoped to the DeepSeek V4 engine and may change while
 * the implementation remains experimental.
 */

typedef struct OmegaV4Engine OmegaV4Engine;

typedef struct {
    /* Copied by omega_v4_engine_open; caller strings need not outlive the engine. */
    const char *target_model_dir;   /* required */
    uint64_t memory_limit_bytes;    /* 0 => use OS available memory */
    int context_tokens;             /* 0 => 4096 */
    int pin_slots_per_layer;        /* -1 => auto */
    uint64_t repin_interval;        /* 0 => auto */
    int no_dspark;                  /* disable speculative draft/verification */
} OmegaV4EngineOpenOptions;

typedef struct {
    uint64_t projected_bytes;
    uint64_t expert_cache_bytes;
    int slots_per_layer;
    int dense_resident;
    int head_resident;
} OmegaV4EngineMemorySummary;

int omega_v4_engine_open(OmegaV4Engine **engine,
                        const OmegaV4EngineOpenOptions *options,
                        char *error, size_t error_size);
/* Undefined if any OmegaV4Session created from this engine is still alive.
 * Destroy every session before destroying the engine. */
void omega_v4_engine_destroy(OmegaV4Engine *engine);

const OmegaDeepSeekV4Config *omega_v4_engine_config(const OmegaV4Engine *engine);
void omega_v4_engine_memory_summary(const OmegaV4Engine *engine,
                                   OmegaV4EngineMemorySummary *summary);

const char *omega_v4_engine_target_model_dir(const OmegaV4Engine *engine);

/* ---- experimental public session API ----
 * Session borrows the engine; destroy all sessions before omega_v4_engine_destroy.
 */

typedef struct OmegaV4Session OmegaV4Session;

typedef struct {
    int max_prompt_tokens;   /* 0 => 512 */
    int max_new_tokens_cap;  /* 0 => 512 */
} OmegaV4SessionCreateOptions;

/* Return non-zero to abort generation. Polled between prefill chunks, where
 * the per-token callback cannot fire; a NULL callback keeps prefill
 * uninterruptible as before. */
typedef int (*OmegaV4SessionAbortFn)(void *user_data);

/* The numeric channel (SUBMIT logprobs=k, docs/systemone.md): raw head scores,
 * vocab_size floats, valid only for the duration of the callback. on_echo
 * fires once per prompt position whose predictor this call computed, with the
 * token that actually stands there; on_scores fires right before the on_token
 * of every generated token, with the scores it was picked from. */
typedef void (*OmegaV4SessionScoresFn)(void *user_data, int position, int token,
                                      const float *scores, int vocab);

typedef struct {
    int max_new_tokens;      /* required; clamped by session cap; 0 only with logprobs > 0 */
    int stop_at_sentence;
    int no_dspark;           /* disable speculative draft/verification */
    OmegaV4SessionAbortFn should_abort;  /* optional prefill abort poll */
    void *abort_user_data;
    /* SUBMIT logprobs=k / pin=1. logprobs > 0 opens the channel above, turns
     * speculative decoding off for the request (a draft accepted in a block
     * has no scores of its own) and allows max_new_tokens == 0, "read the
     * prompt and stop". pin keeps the prompt-end scores and a snapshot of the
     * attention state, so the prompts that extend this one start from here
     * with their first fresh token's predictor intact. */
    int logprobs;
    int pin;
    OmegaV4SessionScoresFn on_echo;
    OmegaV4SessionScoresFn on_scores;
    void *scores_user_data;
    /* Optional: byte length of the prompt's stable leading prefix (the
     * rendered system turn). The session snapshots the attention state at
     * that token boundary during this prefill so later conversations that
     * share it start there. 0 = unknown. */
    size_t prefix_bytes;
    /* Return after the prompt and its first token, the decoding's state kept in the
     * session for omega_v4_sessions_step (a multiplexed serve, KV_SLOTS): no draft. */
    int prefill_only;
} OmegaV4SessionGenerateOptions;

typedef struct {
    int prompt_tokens;
    int generated_tokens;
    int eos_stopped;
    double time_to_first_token_sec;
    double decode_sec;
    uint64_t speculative_drafted;
    uint64_t speculative_accepted;
} OmegaV4SessionGenerateStats;

/* Return non-zero to stop generation. */
typedef int (*OmegaV4SessionTokenFn)(void *user_data, int token, float logit,
                                    int position, int ordinal);

int omega_v4_session_create(OmegaV4Session **session, OmegaV4Engine *engine,
                           const OmegaV4SessionCreateOptions *options,
                           char *error, size_t error_size);
void omega_v4_session_destroy(OmegaV4Session *session);

int omega_v4_session_generate(OmegaV4Session *session,
                             const char *prompt, size_t prompt_length,
                             const OmegaV4SessionGenerateOptions *options,
                             OmegaV4SessionTokenFn on_token, void *user_data,
                             OmegaV4SessionGenerateStats *stats,
                             char *error, size_t error_size);

/* One decode step of several sessions whose requests were started with prefill_only:
 * each one's next token, as a row of one batch (a multiplexed serve, KV_SLOTS). */
int omega_v4_sessions_step(OmegaV4Session **sessions, int count,
                          char *error, size_t error_size);

int omega_v4_session_generated_text(const OmegaV4Session *session,
                                   char *buffer, size_t buffer_size,
                                   size_t *out_length);

#ifdef __cplusplus
}
#endif

#endif /* OMEGA_DEEPSEEK_V4_H */
