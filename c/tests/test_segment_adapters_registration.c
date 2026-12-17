#include "../segment_adapters.h"
#include "../segment_runtime.h"

#include <assert.h>
#include <stdio.h>

int main(void) {
    assert(omega_glm_segment_adapter_register() == 0);
    assert(omega_glm53_segment_adapter_register() == 0);
    assert(omega_inkling_segment_adapter_register() == 0);
    assert(omega_kimi_segment_adapter_register() == 0);
    assert(omega_olmoe_segment_adapter_register() == 0);
    assert(omega_qwen36_segment_adapter_register() == 0);
    assert(omega_qwen38_segment_adapter_register() == 0);
    assert(omega_deepseek_v4_segment_adapter_register() == 0);
    assert(omega_segment_adapter_count() == 8);

    static const char *expected[] = {
        "glm", "glm53", "inkling", "kimi", "olmoe", "qwen36", "qwen38", "deepseek_v4"
    };
    for (size_t item = 0; item < sizeof(expected) / sizeof(expected[0]); item++)
        assert(omega_segment_adapter_lookup(expected[item]) != NULL);
    puts("every real Segment adapter registers: ok");
    return 0;
}
