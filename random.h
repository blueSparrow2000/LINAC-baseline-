// MT19937 with the same seed and output sequence as the previous generator.
#ifndef GF2_RANDOM_H
#define GF2_RANDOM_H
#include <stdint.h>
typedef struct { uint32_t state[624]; unsigned int position; } Mt19937;
static inline void mt_seed(Mt19937 *rng, uint32_t seed) {
    rng->state[0] = seed;
    for (uint32_t k = 1; k < 624; ++k)
        rng->state[k] = 1812433253U * (rng->state[k - 1] ^ (rng->state[k - 1] >> 30)) + k;
    rng->position = 624;
}
static inline uint32_t mt_next(Mt19937 *rng) {
    uint32_t value;
    if (rng->position == 624) {
        for (unsigned int k = 0; k < 624; ++k) {
            uint32_t combined = (rng->state[k] & 0x80000000U) | (rng->state[(k + 1) % 624] & 0x7fffffffU);
            rng->state[k] = rng->state[(k + 397) % 624] ^ (combined >> 1) ^ ((combined & 1U) ? 0x9908b0dfU : 0);
        }
        rng->position = 0;
    }
    value = rng->state[rng->position++];
    value ^= value >> 11;
    value ^= (value << 7) & 0x9d2c5680U;
    value ^= (value << 15) & 0xefc60000U;
    value ^= value >> 18;
    return value;
}
#endif
