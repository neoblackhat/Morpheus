#include <stdint.h>
#include <stdbool.h>
#include <string.h>
#include <stdlib.h>

#define SENSOR_WORDS 4
#define L2_SLOTS 128
#define MYELIN_SLOTS 32
#define RAM_SLOTS 16384
#define MAX_ACTIONS 16
#define TRACE_LEN 8
#define MAX_CHAIN_LEN 4

typedef struct {
    uint64_t bits[SENSOR_WORDS];
} SensorVec;

typedef struct {
    SensorVec pattern;
    uint8_t   action;
    int16_t   value;
    uint32_t  hits;
} Episode;

typedef struct {
    SensorVec trigger;
    uint8_t   actions[MAX_CHAIN_LEN];
    uint8_t   len;
    int16_t   value;
    uint16_t  hits;
} MyelinChain;

typedef struct {
    SensorVec sensors;
    uint8_t   action;
} TraceStep;

typedef struct {

    float     energy;
    float     prev_energy;
    uint32_t  rng_state;
    uint32_t  tick_count;
    uint16_t  boredom;
    uint16_t  surprise;
    SensorVec last_sensors;
    uint8_t   last_action;
    uint8_t   num_actions;

    // --- L1 ---
    int16_t   l1_weights[MAX_ACTIONS][256];

    MyelinChain myelin[MYELIN_SLOTS];
    int8_t      active_chain_idx;
    uint8_t     active_chain_step;


    TraceStep trace[TRACE_LEN];
    uint8_t   trace_head;


    uint64_t  l1_hits;
    uint64_t  myelin_hits;
    uint64_t  sys2_ram_hits;
    uint64_t  babble_hits;

    // --- L2 - RAM ---
    Episode   l2_cache[L2_SLOTS];
    Episode*  ram_archive;
    uint32_t  ram_count;
} MorpheusCore;

static inline uint32_t fast_rand(MorpheusCore* m) {
    uint32_t x = m->rng_state;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    return m->rng_state = x;
}

static inline int hamming_256(const SensorVec* a, const SensorVec* b) {
    return __builtin_popcountll(a->bits[0] ^ b->bits[0]) +
           __builtin_popcountll(a->bits[1] ^ b->bits[1]) +
           __builtin_popcountll(a->bits[2] ^ b->bits[2]) +
           __builtin_popcountll(a->bits[3] ^ b->bits[3]);
}

static inline int popcount_256(const SensorVec* a) {
    return __builtin_popcountll(a->bits[0]) +
           __builtin_popcountll(a->bits[1]) +
           __builtin_popcountll(a->bits[2]) +
           __builtin_popcountll(a->bits[3]);
}

static inline bool is_similar_256(const SensorVec* a, const SensorVec* b) {
    int total = popcount_256(a) + popcount_256(b);
    if (total == 0) return true;
    int diff = hamming_256(a, b);
    return (diff * 5) <= total;
}

static SensorVec get_attention_mask(const MorpheusCore* m) {
    SensorVec mask = {{0, 0, 0, 0}};
    for (int b = 0; b < 256; b++) {
        int32_t max_abs = 0;
        for (uint8_t act = 0; act < m->num_actions; act++) {
            int32_t v = abs(m->l1_weights[act][b]);
            if (v > max_abs) max_abs = v;
        }
        if (max_abs >= 15) {
            mask.bits[b >> 6] |= (1ULL << (b & 63));
        }
    }
    return mask;
}

static inline bool is_similar_masked(const SensorVec* a, const SensorVec* b, const SensorVec* mask) {
    int total = 0, diff = 0;
    for (int w = 0; w < SENSOR_WORDS; w++) {
        uint64_t ma = a->bits[w] & mask->bits[w];
        uint64_t mb = b->bits[w] & mask->bits[w];
        total += __builtin_popcountll(ma) + __builtin_popcountll(mb);
        diff  += __builtin_popcountll(ma ^ mb);
    }
    if (total == 0) return is_similar_256(a, b);
    return (diff * 5) <= total;
}

MorpheusCore* core_create(uint8_t num_actions, uint32_t seed) {
    MorpheusCore* m = (MorpheusCore*)calloc(1, sizeof(MorpheusCore));
    m->energy = 100.0f;
    m->prev_energy = 100.0f;
    m->rng_state = seed ? seed : 42;
    m->num_actions = (num_actions > 0 && num_actions <= MAX_ACTIONS) ? num_actions : 4;
    m->active_chain_idx = -1;
    m->ram_archive = (Episode*)calloc(RAM_SLOTS, sizeof(Episode));
    return m;
}

void core_destroy(MorpheusCore* m) {
    if (m) {
        free(m->ram_archive);
        free(m);
    }
}

void core_feedback(MorpheusCore* m, float delta_energy) {
    m->energy += delta_energy;
    if (m->energy > 200.0f) m->energy = 200.0f;
}


static void synaptic_homeostasis(MorpheusCore* m) {
    for (uint8_t act = 0; act < m->num_actions; act++) {
        for (int b = 0; b < 256; b++) {
            m->l1_weights[act][b] = (m->l1_weights[act][b] * 31) >> 5;
        }
    }
}


static void consolidate(MorpheusCore* m, const SensorVec* s, uint8_t action, int16_t reward, const SensorVec* mask) {
    if (reward == 0 || popcount_256(s) == 0) return;

    int16_t competitor_penalty = reward / 3;

    for (int w = 0; w < SENSOR_WORDS; w++) {
        uint64_t word = s->bits[w];
        while (word) {
            int bit_idx = __builtin_ctzll(word);
            int global_bit = w * 64 + bit_idx;

            for (uint8_t act = 0; act < m->num_actions; act++) {
                int32_t val = m->l1_weights[act][global_bit];
                if (act == action) {
                    val += reward;
                } else if (reward > 0) {
                    val -= competitor_penalty;
                }
                if (val > 1000) val = 1000;
                if (val < -1000) val = -1000;
                m->l1_weights[act][global_bit] = (int16_t)val;
            }
            word &= word - 1;
        }
    }

    int match_idx = -1;
    int victim_idx = 0;
    for (int i = 0; i < L2_SLOTS; i++) {
        if (m->l2_cache[i].hits < m->l2_cache[victim_idx].hits) victim_idx = i;
        if (m->l2_cache[i].hits > 0 &&
            m->l2_cache[i].action == action &&
            is_similar_masked(&m->l2_cache[i].pattern, s, mask)) {
            match_idx = i;
            break;
        }
    }

    if (match_idx != -1) {
        int32_t nv = (int32_t)m->l2_cache[match_idx].value + reward;
        if (nv > 1000) nv = 1000;
        if (nv < -1000) nv = -1000;
        m->l2_cache[match_idx].value = (int16_t)nv;
        m->l2_cache[match_idx].hits++;
    } else if (abs(reward) >= 8) {
        if (m->l2_cache[victim_idx].hits > 0 && m->ram_count < RAM_SLOTS) {
            m->ram_archive[m->ram_count++] = m->l2_cache[victim_idx];
        }
        m->l2_cache[victim_idx].pattern = *s;
        m->l2_cache[victim_idx].action = action;
        m->l2_cache[victim_idx].value = reward;
        m->l2_cache[victim_idx].hits = 1;
    }
}

static void try_myelinate(MorpheusCore* m, int16_t reward, const SensorVec* mask) {
    if (reward < 20) return;

    int start_idx = (m->trace_head - 3 + TRACE_LEN) % TRACE_LEN;
    SensorVec trigger = m->trace[start_idx].sensors;
    if (popcount_256(&trigger) == 0) return;

    uint8_t seq[3];
    for (int k = 0; k < 3; k++) {
        seq[k] = m->trace[(start_idx + k) % TRACE_LEN].action;
    }

    int free_slot = 0;
    for (int i = 0; i < MYELIN_SLOTS; i++) {
        if (m->myelin[i].hits < m->myelin[free_slot].hits) free_slot = i;
        if (m->myelin[i].hits > 0 &&
            m->myelin[i].len == 3 &&
            memcmp(m->myelin[i].actions, seq, 3) == 0 &&
            is_similar_masked(&m->myelin[i].trigger, &trigger, mask)) {
            m->myelin[i].hits++;
            m->myelin[i].value += 10;
            return;
        }
    }

    m->myelin[free_slot].trigger = trigger;
    memcpy(m->myelin[free_slot].actions, seq, 3);
    m->myelin[free_slot].len = 3;
    m->myelin[free_slot].value = 20;
    m->myelin[free_slot].hits = 1;
}


uint8_t core_step(MorpheusCore* m, const uint64_t* raw_sensors) {
    m->tick_count++;
    SensorVec sensors;
    memcpy(sensors.bits, raw_sensors, sizeof(SensorVec));


    if ((m->tick_count & 511) == 0) {
        synaptic_homeostasis(m);
    }


    SensorVec att_mask = get_attention_mask(m);


    float delta = (m->energy - m->prev_energy) + 0.05f;
    m->prev_energy = m->energy;

    if (hamming_256(&sensors, &m->last_sensors) == 0) {
        if (m->boredom < 500) m->boredom++;
    } else {
        m->boredom = 0;
    }

    if (delta < -1.0f) {
        m->surprise = 8;
        m->active_chain_idx = -1;
    } else if (m->surprise > 0) {
        m->surprise--;
    }


    if (delta > 0.1f || delta < -0.1f) {
        int16_t base = (int16_t)(delta * 25.0f);
        int steps = (delta > 0) ? TRACE_LEN : 2;
        for (int t = 0; t < steps; t++) {
            int idx = (m->trace_head - 1 - t + TRACE_LEN) % TRACE_LEN;
            if (popcount_256(&m->trace[idx].sensors) > 0) {
                consolidate(m, &m->trace[idx].sensors, m->trace[idx].action, base >> t, &att_mask);
            }
        }
        if (delta > 1.0f) {
            try_myelinate(m, base, &att_mask);
        }
    }


    if (m->active_chain_idx != -1 && m->surprise < 10 && m->boredom < 3) {
        MyelinChain* ch = &m->myelin[m->active_chain_idx];
        if (m->active_chain_step < ch->len) {
            uint8_t act = ch->actions[m->active_chain_step++];
            m->myelin_hits++;
            m->energy -= 0.02f;
            m->trace[m->trace_head].sensors = sensors;
            m->trace[m->trace_head].action = act;
            m->trace_head = (m->trace_head + 1) % TRACE_LEN;
            m->last_sensors = sensors;
            m->last_action = act;
            return act;
        } else {
            m->active_chain_idx = -1;
        }if (delta < -1.0f) {
        m->surprise = 8;
        m->active_chain_idx = -1;
    } else if (m->surprise > 0) {
        m->surprise--;
    }
    }


    int32_t scores[MAX_ACTIONS] = {0};
    for (int w = 0; w < SENSOR_WORDS; w++) {
        uint64_t word = sensors.bits[w];
        while (word) {
            int bit_idx = __builtin_ctzll(word);
            int global_bit = w * 64 + bit_idx;
            for (uint8_t act = 0; act < m->num_actions; act++) {
                scores[act] += m->l1_weights[act][global_bit];
            }
            word &= word - 1;
        }
    }


    for (int i = 0; i < L2_SLOTS; i++) {
        if (m->l2_cache[i].hits > 0 && is_similar_masked(&m->l2_cache[i].pattern, &sensors, &att_mask)) {
            scores[m->l2_cache[i].action] += m->l2_cache[i].value * 2;
        }
    }

    if (m->boredom > 3) {
        scores[m->last_action] -= 400;
    }

    uint8_t chosen_action = 0;
    bool decided = false;
    bool explore = (fast_rand(m) % 100) < 8;


    if (!explore && m->surprise < 5) {
        for (int i = 0; i < MYELIN_SLOTS; i++) {
            if (m->myelin[i].hits >= 1 && is_similar_masked(&m->myelin[i].trigger, &sensors, &att_mask)) {
                m->active_chain_idx = i;
                m->active_chain_step = 1;
                chosen_action = m->myelin[i].actions[0];
                decided = true;
                m->myelin_hits++;
                break;
            }
        }
    }


    if (!decided && !explore && m->surprise <= 2) {
        int32_t best1 = 10, best2 = 10;
        uint8_t best_act = 0;
        for (uint8_t act = 0; act < m->num_actions; act++) {
            if (scores[act] > best1) {
                best2 = best1;
                best1 = scores[act];
                best_act = act;
            } else if (scores[act] > best2) {
                best2 = scores[act];
            }
        }
        int32_t margin = 10 + (best1 >> 5);
        if (best1 > 15 && (best1 - best2) >= margin) {
            chosen_action = best_act;
            decided = true;
            m->surprise = 0;
            m->l1_hits++;
        } else if (best1 > 15) {
            m->surprise = 2;
        }
    }



    if (!decided && !explore && m->ram_count > 0) {
        int16_t best_ram = 15;
        int best_idx = -1;
        for (uint32_t i = 0; i < m->ram_count; i++) {
            if (is_similar_masked(&m->ram_archive[i].pattern, &sensors, &att_mask) &&
                m->ram_archive[i].value > best_ram) {
                best_ram = m->ram_archive[i].value;
                chosen_action = m->ram_archive[i].action;
                best_idx = i;
                decided = true;
            }
        }
        if (decided && best_idx != -1) {
            m->sys2_ram_hits++;
            consolidate(m, &sensors, chosen_action, 10, &att_mask);
        }
    }


    if (!decided) {
        chosen_action = fast_rand(m) % m->num_actions;
        m->babble_hits++;python_core
    }

    m->trace[m->trace_head].sensors = sensors;
    m->trace[m->trace_head].action = chosen_action;
    m->trace_head = (m->trace_head + 1) % TRACE_LEN;

    m->energy -= 0.05f;
    m->last_sensors = sensors;
    m->last_action = chosen_action;

    return chosen_action;
}

void core_stats(MorpheusCore* m, float* energy, uint64_t* l1, uint64_t* myelin, uint64_t* s2, uint64_t* babble, uint32_t* ram_used) {
    *energy = m->energy;
    *l1 = m->l1_hits;
    *myelin = m->myelin_hits;
    *s2 = m->sys2_ram_hits;
    *babble = m->babble_hits;
    *ram_used = m->ram_count;
}

