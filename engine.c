#include <stdint.h>
#include <stdbool.h>
#include <string.h>
#include <stdlib.h>
#include <stdio.h>
#include <omp.h>

#define SENSOR_WORDS 16
#define SENSOR_BITS (SENSOR_WORDS * 64)
#define L2_SLOTS 2048
#define MYELIN_SLOTS 64
#define RAM_SLOTS 4096
#define MAX_ACTIONS 128
#define TRACE_LEN 8
#define MAX_CHAIN_LEN 4

#define MAGIC_HEADER 0x4D525048u   /* "MRPH" */
#define FORMAT_VERSION 2u
#define DNA_MAGIC 0x444E4131u      /* "DNA1" */
#define DNA_TOP_MYELIN 12

typedef struct {
    uint64_t bits[SENSOR_WORDS];
} SensorVec;

typedef struct {
    SensorVec pattern;
    uint64_t  bloom;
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
    uint8_t   curiosity_rate;
    uint8_t   homeostasis_decay;
    int16_t   surprise_thresh;

    float     energy;
    float     prev_energy;
    float     lifetime_fitness;
    uint32_t  rng_state;
    uint32_t  tick_count;
    uint32_t  ticks_since_reward;
    uint16_t  boredom;
    uint16_t  surprise;
    SensorVec last_sensors;
    SensorVec predicted_next;
    uint8_t   last_action;
    uint8_t   num_actions;

    int16_t   l1_weights[MAX_ACTIONS][SENSOR_BITS];
    uint8_t   l1_lock[MAX_ACTIONS][SENSOR_BITS];

    /* Transposed: pred_weights[next_bit][prev_bit] — sequential access on
       next_potentials accumulation. */
    int8_t    pred_weights[SENSOR_BITS][SENSOR_BITS];

    MyelinChain myelin[MYELIN_SLOTS];
    int8_t      active_chain_idx;
    int8_t      last_finished_chain;
    uint8_t     active_chain_step;

    TraceStep trace[TRACE_LEN];
    uint8_t   trace_head;

    uint64_t  l1_hits;
    uint64_t  myelin_hits;
    uint64_t  sys2_ram_hits;
    uint64_t  babble_hits;
    float     avg_prediction_acc;

    Episode   l2_cache[L2_SLOTS];
    Episode*  ram_archive;
    uint32_t  ram_count;
    uint32_t  ram_write_head;
    int32_t   last_ram_idx;
} MorpheusCore;

typedef struct {
    uint32_t    magic;
    uint32_t    version;
    uint32_t    struct_size;
    uint8_t     num_actions;
    uint8_t     curiosity_rate;
    uint8_t     homeostasis_decay;
    int16_t     surprise_thresh;
    int8_t      innate_l1[MAX_ACTIONS][SENSOR_BITS];
    int8_t      innate_pred[SENSOR_BITS][SENSOR_BITS];
    MyelinChain innate_myelin[DNA_TOP_MYELIN];
} MorpheusDNA;

static inline uint32_t fast_rand(MorpheusCore* m) {
    uint32_t x = m->rng_state;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    return m->rng_state = x;
}

static inline int hamming_vec(const SensorVec* a, const SensorVec* b) {
    int sum = 0;
    for (int w = 0; w < SENSOR_WORDS; w++) {
        sum += __builtin_popcountll(a->bits[w] ^ b->bits[w]);
    }
    return sum;
}

static inline int popcount_vec(const SensorVec* a) {
    int sum = 0;
    for (int w = 0; w < SENSOR_WORDS; w++) {
        sum += __builtin_popcountll(a->bits[w]);
    }
    return sum;
}

static inline bool is_similar_vec(const SensorVec* a, const SensorVec* b) {
    int total = popcount_vec(a) + popcount_vec(b);
    if (total == 0) return true;
    return (hamming_vec(a, b) * 5) <= total;
}

static inline uint64_t calc_bloom(const SensorVec* v) {
    uint64_t b = 0;
    for (int w = 0; w < SENSOR_WORDS; w++) {
        b |= v->bits[w];
    }
    return b;
}

void core_encode_raw(const uint8_t* data, size_t len, uint64_t* out_vec) {
    memset(out_vec, 0, sizeof(uint64_t) * SENSOR_WORDS);
    if (!data || len == 0) return;

    size_t i = 0;
    while (i < len) {
        while (i < len && (data[i] == '|' || data[i] == ' ' || data[i] == '\n' || data[i] == ',')) i++;
        if (i >= len) break;

        uint32_t h1 = 2166136261u;
        uint32_t h2 = 374761393u;
        size_t start = i;
        while (i < len && data[i] != '|' && data[i] != ' ' && data[i] != '\n' && data[i] != ',') {
            h1 ^= data[i];
            h1 *= 16777619u;
            h2 = (h2 ^ data[i]) * 2654435761u;
            i++;
        }
        if (i > start) {
            uint32_t b1 = h1 & 1023;
            uint32_t b2 = (h1 >> 10) & 1023;
            uint32_t b3 = h2 & 1023;
            uint32_t b4 = (h2 >> 10) & 1023;
            out_vec[b1 >> 6] |= (1ULL << (b1 & 63));
            out_vec[b2 >> 6] |= (1ULL << (b2 & 63));
            out_vec[b3 >> 6] |= (1ULL << (b3 & 63));
            out_vec[b4 >> 6] |= (1ULL << (b4 & 63));
        }
    }
}

static SensorVec get_attention_mask(const MorpheusCore* m) {
    SensorVec mask;
    memset(&mask, 0, sizeof(SensorVec));
    for (int b = 0; b < SENSOR_BITS; b++) {
        int32_t max_abs = 0;
        for (uint8_t act = 0; act < m->num_actions; act++) {
            int32_t v = abs(m->l1_weights[act][b]);
            if (v > max_abs) max_abs = v;
        }
        if (max_abs >= 8) {
            mask.bits[b >> 6] |= (1ULL << (b & 63));
        }
    }
    return mask;
}

static inline bool is_similar_masked(const SensorVec* stored, const SensorVec* query, const SensorVec* mask) {
    int query_bits = 0, matched_bits = 0;
    for (int w = 0; w < SENSOR_WORDS; w++) {
        uint64_t ms = stored->bits[w] & mask->bits[w];
        uint64_t mq = query->bits[w] & mask->bits[w];
        query_bits   += __builtin_popcountll(mq);
        matched_bits += __builtin_popcountll(ms & mq);
    }
    if (query_bits == 0) return is_similar_vec(stored, query);
    return (matched_bits * 5) >= (query_bits * 4);
}

MorpheusCore* core_create(uint8_t num_actions, uint32_t seed) {
    MorpheusCore* m = (MorpheusCore*)calloc(1, sizeof(MorpheusCore));
    if (!m) return NULL;
    m->energy = 100.0f;
    m->prev_energy = 100.0f;
    m->rng_state = seed ? seed : 42;
    m->num_actions = (num_actions > 0 && num_actions <= MAX_ACTIONS) ? num_actions : 8;
    m->active_chain_idx = -1;
    m->last_finished_chain = -1;
    m->last_ram_idx = -1;
    m->curiosity_rate = 8;
    m->homeostasis_decay = 1;
    m->surprise_thresh = 15;
    m->ram_write_head = 0;
    m->ram_archive = (Episode*)calloc(RAM_SLOTS, sizeof(Episode));
    if (!m->ram_archive) {
        free(m);
        return NULL;
    }
    return m;
}

void core_destroy(MorpheusCore* m) {
    if (m) {
        free(m->ram_archive);
        free(m);
    }
}

void core_set_curiosity(MorpheusCore* m, uint8_t rate) {
    if (m) m->curiosity_rate = rate;
}

void core_inherit(MorpheusCore* child, const MorpheusCore* parent) {
    if (!child || !parent) return;
    for (uint8_t act = 0; act < child->num_actions && act < parent->num_actions; act++) {
        for (int b = 0; b < SENSOR_BITS; b++) {
            child->l1_weights[act][b] = (int16_t)((parent->l1_weights[act][b] * 3) >> 2);
            child->l1_lock[act][b] = (uint8_t)(parent->l1_lock[act][b] >> 1);
        }
    }
    memcpy(child->pred_weights, parent->pred_weights, sizeof(parent->pred_weights));
    memcpy(child->myelin, parent->myelin, sizeof(parent->myelin));
}

void core_feedback(MorpheusCore* m, float delta_energy) {
    m->energy += delta_energy;
    m->lifetime_fitness += delta_energy;
    if (m->energy > 200.0f) m->energy = 200.0f;
}

static void synaptic_homeostasis(MorpheusCore* m) {
    for (uint8_t act = 0; act < m->num_actions; act++) {
        for (int b = 0; b < SENSOR_BITS; b++) {
            if (m->l1_lock[act][b] < 5) {
                int16_t w = m->l1_weights[act][b];
                if (w > -60 && w < 60) {
                    m->l1_weights[act][b] = (int16_t)((w * 15) >> 4);
                }
            }
        }
    }
}

static void ram_insert_fast(MorpheusCore* m, const SensorVec* s, uint8_t action, int16_t reward) {
    uint64_t s_bloom = calc_bloom(s);

    uint32_t check_start = (m->ram_count > 32) ? (m->ram_count - 32) : 0;
    for (uint32_t i = check_start; i < m->ram_count; i++) {
        if (m->ram_archive[i].bloom == s_bloom &&
            m->ram_archive[i].action == action &&
            hamming_vec(&m->ram_archive[i].pattern, s) == 0) {
            int32_t nv = (int32_t)m->ram_archive[i].value + reward;
            if (nv > 2000) nv = 2000;
            if (nv < -2000) nv = -2000;
            m->ram_archive[i].value = (int16_t)nv;
            m->ram_archive[i].hits++;
            return;
        }
    }

    uint32_t slot;
    if (m->ram_count < RAM_SLOTS) {
        slot = m->ram_count++;
    } else {
        /* Evict the candidate with the fewest hits (scan a small window
           starting at ram_write_head to bound latency). */
        slot = m->ram_write_head;
        uint32_t best_hits = m->ram_archive[slot].hits;
        for (uint32_t tries = 1; tries < 16; tries++) {
            uint32_t cand = (m->ram_write_head + tries) % RAM_SLOTS;
            if (m->ram_archive[cand].hits < best_hits) {
                best_hits = m->ram_archive[cand].hits;
                slot = cand;
            }
        }
        m->ram_write_head = (slot + 1) % RAM_SLOTS;
    }

    m->ram_archive[slot].pattern = *s;
    m->ram_archive[slot].bloom = s_bloom;
    m->ram_archive[slot].action = action;
    m->ram_archive[slot].value = reward;
    m->ram_archive[slot].hits = 1;
}

static void consolidate(MorpheusCore* m, const SensorVec* s, uint8_t action, int16_t reward, const SensorVec* mask) {
    if (reward == 0 || popcount_vec(s) == 0) return;
    int16_t competitor_penalty = reward / 4;

    for (int w = 0; w < SENSOR_WORDS; w++) {
        uint64_t word = s->bits[w];
        while (word) {
            int bit_idx = __builtin_ctzll(word);
            int global_bit = w * 64 + bit_idx;
            for (uint8_t act = 0; act < m->num_actions; act++) {
                int32_t val = m->l1_weights[act][global_bit];
                uint8_t lock = m->l1_lock[act][global_bit];

                if (act == action) {
                    int32_t damped = reward >> (abs(val) >> 8);
                    if (damped == 0) damped = (reward > 0) ? 1 : -1;
                    val += damped;
                } else if (reward > 0) {
                    int32_t penalty = competitor_penalty >> (lock >> 4);
                    val -= penalty;
                }
                if (val > 2000) val = 2000;
                if (val < -2000) val = -2000;
                m->l1_weights[act][global_bit] = (int16_t)val;
            }
            word &= word - 1;
        }
    }

    int match_idx = -1, victim_idx = 0;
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
        if (nv > 2000) nv = 2000;
        if (nv < -2000) nv = -2000;
        m->l2_cache[match_idx].value = (int16_t)nv;
        m->l2_cache[match_idx].hits++;
    } else if (abs(reward) >= 5) {
        if (m->l2_cache[victim_idx].hits > 0) {
            ram_insert_fast(m, &m->l2_cache[victim_idx].pattern,
                            m->l2_cache[victim_idx].action,
                            m->l2_cache[victim_idx].value);
        }
        m->l2_cache[victim_idx].pattern = *s;
        m->l2_cache[victim_idx].bloom = calc_bloom(s);
        m->l2_cache[victim_idx].action = action;
        m->l2_cache[victim_idx].value = reward;
        m->l2_cache[victim_idx].hits = 1;
    }

    if (abs(reward) >= 40) {
        ram_insert_fast(m, s, action, reward);
    }
}

void core_sleep(MorpheusCore* m) {
    if (!m || m->ram_count == 0) return;

    /* Phase 1: collapse nearly-identical RAM episodes. */
    for (uint32_t i = 0; i < m->ram_count; i++) {
        if (m->ram_archive[i].hits == 0) continue;
        for (uint32_t j = i + 1; j < m->ram_count; j++) {
            if (m->ram_archive[j].hits == 0) continue;
            if (m->ram_archive[i].action == m->ram_archive[j].action &&
                ((m->ram_archive[i].value > 0 && m->ram_archive[j].value > 0) ||
                 (m->ram_archive[i].value < 0 && m->ram_archive[j].value < 0)) &&
                (hamming_vec(&m->ram_archive[i].pattern, &m->ram_archive[j].pattern) * 12) <=
                (popcount_vec(&m->ram_archive[i].pattern) + popcount_vec(&m->ram_archive[j].pattern))) {

                int32_t sum_val = (int32_t)m->ram_archive[i].value + m->ram_archive[j].value;
                m->ram_archive[i].value = (sum_val > 2000) ? 2000 :
                                          ((sum_val < -2000) ? -2000 : (int16_t)sum_val);
                m->ram_archive[i].hits += m->ram_archive[j].hits;
                m->ram_archive[j].hits = 0;
            }
        }
    }

    /* Phase 2: transfer collapsed invariants into L1 (with locks) and L2. */
    for (uint32_t i = 0; i < m->ram_count; i++) {
        Episode* ep = &m->ram_archive[i];
        if (ep->hits == 0 || (ep->hits == 1 && abs(ep->value) < 60)) continue;

        uint8_t act = ep->action;
        int16_t boost = (ep->value > 0) ? 30 : -30;

        for (int w = 0; w < SENSOR_WORDS; w++) {
            uint64_t word = ep->pattern.bits[w];
            while (word) {
                int bit = w * 64 + __builtin_ctzll(word);
                int32_t nw = (int32_t)m->l1_weights[act][bit] + boost;
                if (nw > 2000) nw = 2000;
                if (nw < -2000) nw = -2000;
                m->l1_weights[act][bit] = (int16_t)nw;

                if (m->l1_lock[act][bit] < 250) {
                    uint8_t add_lock = (ep->hits > 10) ? 10 : (uint8_t)ep->hits;
                    uint16_t sum_l = (uint16_t)m->l1_lock[act][bit] + add_lock;
                    m->l1_lock[act][bit] = (sum_l > 250) ? 250 : (uint8_t)sum_l;
                }
                word &= word - 1;
            }
        }

        int existing_l2 = -1;
        int victim = 0;
        for (int k = 0; k < L2_SLOTS; k++) {
            if (m->l2_cache[k].hits < m->l2_cache[victim].hits) victim = k;
            if (m->l2_cache[k].hits > 0 &&
                m->l2_cache[k].bloom == ep->bloom &&
                m->l2_cache[k].action == ep->action &&
                hamming_vec(&m->l2_cache[k].pattern, &ep->pattern) == 0) {
                existing_l2 = k;
                break;
            }
        }

        if (existing_l2 != -1) {
            int32_t nv = (int32_t)m->l2_cache[existing_l2].value + ep->value;
            m->l2_cache[existing_l2].value = (nv > 2000) ? 2000 :
                                             ((nv < -2000) ? -2000 : (int16_t)nv);
            m->l2_cache[existing_l2].hits += ep->hits;
            if (m->l2_cache[existing_l2].hits > 1)
                m->l2_cache[existing_l2].hits >>= 1;
        } else {
            m->l2_cache[victim] = *ep;
            if (m->l2_cache[victim].hits > 1)
                m->l2_cache[victim].hits >>= 1;
        }
    }

    /* Phase 3: synaptic homeostasis (unlocked noise only). */
    for (uint8_t act = 0; act < m->num_actions; act++) {
        for (int b = 0; b < SENSOR_BITS; b++) {
            if (m->l1_lock[act][b] < 5) {
                m->l1_weights[act][b] = (int16_t)((m->l1_weights[act][b] * 7) >> 3);
            }
        }
    }

    /* Phase 4: clear hippocampus. */
    m->ram_count = 0;
    m->ram_write_head = 0;
    m->last_ram_idx = -1;
}

static void try_myelinate(MorpheusCore* m, int16_t reward, const SensorVec* mask) {
    int32_t dynamic_thresh = 20 + (int32_t)(m->ticks_since_reward >> 3);
    if (dynamic_thresh > 120) dynamic_thresh = 120;
    if (reward < dynamic_thresh) return;

    int start_idx = (m->trace_head - 3 + TRACE_LEN) % TRACE_LEN;
    SensorVec trigger = m->trace[start_idx].sensors;
    if (popcount_vec(&trigger) == 0) return;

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

static void update_predictive_model(MorpheusCore* m, const SensorVec* current) {
    if (m->tick_count <= 1) return;

    int pred_pop = popcount_vec(&m->predicted_next);
    int curr_pop = popcount_vec(current);
    if (pred_pop > 0 && curr_pop > 0) {
        int overlap = 0;
        for (int w = 0; w < SENSOR_WORDS; w++) {
            overlap += __builtin_popcountll(m->predicted_next.bits[w] & current->bits[w]);
        }
        float acc = (float)(2 * overlap) / (float)(pred_pop + curr_pop);
        m->avg_prediction_acc = m->avg_prediction_acc * 0.95f + acc * 0.05f;

        if (acc > 0.35f) {
            core_feedback(m, (acc - 0.35f) * 0.5f);
        } else {
            m->surprise = 6;
        }
    }

    /* Update transposed weights: pred_weights[cb][pb] accumulates evidence
       that bit cb follows bit pb. */
    for (int w = 0; w < SENSOR_WORDS; w++) {
        uint64_t prev_word = m->last_sensors.bits[w];
        while (prev_word) {
            int pb = w * 64 + __builtin_ctzll(prev_word);
            for (int cw = 0; cw < SENSOR_WORDS; cw++) {
                uint64_t curr_word = current->bits[cw];
                uint64_t false_pos = m->predicted_next.bits[cw] & ~curr_word;

                while (curr_word) {
                    int cb = cw * 64 + __builtin_ctzll(curr_word);
                    int8_t* cell = &m->pred_weights[cb][pb];
                    if (*cell < 120) *cell += 3;
                    curr_word &= curr_word - 1;
                }
                while (false_pos) {
                    int fb = cw * 64 + __builtin_ctzll(false_pos);
                    int8_t* cell = &m->pred_weights[fb][pb];
                    if (*cell > -100) *cell -= 2;
                    false_pos &= false_pos - 1;
                }
            }
            prev_word &= prev_word - 1;
        }
    }

    memset(&m->predicted_next, 0, sizeof(SensorVec));
    int32_t next_potentials[SENSOR_BITS] = {0};
    for (int w = 0; w < SENSOR_WORDS; w++) {
        uint64_t word = current->bits[w];
        while (word) {
            int b = w * 64 + __builtin_ctzll(word);
            /* Sequential over next_bit for fixed prev_bit b:
               pred_weights[nb][b] is strided, but we read one column at a
               time in a single pass — better than the old row-major
               pred_weights[b][nb] which was even worse. We keep this simple
               and correct; a bit-matrix variant can be added later. */
            for (int nb = 0; nb < SENSOR_BITS; nb++) {
                next_potentials[nb] += m->pred_weights[nb][b];
            }
            word &= word - 1;
        }
    }
    for (int nb = 0; nb < SENSOR_BITS; nb++) {
        if (next_potentials[nb] > 25) {
            m->predicted_next.bits[nb >> 6] |= (1ULL << (nb & 63));
        }
    }
}

void core_imitate(MorpheusCore* m, const uint64_t* raw_sensors, uint8_t target_action, float strength) {
    if (!m || target_action >= m->num_actions) return;
    if (strength < 0.0f) strength = 0.0f;
    if (strength > 80.0f) strength = 80.0f;

    SensorVec sensors;
    memcpy(sensors.bits, raw_sensors, sizeof(SensorVec));
    SensorVec att_mask = get_attention_mask(m);

    int16_t reward = (int16_t)(strength * 25.0f);
    consolidate(m, &sensors, target_action, reward, &att_mask);

    m->trace[m->trace_head].sensors = sensors;
    m->trace[m->trace_head].action = target_action;
    m->trace_head = (m->trace_head + 1) % TRACE_LEN;

    if (reward >= 20) {
        try_myelinate(m, reward, &att_mask);
    }

    m->last_sensors = sensors;
    m->last_action = target_action;
}

uint8_t core_step(MorpheusCore* m, const uint64_t* raw_sensors, bool self_supervised) {
    m->tick_count++;
    SensorVec sensors;
    memcpy(sensors.bits, raw_sensors, sizeof(SensorVec));

    if ((m->tick_count & 511) == 0) synaptic_homeostasis(m);
    if (self_supervised) update_predictive_model(m, &sensors);

    if (m->surprise >= 5) {
        m->active_chain_idx = -1;
    }

    SensorVec att_mask = get_attention_mask(m);

    float delta = (m->energy - m->prev_energy) + 0.05f;
    m->prev_energy = m->energy;

    if (delta > 1.5f) {
        m->ticks_since_reward = 0;
    } else {
        m->ticks_since_reward++;
        if (m->ticks_since_reward > 60 && m->active_chain_idx != -1) {
            m->myelin[m->active_chain_idx].hits = 0;
            m->active_chain_idx = -1;
        }
    }

    if (hamming_vec(&sensors, &m->last_sensors) == 0) {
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
            if (popcount_vec(&m->trace[idx].sensors) > 0) {
                consolidate(m, &m->trace[idx].sensors, m->trace[idx].action, base >> t, &att_mask);
            }
        }
        if (delta > 1.0f) {
            try_myelinate(m, base, &att_mask);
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

    uint64_t l2_bloom = calc_bloom(&sensors);
    int l2_pop = __builtin_popcountll(l2_bloom);

    int best_l2_idx = -1;
    int best_l2_score = 0;

    for (int i = 0; i < L2_SLOTS; i++) {
        if (m->l2_cache[i].hits > 0 &&
            __builtin_popcountll(m->l2_cache[i].bloom & l2_bloom) * 2 >= l2_pop) {
            int exact_match = 0;
            for (int w = 0; w < SENSOR_WORDS; w++) {
                exact_match += __builtin_popcountll(m->l2_cache[i].pattern.bits[w] & sensors.bits[w]);
            }
            if (exact_match * 4 >= popcount_vec(&sensors) * 3) {
                int cand_score = exact_match * 100 + m->l2_cache[i].value;
                if (cand_score > best_l2_score) {
                    best_l2_score = cand_score;
                    best_l2_idx = i;
                }
            }
        }
    }
    if (best_l2_idx != -1) {
        scores[m->l2_cache[best_l2_idx].action] += (int32_t)m->l2_cache[best_l2_idx].value * 16;
    }

    if (m->boredom > 3) {
        scores[m->last_action] -= 400;
    }

    int32_t urgent_score = 250;
    uint8_t urgent_act = 0;
    bool has_urgent = false;
    for (uint8_t act = 0; act < m->num_actions; act++) {
        if (scores[act] > urgent_score) {
            urgent_score = scores[act];
            urgent_act = act;
            has_urgent = true;
        }
    }

    if (m->active_chain_idx != -1 && m->surprise < 5 && m->boredom < 3) {
        MyelinChain* ch = &m->myelin[m->active_chain_idx];
        if (m->active_chain_step < ch->len) {
            if (has_urgent && urgent_act != ch->actions[m->active_chain_step]) {
                m->l1_hits++;
                m->energy -= 0.05f;
                m->trace[m->trace_head].sensors = sensors;
                m->trace[m->trace_head].action = urgent_act;
                m->trace_head = (m->trace_head + 1) % TRACE_LEN;
                m->last_sensors = sensors;
                m->last_action = urgent_act;
                return urgent_act;
            }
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
            m->last_finished_chain = m->active_chain_idx;
            m->active_chain_idx = -1;
        }
    }

    uint8_t chosen_action = 0;
    bool decided = false;
    bool explore = (m->curiosity_rate > 0) && ((fast_rand(m) % 100) < m->curiosity_rate);

    if (!explore && m->surprise < 4) {
        for (int i = 0; i < MYELIN_SLOTS; i++) {
            if (i != m->last_finished_chain &&
                m->myelin[i].hits >= 2 &&
                is_similar_masked(&m->myelin[i].trigger, &sensors, &att_mask)) {
                m->active_chain_idx = i;
                m->active_chain_step = 1;
                chosen_action = m->myelin[i].actions[0];
                decided = true;
                m->myelin_hits++;
                break;
            }
        }
    }
    if (!decided) {
        m->last_finished_chain = -1;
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

    int16_t ram_penalties[MAX_ACTIONS] = {0};
    if (!decided && m->ram_count > 0) {
        uint64_t input_bloom = calc_bloom(&sensors);
        int input_pop = __builtin_popcountll(input_bloom);
        int16_t best_ram = 15;
        int best_idx = -1;

        for (uint32_t i = 0; i < m->ram_count; i++) {
            if ((int32_t)i == m->last_ram_idx && hamming_vec(&sensors, &m->last_sensors) == 0) continue;
            if (__builtin_popcountll(m->ram_archive[i].bloom & input_bloom) * 2 < input_pop) continue;

            if (is_similar_masked(&m->ram_archive[i].pattern, &sensors, &att_mask)) {
                uint8_t r_act = m->ram_archive[i].action;
                if (m->ram_archive[i].value < -15) {
                    ram_penalties[r_act] += m->ram_archive[i].value;
                } else if (!explore && m->ram_archive[i].value > best_ram && ram_penalties[r_act] >= 0) {
                    best_ram = m->ram_archive[i].value;
                    chosen_action = r_act;
                    best_idx = (int)i;
                    decided = true;
                }
            }
        }
        if (decided && best_idx != -1) {
            m->sys2_ram_hits++;
            m->last_ram_idx = best_idx;
            consolidate(m, &sensors, chosen_action, 10, &att_mask);
        } else {
            m->last_ram_idx = -1;
        }
    } else {
        m->last_ram_idx = -1;
    }

    if (!decided) {
        if (m->curiosity_rate == 0) {
            int32_t fallback_best = -100000;
            uint8_t fallback_act = 0;
            for (uint8_t act = 0; act < m->num_actions; act++) {
                if (scores[act] > fallback_best) {
                    fallback_best = scores[act];
                    fallback_act = act;
                }
            }
            chosen_action = fallback_act;
            m->l1_hits++;
        } else {
            uint8_t allowed[MAX_ACTIONS];
            uint8_t allowed_cnt = 0;
            for (uint8_t act = 0; act < m->num_actions; act++) {
                if (ram_penalties[act] >= -20) {
                    allowed[allowed_cnt++] = act;
                }
            }
            if (allowed_cnt > 0) {
                chosen_action = allowed[fast_rand(m) % allowed_cnt];
            } else {
                chosen_action = fast_rand(m) % m->num_actions;
            }
            m->babble_hits++;
        }
    }

    m->trace[m->trace_head].sensors = sensors;
    m->trace[m->trace_head].action = chosen_action;
    m->trace_head = (m->trace_head + 1) % TRACE_LEN;

    m->energy -= 0.05f;
    m->last_sensors = sensors;
    m->last_action = chosen_action;

    return chosen_action;
}

/* --- Persistence: versioned header --- */

bool core_save(const MorpheusCore* m, const char* filepath) {
    FILE* f = fopen(filepath, "wb");
    if (!f) return false;

    uint32_t magic = MAGIC_HEADER;
    uint32_t version = FORMAT_VERSION;
    uint32_t struct_size = (uint32_t)sizeof(MorpheusCore);

    fwrite(&magic, sizeof(uint32_t), 1, f);
    fwrite(&version, sizeof(uint32_t), 1, f);
    fwrite(&struct_size, sizeof(uint32_t), 1, f);
    fwrite(m, sizeof(MorpheusCore), 1, f);

    if (m->ram_count > 0) {
        fwrite(m->ram_archive, sizeof(Episode), m->ram_count, f);
    }
    fclose(f);
    return true;
}

MorpheusCore* core_load(const char* filepath) {
    FILE* f = fopen(filepath, "rb");
    if (!f) return NULL;

    uint32_t magic = 0, version = 0, struct_size = 0;
    if (fread(&magic, sizeof(uint32_t), 1, f) != 1 ||
        fread(&version, sizeof(uint32_t), 1, f) != 1 ||
        fread(&struct_size, sizeof(uint32_t), 1, f) != 1 ||
        magic != MAGIC_HEADER ||
        version != FORMAT_VERSION ||
        struct_size != (uint32_t)sizeof(MorpheusCore)) {
        fclose(f);
        return NULL;
    }

    MorpheusCore* m = (MorpheusCore*)malloc(sizeof(MorpheusCore));
    if (!m) { fclose(f); return NULL; }

    if (fread(m, sizeof(MorpheusCore), 1, f) != 1) {
        free(m);
        fclose(f);
        return NULL;
    }

    m->ram_archive = (Episode*)calloc(RAM_SLOTS, sizeof(Episode));
    if (!m->ram_archive) {
        free(m);
        fclose(f);
        return NULL;
    }

    if (m->ram_count > RAM_SLOTS) {
        free(m->ram_archive);
        free(m);
        fclose(f);
        return NULL;
    }

    if (m->ram_count > 0) {
        if (fread(m->ram_archive, sizeof(Episode), m->ram_count, f) != m->ram_count) {
            free(m->ram_archive);
            free(m);
            fclose(f);
            return NULL;
        }
    }
    fclose(f);
    return m;
}

bool core_export_dna(const MorpheusCore* m, const char* dna_path) {
    if (!m || !dna_path) return false;
    MorpheusDNA* dna = (MorpheusDNA*)calloc(1, sizeof(MorpheusDNA));
    if (!dna) return false;
    dna->magic = DNA_MAGIC;
    dna->version = FORMAT_VERSION;
    dna->struct_size = (uint32_t)sizeof(MorpheusDNA);
    dna->num_actions = m->num_actions;
    dna->curiosity_rate = m->curiosity_rate;
    dna->homeostasis_decay = m->homeostasis_decay;
    dna->surprise_thresh = m->surprise_thresh;

    for (uint8_t act = 0; act < m->num_actions; act++) {
        for (int b = 0; b < SENSOR_BITS; b++) {
            int16_t w = m->l1_weights[act][b];
            if (abs(w) >= 20) {
                int32_t scaled = w >> 4;
                if (scaled > 120) scaled = 120;
                if (scaled < -120) scaled = -120;
                dna->innate_l1[act][b] = (int8_t)scaled;
            }
        }
    }
    /* pred_weights is already transposed: [next][prev]. Store as-is. */
    for (int i = 0; i < SENSOR_BITS; i++) {
        for (int j = 0; j < SENSOR_BITS; j++) {
            int8_t pw = m->pred_weights[i][j];
            if (abs(pw) >= 15) {
                dna->innate_pred[i][j] = (int8_t)((pw * 3) >> 2);
            }
        }
    }
    bool used[MYELIN_SLOTS] = {false};
    for (int k = 0; k < DNA_TOP_MYELIN; k++) {
        int best_i = -1;
        uint16_t best_hits = 1;
        for (int i = 0; i < MYELIN_SLOTS; i++) {
            if (!used[i] && m->myelin[i].hits > best_hits) {
                best_hits = m->myelin[i].hits;
                best_i = i;
            }
        }
        if (best_i != -1) {
            used[best_i] = true;
            dna->innate_myelin[k] = m->myelin[best_i];
            dna->innate_myelin[k].hits = 1;
        }
    }
    FILE* f = fopen(dna_path, "wb");
    if (!f) { free(dna); return false; }
    fwrite(dna, sizeof(MorpheusDNA), 1, f);
    fclose(f);
    free(dna);
    return true;
}

MorpheusCore* core_spawn_from_dna(const char* dna_path, uint32_t seed) {
    FILE* f = fopen(dna_path, "rb");
    if (!f) return NULL;
    MorpheusDNA* dna = (MorpheusDNA*)malloc(sizeof(MorpheusDNA));
    if (!dna) { fclose(f); return NULL; }
    if (fread(dna, sizeof(MorpheusDNA), 1, f) != 1 ||
        dna->magic != DNA_MAGIC ||
        dna->version != FORMAT_VERSION ||
        dna->struct_size != (uint32_t)sizeof(MorpheusDNA)) {
        free(dna);
        fclose(f);
        return NULL;
    }
    fclose(f);

    MorpheusCore* m = core_create(dna->num_actions, seed);
    if (!m) { free(dna); return NULL; }
    m->curiosity_rate = dna->curiosity_rate;
    m->homeostasis_decay = dna->homeostasis_decay;
    m->surprise_thresh = dna->surprise_thresh;
    for (uint8_t act = 0; act < m->num_actions; act++) {
        for (int b = 0; b < SENSOR_BITS; b++) {
            m->l1_weights[act][b] = (int16_t)dna->innate_l1[act][b] * 4;
        }
    }
    memcpy(m->pred_weights, dna->innate_pred, sizeof(dna->innate_pred));
    memcpy(m->myelin, dna->innate_myelin, sizeof(dna->innate_myelin));
    free(dna);
    return m;
}

void population_step_omp(MorpheusCore** pop, int pop_size, const uint64_t* sensors, uint8_t* out_actions, bool self_supervised) {
    #pragma omp parallel for schedule(static)
    for (int i = 0; i < pop_size; i++) {
        out_actions[i] = core_step(pop[i], sensors, self_supervised);
    }
}

void population_evolve(MorpheusCore** pop, int pop_size) {
    int best_idx = 0;
    for (int i = 1; i < pop_size; i++) {
        if (pop[i]->lifetime_fitness > pop[best_idx]->lifetime_fitness) best_idx = i;
    }
    MorpheusCore* best = pop[best_idx];
    for (int i = 0; i < pop_size; i++) {
        if (i == best_idx) { best->lifetime_fitness *= 0.5f; continue; }
        memcpy(pop[i]->l1_weights, best->l1_weights, sizeof(best->l1_weights));
        memcpy(pop[i]->l1_lock, best->l1_lock, sizeof(best->l1_lock));
        memcpy(pop[i]->pred_weights, best->pred_weights, sizeof(best->pred_weights));
        memcpy(pop[i]->myelin, best->myelin, sizeof(best->myelin));
        pop[i]->curiosity_rate = (uint8_t)(2 + (fast_rand(pop[i]) % 20));
        pop[i]->surprise_thresh = (int16_t)(5 + (fast_rand(pop[i]) % 25));
        pop[i]->energy = 100.0f;
        pop[i]->prev_energy = 100.0f;
        pop[i]->lifetime_fitness = 0.0f;
    }
}

void core_stats(MorpheusCore* m, float* energy, float* pred_acc, uint64_t* l1, uint64_t* myelin, uint64_t* s2, uint64_t* babble) {
    *energy = m->energy;
    *pred_acc = m->avg_prediction_acc;
    *l1 = m->l1_hits;
    *myelin = m->myelin_hits;
    *s2 = m->sys2_ram_hits;
    *babble = m->babble_hits;
}