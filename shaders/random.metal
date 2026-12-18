#define PHILOX_W32_M0 0xD2511F53u
#define PHILOX_W32_M1 0xCD9E8D57u
#define PHILOX_KEY_A0 0x9E3779B9u
#define PHILOX_KEY_A1 0xBB67AE85u

// Correct structural 1-round mix matching Philox spec
static inline void philox_single_round(thread uint4& v, thread uint2& k) {
    uint hi0 = mulhi(v.x, PHILOX_W32_M0);
    uint lo0 = v.x * PHILOX_W32_M0;
    uint hi1 = mulhi(v.z, PHILOX_W32_M1);
    uint lo1 = v.z * PHILOX_W32_M1;
    v.x = hi1 ^ v.y ^ k.x;
    v.y = lo1;
    v.z = hi0 ^ v.w ^ k.y;
    v.w = lo0;
}

// 10-round Philox generator: seed maps to key, coordinate maps to counter
static inline uint4 mps_philox4x32(uint4 counter, uint2 key) {
    for (int i = 0; i < 10; ++i) {
        philox_single_round(counter, key);
        if (i < 9) {
            key.x += PHILOX_KEY_A0;
            key.y += PHILOX_KEY_A1;
        }
    }
    return counter;
}

// Exact PyTorch/cuRAND mapping from 32-bit int to (0, 1] uniform float
static inline float uint_to_uniform_float(uint32_t bits) {
    // 2.3283064e-10f is 1.0 / 2^32. Adding the half-lsb offset prevents 0.0f
    return (float)bits * 2.3283064e-10f + 1.1641532e-10f;
}

// Exact rational approximation math for PyTorch's inverse error function (erfinv)
inline float mps_erfinv(float x) {
    float w, p;
    w = -log((1.0f - x) * (1.0f + x));
    if (w < 5.000000f) {
        w = w - 2.500000f;
        p = 2.81022636e-08f;
        p = 3.43273939e-07f + p * w;
        p = -3.5233877e-06f + p * w;
        p = -4.39150654e-05f + p * w;
        p = 0.00021858087f + p * w;
        p = -0.00125372503f + p * w;
        p = -0.00417768164f + p * w;
        p = 0.246484658f + p * w;
        p = 1.50140941f + p * w;
    } else {
        w = sqrt(w) - 3.000000f;
        p = -0.000200214257f;
        p = 0.000100950558f + p * w;
        p = 0.00134934322f + p * w;
        p = -0.00367342844f + p * w;
        p = 0.00573950773f + p * w;
        p = -0.0076224613f + p * w;
        p = 0.00943887047f + p * w;
        p = 1.00167406f + p * w;
        p = 2.83297682f + p * w;
    }
    return p * x;
}

// Maps a uniform distribution float (0, 1) to standard normal Gaussian distribution via ICDF
inline float uniform_to_normal_icdf(float u) {
    // Transform from (0,1) into the (-1, 1) erfinv input domain space
    return M_SQRT2_F * mps_erfinv(2.0f * u - 1.0f);
}

kernel void h3_randn_f32(device float* inout            [[buffer(0)]],
                         constant uint& count           [[buffer(1)]],
                         constant uint64_t& seed        [[buffer(2)]],
                         constant uint64_t& seed_offset [[buffer(3)]],
                         constant float& amount         [[buffer(4)]],
                         uint gid                       [[thread_position_in_grid]]) {

    // Each thread natively computes 2 values using the twin properties of Box-Muller
    uint target_idx = gid * 4;
    if (target_idx >= count) return;
    // Separate lower and upper 32 bits of global sequential tracking
    ulong total_offset = seed_offset + (ulong)gid;
    uint4 counter;
    counter.x = (uint)(total_offset & 0xFFFFFFFFu);
    counter.y = (uint)(total_offset >> 32);
    counter.z = 0; // Can be assigned a secondary subsequence if necessary
    counter.w = 0;
    uint2 key;
    key.x = (uint)(seed & 0xFFFFFFFFu);
    key.y = (uint)(seed >> 32);
    // Grab 4 pseudorandom unsigned integers
    uint4 rand_bytes = mps_philox4x32(counter, key);
    // Compute and blend 4 consecutive elements into memory layout
    float outputs[4] = {
        uniform_to_normal_icdf(uint_to_uniform_float(rand_bytes.x)),
        uniform_to_normal_icdf(uint_to_uniform_float(rand_bytes.y)),
        uniform_to_normal_icdf(uint_to_uniform_float(rand_bytes.z)),
        uniform_to_normal_icdf(uint_to_uniform_float(rand_bytes.w))
    };
    // Blend
    for (int i = 0; i < 4; i++) {
        if (target_idx + i < count) {
            inout[target_idx + i] = ((1.0f - amount) * inout[target_idx + i]) + (amount * outputs[i]);
        }
    }
}

