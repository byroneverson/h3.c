
inline float h3_bf16_to_f32(ushort value) {
    return as_type<float>(uint(value) << 16);
}

inline ushort h3_f32_to_bf16(float value) {
    uint bits = as_type<uint>(value);
    bits += 0x7fffu + ((bits >> 16) & 1u);
    return ushort(bits >> 16);
}

inline float4 h3_bf16x4_to_f32(ushort4 value) {
    return as_type<float4>(uint4(value) << 16);
}

inline ushort4 h3_f32x4_to_bf16(float4 value) {
    uint4 bits = as_type<uint4>(value);
    bits += uint4(0x7fffu) + ((bits >> 16) & uint4(1u));
    return ushort4(bits >> 16);
}

inline half h3_bf16_to_f16(ushort value) {
    return half(as_type<float>(uint(value) << 16));
}

inline ushort h3_f16_to_bf16(half value) {
    uint bits = as_type<uint>(float(value));
    bits += 0x7fffu + ((bits >> 16) & 1u);
    return ushort(bits >> 16);
}

