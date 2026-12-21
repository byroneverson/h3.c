struct linear_args {
    uint rows;
    uint input_dim;
    uint output_dim;
    uint has_bias;
};

// K4a: FC1+SwiGLU fused epilogue (linear_tile.metal). output_dim is
// the SwiGLU output width (FFN); the fc1 weight carries 2*output_dim
// rows (gate half + up half) and the kernel writes rows*output_dim.
struct linear_swiglu_args {
    uint rows;
    uint input_dim;
    uint output_dim;
};

struct int8_quant_args {
    uint rows;
    uint columns;
    float clip;
};

struct int8_head_major_quant_args {
    uint rows;
    uint padded_rows;
    uint heads;
    uint head_dim;
    float clip;
};

struct int8_group_quant_args {
    uint rows;
    uint columns;
    uint group_size;
    uint groups;
};

// K7 inc 18: native conv3d. NDHWC input (caller-padded), weight in
// [c_in][kt][kh][kw][c_out] (co-fastest so the c_out register strip
// coalesces), groups=1, stride sd/sh/sw. c_out must be a multiple of the
// kernel's register strip (8).
struct conv3d_args {
    uint batch;
    uint depth_in, height_in, width_in;
    uint depth_out, height_out, width_out;
    uint c_in, c_out;
    uint kt, kh, kw;
    uint sd, sh, sw;
    uint has_bias;
    uint dd, dh, dw;   // dilation (1 = dense; entry normalizes 0 -> 1)
};


struct h3_gate_adaln_args {
    uint rows;
    uint width;
    uint slots;
    uint gate_slot;
    uint shift_slot;
    uint scale_slot;
    float epsilon;
};

