#include "h3_gpu.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* K7 inc 29: 32 -> 48 — the small-c regression's two shapes register
 * eight tensors (four per shape x two shapes) on top of the 27 the
 * suite already owned. K7 inc 30: 48 -> 64 — the tap-pair regression's
 * four shapes register twenty (five per shape, the decline case
 * included). K7 inc 31: 64 -> 96 — the cin1k7 regression's six shapes
 * register twenty-three (five per accepting shape with bias, four
 * without, three per decline case; 81 total). */
enum { MAX_TENSORS = 96 };

typedef struct {
    h3_gpu *gpu;
    h3_gpu_tensor *owned[MAX_TENSORS];
    size_t count;
} test_context;

static void die(const char *message) {
    fprintf(stderr, "FAIL tests/test_audio_gpu.c: %s\n", message);
    exit(1);
}

static h3_gpu_tensor *own(test_context *test, h3_gpu_tensor *tensor) {
    if (!tensor || test->count == MAX_TENSORS) die("tensor allocation failed");
    test->owned[test->count++] = tensor;
    return tensor;
}

static void gpu_ok(test_context *test, int ok, const char *operation) {
    if (!ok) {
        fprintf(stderr, "FAIL tests/test_audio_gpu.c: %s: %s\n", operation,
                h3_gpu_error(test->gpu));
        exit(1);
    }
}

static void compare(h3_gpu_tensor *tensor, const float *expected, size_t count,
                    float tolerance, const char *label) {
    float *got = malloc(count * sizeof(*got));
    if (!got || !h3_gpu_tensor_read(tensor, got, count))
        die("cannot read result");
    float maximum = 0.0f;
    for (size_t index = 0; index < count; index++) {
        float error = fabsf(got[index] - expected[index]);
        if (error > maximum) maximum = error;
    }
    free(got);
    printf("audio primitive %-16s max abs %.7g\n", label, maximum);
    if (maximum > tolerance) die(label);
}

static void conv_reference(float *output, const float *input,
                           const float *weight, const float *bias, int length,
                           int input_channels, int output_channels, int kernel,
                           int padding, int dilation) {
    for (int time = 0; time < length; time++) {
        for (int out = 0; out < output_channels; out++) {
            float sum = bias[out];
            for (int k = 0; k < kernel; k++) {
                int source = time + k * dilation - padding;
                if (source < 0 || source >= length) continue;
                for (int in = 0; in < input_channels; in++) {
                    sum += input[source * input_channels + in] *
                           weight[(out * input_channels + in) * kernel + k];
                }
            }
            output[time * output_channels + out] = sum;
        }
    }
}

/* K7 inc 28: strided forward conv1d reference (cross-correlation, same
 * padding). Output length is the strided formula the native tile uses:
 * (length + 2*padding - dilation*(kernel-1) - 1)/stride + 1.
 * Weight is OIK [c_out][c_in][k], matching conv_reference. */
static void conv_strided_reference(float *output, const float *input,
                                   const float *weight, const float *bias,
                                   int length, int input_channels,
                                   int output_channels, int kernel, int stride,
                                   int padding, int dilation) {
    int output_length = (length + 2 * padding - dilation * (kernel - 1) - 1) /
                        stride + 1;
    for (int time = 0; time < output_length; time++) {
        for (int out = 0; out < output_channels; out++) {
            float sum = bias[out];
            for (int k = 0; k < kernel; k++) {
                int source = time * stride + k * dilation - padding;
                if (source < 0 || source >= length) continue;
                for (int in = 0; in < input_channels; in++) {
                    sum += input[source * input_channels + in] *
                           weight[(out * input_channels + in) * kernel + k];
                }
            }
            output[time * output_channels + out] = sum;
        }
    }
}

static float upsample_at(const float *input, const float *filter, int length,
                         int channels, int channel, int up_time) {
    int raw = up_time + 15;
    float result = 0.0f;
    for (int k = 0; k < 12; k++) {
        int numerator = raw - k;
        if (numerator < 0 || numerator % 2) continue;
        int source = numerator / 2 - 5;
        if (source < 0) source = 0;
        if (source >= length) source = length - 1;
        result += input[source * channels + channel] * 2.0f * filter[k];
    }
    return result;
}

static void activation_reference(float *output, const float *input,
                                 const float *alpha_log,
                                 const float *beta_log,
                                 const float *up_filter,
                                 const float *down_filter, int length,
                                 int channels) {
    for (int time = 0; time < length; time++) {
        for (int channel = 0; channel < channels; channel++) {
            float alpha = expf(alpha_log[channel]);
            float beta = expf(beta_log[channel]);
            float result = 0.0f;
            for (int k = 0; k < 12; k++) {
                int up_time = time * 2 + k - 5;
                if (up_time < 0) up_time = 0;
                if (up_time >= length * 2) up_time = length * 2 - 1;
                float value = upsample_at(input, up_filter, length, channels,
                                          channel, up_time);
                float sine = sinf(alpha * value);
                value += sine * sine / (beta + 1e-9f);
                result += value * down_filter[k];
            }
            output[time * channels + channel] = result;
        }
    }
}

int main(void) {
    test_context test = {0};
    char error[512];
    test.gpu = h3_gpu_create("h3_shaders.metal", error, sizeof(error));
    if (!test.gpu) die(error);

    const float input_values[] = {0.2f, -0.3f, 0.5f, 0.1f,
                                  -0.4f, 0.7f, 0.8f, -0.2f};
    const float vector_values[] = {
        0.2f, -0.1f, 0.3f, 0.4f, -0.5f, 0.6f,
        -0.2f, 0.7f, 0.1f, -0.4f, 0.3f, 0.5f,
    };
    const float magnitudes[] = {1.5f, 0.75f};
    float normalized[12];
    for (int outer = 0; outer < 2; outer++) {
        float square = 0.0f;
        for (int index = 0; index < 6; index++) {
            float value = vector_values[outer * 6 + index];
            square += value * value;
        }
        float scale = magnitudes[outer] / sqrtf(square);
        for (int index = 0; index < 6; index++)
            normalized[outer * 6 + index] =
                vector_values[outer * 6 + index] * scale;
    }

    float filter[12] = {0};
    filter[5] = filter[6] = 0.5f;
    const float alpha[] = {0.0f, 0.1f};
    const float beta[] = {0.0f, -0.2f};
    float activation_expected[8];
    activation_reference(activation_expected, input_values, alpha, beta,
                         filter, filter, 4, 2);
    const float right_values[] = {2.0f, -4.0f, 0.2f, 0.4f};
    float add_expected[4], clip_expected[4];
    for (int index = 0; index < 4; index++) {
        add_expected[index] = 0.25f * input_values[index] +
                              0.5f * right_values[index];
        clip_expected[index] = fminf(0.4f, fmaxf(-0.4f, add_expected[index]));
    }

    h3_gpu_tensor *input = own(&test, h3_gpu_tensor_load(
        test.gpu, input_values, 8, H3_GPU_F32));
    h3_gpu_tensor *vector = own(&test, h3_gpu_tensor_load(
        test.gpu, vector_values, 12, H3_GPU_F32));
    h3_gpu_tensor *magnitude = own(&test, h3_gpu_tensor_load(
        test.gpu, magnitudes, 2, H3_GPU_F32));
    h3_gpu_tensor *weight = own(&test, h3_gpu_tensor_new(test.gpu, 12,
                                                         H3_GPU_F32));
    h3_gpu_tensor *alpha_gpu = own(&test, h3_gpu_tensor_load(
        test.gpu, alpha, 2, H3_GPU_F32));
    h3_gpu_tensor *beta_gpu = own(&test, h3_gpu_tensor_load(
        test.gpu, beta, 2, H3_GPU_F32));
    h3_gpu_tensor *filter_gpu = own(&test, h3_gpu_tensor_load(
        test.gpu, filter, 12, H3_GPU_F32));
    h3_gpu_tensor *activated = own(&test, h3_gpu_tensor_new(test.gpu, 8,
                                                            H3_GPU_F32));
    h3_gpu_tensor *right = own(&test, h3_gpu_tensor_load(
        test.gpu, right_values, 4, H3_GPU_F32));
    h3_gpu_tensor *added = own(&test, h3_gpu_tensor_new(test.gpu, 4,
                                                        H3_GPU_F32));
    h3_gpu_tensor *clipped = own(&test, h3_gpu_tensor_new(test.gpu, 4,
                                                          H3_GPU_F32));

    gpu_ok(&test, h3_gpu_begin(test.gpu), "begin");
    gpu_ok(&test, h3_gpu_weight_norm(test.gpu, weight, vector, magnitude,
                                     2, 6), "weight norm");
    gpu_ok(&test, h3_gpu_alias_free_snake(
        test.gpu, activated, input, alpha_gpu, beta_gpu, filter_gpu,
        filter_gpu, 1, 4, 2), "alias-free SnakeBeta");
    gpu_ok(&test, h3_gpu_add_scaled(test.gpu, added, input, right,
                                    0.25f, 0.5f, 4), "scaled add");
    gpu_ok(&test, h3_gpu_clip(test.gpu, clipped, added, 4, -0.4f, 0.4f),
           "clip");
    gpu_ok(&test, h3_gpu_submit(test.gpu), "submit");

    compare(weight, normalized, 12, 2e-6f, "weight norm");
    compare(activated, activation_expected, 8, 2e-5f, "SnakeBeta");
    compare(added, add_expected, 4, 1e-7f, "scaled add");
    compare(clipped, clip_expected, 4, 1e-7f, "clip");

    /* K7 inc 27: dense conv1d regression (stride 1, kernel > 1, c_in >= 32).
     * Exercises pack_gemm + dense_f32 against the CPU reference. Minimal
     * dense-eligible shape: batch=1, length=32, c_in=32, c_out=32, k=3, pad=1,
     * dil=1. The weight is loaded in OIK layout [c_out][c_in][k], packed to
     * OKI [c_out][k][c_in] by h3_gpu_conv1d_pack_gemm_f32, then the dense
     * kernel reads the packed layout. */
    {
        const int dense_batch = 1, dense_length = 32, dense_cin = 32;
        const int dense_cout = 32, dense_kernel = 3, dense_pad = 1;
        const int dense_dil = 1;
        const int dense_in_count = dense_batch * dense_length * dense_cin;
        const int dense_weight_count = dense_cout * dense_cin * dense_kernel;
        const int dense_out_count = dense_batch * dense_length * dense_cout;

        /* Deterministic input: [batch][length][c_in] time-major. */
        float *dense_input = calloc(dense_in_count, sizeof(float));
        for (int i = 0; i < dense_in_count; i++)
            dense_input[i] = (float)((i * 13) % 101 - 50) / 100.0f;

        /* Weight in OIK layout [c_out][c_in][k] (PyTorch convention). */
        float *dense_weight_oik = calloc(dense_weight_count, sizeof(float));
        for (int n = 0; n < dense_cout; n++)
            for (int c = 0; c < dense_cin; c++)
                for (int k = 0; k < dense_kernel; k++)
                    dense_weight_oik[(n * dense_cin + c) * dense_kernel + k] =
                        (float)((n * 17 + c * 7 + k * 3) % 101 - 50) / 200.0f;

        /* Bias [c_out]. */
        float *dense_bias = calloc(dense_cout, sizeof(float));
        for (int n = 0; n < dense_cout; n++)
            dense_bias[n] = (float)((n * 5) % 11 - 5) / 50.0f;

        /* CPU reference (uses OIK weight layout). */
        float *dense_expected = calloc(dense_out_count, sizeof(float));
        conv_reference(dense_expected, dense_input, dense_weight_oik,
                       dense_bias, dense_length, dense_cin, dense_cout,
                       dense_kernel, dense_pad, dense_dil);

        /* GPU tensors. */
        h3_gpu_tensor *dense_input_gpu = own(
            &test, h3_gpu_tensor_load(test.gpu, dense_input, dense_in_count,
                                      H3_GPU_F32));
        h3_gpu_tensor *dense_weight_gpu = own(
            &test, h3_gpu_tensor_load(test.gpu, dense_weight_oik,
                                      dense_weight_count, H3_GPU_F32));
        h3_gpu_tensor *dense_bias_gpu = own(
            &test, h3_gpu_tensor_load(test.gpu, dense_bias, dense_cout,
                                      H3_GPU_F32));
        h3_gpu_tensor *dense_output = own(
            &test, h3_gpu_tensor_new(test.gpu, dense_out_count, H3_GPU_F32));

        /* Pack OIK → OKI for the dense kernel. */
        h3_gpu_tensor *dense_weight_packed = own(
            &test, h3_gpu_tensor_new(test.gpu, dense_weight_count, H3_GPU_F32));

        /* Dense conv1d dispatch: pack + conv in one begin/submit block. */
        gpu_ok(&test, h3_gpu_begin(test.gpu), "begin dense");
        gpu_ok(&test,
               h3_gpu_conv1d_pack_gemm_f32(test.gpu, dense_weight_packed,
                                           dense_weight_gpu, dense_cin,
                                           dense_cout, dense_kernel,
                                           dense_kernel),
               "conv1d pack gemm weight");
        gpu_ok(&test,
               h3_gpu_conv1d_dense_f32(
                   test.gpu, dense_output, dense_input_gpu,
                   dense_weight_packed, dense_bias_gpu, dense_batch,
                   dense_length, dense_cin, dense_cout, dense_kernel,
                   dense_pad, dense_dil),
               "conv1d dense f32");
        gpu_ok(&test, h3_gpu_submit(test.gpu), "submit dense");

        /* Read back and compare (tolerance 2e-5f for f32 accumulation). */
        float *dense_got = calloc(dense_out_count, sizeof(float));
        if (!dense_got || !h3_gpu_tensor_read(dense_output, dense_got,
                                              dense_out_count))
            die("conv1d dense readback");
        for (int i = 0; i < dense_out_count; i++) {
            float diff = fabsf(dense_got[i] - dense_expected[i]);
            if (diff > 2e-5f) {
                fprintf(stderr,
                        "FAIL tests/test_audio_gpu.c: conv1d dense: index %d "
                        "expected %.6f got %.6f (diff %.6e)\n",
                        i, dense_expected[i], dense_got[i], diff);
                exit(1);
            }
        }

        free(dense_input);
        free(dense_weight_oik);
        free(dense_bias);
        free(dense_expected);
        free(dense_got);
    }

    /* K7 inc 34: small-rows dense conv1d regression (rows < 32) — the
     * 5-frame still-image clip's decoder input pre-conv geometry:
     * batch=STEREO=2, length=audio_t=8, k=7, pad=3, c_out > 32 (the
     * m128n64 tile), rows = 16. The rows >= 32 floor was inc-27
     * graph-fallback routing; the graph retired in inc 32 and every
     * tap tile bounds-checks its M tail (clamped loads, guarded
     * stores), so tiny shapes are exact on the native route. Mirrors
     * the production call except c_in/c_out scale (32/64 vs 2048/1024
     * — the tile's ci loop and N tiling are scale-independent). */
    {
        const int tiny_batch = 2, tiny_length = 8, tiny_cin = 32;
        const int tiny_cout = 64, tiny_kernel = 7, tiny_pad = 3;
        const int tiny_dil = 1;
        const int tiny_in_count = tiny_batch * tiny_length * tiny_cin;
        const int tiny_weight_count = tiny_cout * tiny_cin * tiny_kernel;
        const int tiny_out_count = tiny_batch * tiny_length * tiny_cout;

        float *tiny_input = calloc(tiny_in_count, sizeof(float));
        for (int i = 0; i < tiny_in_count; i++)
            tiny_input[i] = (float)((i * 29) % 103 - 51) / 100.0f;

        float *tiny_weight_oik = calloc(tiny_weight_count, sizeof(float));
        for (int n = 0; n < tiny_cout; n++)
            for (int c = 0; c < tiny_cin; c++)
                for (int k = 0; k < tiny_kernel; k++)
                    tiny_weight_oik[(n * tiny_cin + c) * tiny_kernel + k] =
                        (float)((n * 19 + c * 11 + k * 5) % 103 - 51) / 200.0f;

        float *tiny_bias = calloc(tiny_cout, sizeof(float));
        for (int n = 0; n < tiny_cout; n++)
            tiny_bias[n] = (float)((n * 7) % 13 - 6) / 50.0f;

        /* CPU reference per batch slice (conv_reference is
         * batch-implicit: [length][c_in] in, [length][c_out] out). */
        float *tiny_expected = calloc(tiny_out_count, sizeof(float));
        for (int b = 0; b < tiny_batch; b++)
            conv_reference(tiny_expected + (size_t)b * tiny_length * tiny_cout,
                           tiny_input + (size_t)b * tiny_length * tiny_cin,
                           tiny_weight_oik, tiny_bias,
                           tiny_length, tiny_cin, tiny_cout,
                           tiny_kernel, tiny_pad, tiny_dil);

        h3_gpu_tensor *tiny_input_gpu = own(
            &test, h3_gpu_tensor_load(test.gpu, tiny_input, tiny_in_count,
                                      H3_GPU_F32));
        h3_gpu_tensor *tiny_weight_gpu = own(
            &test, h3_gpu_tensor_load(test.gpu, tiny_weight_oik,
                                      tiny_weight_count, H3_GPU_F32));
        h3_gpu_tensor *tiny_bias_gpu = own(
            &test, h3_gpu_tensor_load(test.gpu, tiny_bias, tiny_cout,
                                      H3_GPU_F32));
        h3_gpu_tensor *tiny_output = own(
            &test, h3_gpu_tensor_new(test.gpu, tiny_out_count, H3_GPU_F32));
        h3_gpu_tensor *tiny_weight_packed = own(
            &test, h3_gpu_tensor_new(test.gpu, tiny_weight_count,
                                     H3_GPU_F32));

        gpu_ok(&test, h3_gpu_begin(test.gpu), "begin dense small rows");
        gpu_ok(&test,
               h3_gpu_conv1d_pack_gemm_f32(test.gpu, tiny_weight_packed,
                                           tiny_weight_gpu, tiny_cin,
                                           tiny_cout, tiny_kernel,
                                           tiny_kernel),
               "conv1d pack gemm weight (small rows)");
        gpu_ok(&test,
               h3_gpu_conv1d_dense_f32(
                   test.gpu, tiny_output, tiny_input_gpu,
                   tiny_weight_packed, tiny_bias_gpu, tiny_batch,
                   tiny_length, tiny_cin, tiny_cout, tiny_kernel,
                   tiny_pad, tiny_dil),
               "conv1d dense f32 (small rows)");
        gpu_ok(&test, h3_gpu_submit(test.gpu), "submit dense small rows");

        float *tiny_got = calloc(tiny_out_count, sizeof(float));
        if (!tiny_got || !h3_gpu_tensor_read(tiny_output, tiny_got,
                                             tiny_out_count))
            die("conv1d dense small rows readback");
        for (int i = 0; i < tiny_out_count; i++) {
            float diff = fabsf(tiny_got[i] - tiny_expected[i]);
            if (diff > 2e-5f) {
                fprintf(stderr,
                        "FAIL tests/test_audio_gpu.c: conv1d dense small "
                        "rows: index %d expected %.6f got %.6f (diff %.6e)\n",
                        i, tiny_expected[i], tiny_got[i], diff);
                exit(1);
            }
        }

        free(tiny_input);
        free(tiny_weight_oik);
        free(tiny_bias);
        free(tiny_expected);
        free(tiny_got);
    }

    /* K7 inc 28: strided dense conv1d regression (stride > 1, kernel > 1,
     * c_in >= 32) — the encoder downsample surface. Exercises pack_gemm +
     * dense_strided_f32 against the strided CPU reference. Shape mirrors
     * down1 proportions small: batch=1, length=66, c_in=32, c_out=64,
     * k=4, stride=2, pad=1, dil=1 -> output_length 33 (rows 33; the
     * inc-34 removal of the rows floor leaves this shape's coverage
     * unchanged — it never sat near a bound that mattered).
     * Weight OIK [c_out][c_in][k] packed to OKI [c_out][k][c_in] (the
     * pack is stride-independent), then the strided kernel reads it. */
    {
        const int s_batch = 1, s_length = 66, s_cin = 32;
        const int s_cout = 64, s_kernel = 4, s_stride = 2, s_pad = 1;
        const int s_dil = 1;
        const int s_out_length = (s_length + 2 * s_pad -
                                  s_dil * (s_kernel - 1) - 1) / s_stride + 1;
        const int s_in_count = s_batch * s_length * s_cin;
        const int s_weight_count = s_cout * s_cin * s_kernel;
        const int s_out_count = s_batch * s_out_length * s_cout;

        float *s_input = calloc(s_in_count, sizeof(float));
        for (int i = 0; i < s_in_count; i++)
            s_input[i] = (float)((i * 13) % 101 - 50) / 100.0f;

        float *s_weight_oik = calloc(s_weight_count, sizeof(float));
        for (int n = 0; n < s_cout; n++)
            for (int c = 0; c < s_cin; c++)
                for (int k = 0; k < s_kernel; k++)
                    s_weight_oik[(n * s_cin + c) * s_kernel + k] =
                        (float)((n * 17 + c * 7 + k * 3) % 101 - 50) / 200.0f;

        float *s_bias = calloc(s_cout, sizeof(float));
        for (int n = 0; n < s_cout; n++)
            s_bias[n] = (float)((n * 5) % 11 - 5) / 50.0f;

        float *s_expected = calloc(s_out_count, sizeof(float));
        conv_strided_reference(s_expected, s_input, s_weight_oik, s_bias,
                               s_length, s_cin, s_cout, s_kernel, s_stride,
                               s_pad, s_dil);

        h3_gpu_tensor *s_input_gpu = own(
            &test, h3_gpu_tensor_load(test.gpu, s_input, s_in_count,
                                      H3_GPU_F32));
        h3_gpu_tensor *s_weight_gpu = own(
            &test, h3_gpu_tensor_load(test.gpu, s_weight_oik,
                                      s_weight_count, H3_GPU_F32));
        h3_gpu_tensor *s_bias_gpu = own(
            &test, h3_gpu_tensor_load(test.gpu, s_bias, s_cout, H3_GPU_F32));
        h3_gpu_tensor *s_output = own(
            &test, h3_gpu_tensor_new(test.gpu, s_out_count, H3_GPU_F32));
        h3_gpu_tensor *s_weight_packed = own(
            &test, h3_gpu_tensor_new(test.gpu, s_weight_count, H3_GPU_F32));

        gpu_ok(&test, h3_gpu_begin(test.gpu), "begin strided");
        gpu_ok(&test,
               h3_gpu_conv1d_pack_gemm_f32(test.gpu, s_weight_packed,
                                           s_weight_gpu, s_cin, s_cout,
                                           s_kernel, s_kernel),
               "conv1d pack gemm weight (strided)");
        gpu_ok(&test,
               h3_gpu_conv1d_dense_strided_f32(
                   test.gpu, s_output, s_input_gpu, s_weight_packed,
                   s_bias_gpu, s_batch, s_length, s_cin, s_cout, s_kernel,
                   s_stride, s_pad, s_dil),
               "conv1d dense strided f32");
        gpu_ok(&test, h3_gpu_submit(test.gpu), "submit strided");

        float *s_got = calloc(s_out_count, sizeof(float));
        if (!s_got || !h3_gpu_tensor_read(s_output, s_got, s_out_count))
            die("conv1d strided readback");
        for (int i = 0; i < s_out_count; i++) {
            float diff = fabsf(s_got[i] - s_expected[i]);
            if (diff > 2e-5f) {
                fprintf(stderr,
                        "FAIL tests/test_audio_gpu.c: conv1d strided: index %d "
                        "expected %.6f got %.6f (diff %.6e)\n",
                        i, s_expected[i], s_got[i], diff);
                exit(1);
            }
        }

        free(s_input);
        free(s_weight_oik);
        free(s_bias);
        free(s_expected);
        free(s_got);
    }

    /* K7 inc 29: small-c conv1d regression (decoder stage 6 residual
     * shapes — square c_in = c_out = 8, dilated, stride 1) —
     * h3_gpu_conv1d_thin_f32's small-c tail against the stride-1 CPU
     * reference. batch=2 exercises the per-batch threadgroup axis and
     * both lengths straddle a 256-tile boundary (tail threads drop).
     * The weight stays OIK — this path never packs. Shape 2 drops the
     * bias to cover the has_bias=0 init (the reference gets a zeroed
     * bias; conv_reference reads bias[out] unconditionally). The third
     * case asserts the c_in == 16 shapes decline at THIS entry (stage 5
     * rides the tap-pair dense tile at inc 30 — the thin gate must not
     * admit them). */
    {
        static const struct {
            int cin, cout, kernel, pad, dil, length, batch;
            int has_bias;
            int expect_decline;
        } sc_shapes[3] = {
            /* stage 6 proportions, k=7 dil=3 — length 300 -> output
             * 300 (2 tiles: 256 + a 44-thread tail). */
            {8, 8, 7, 9, 3, 300, 2, 1, 0},
            /* stage 6 proportions, k=11 dil=5 — length 290 -> output
             * 290 (2 tiles: 256 + a 34-thread tail), the max halo
             * (span 50) the entry's gate allows in practice. */
            {8, 8, 11, 25, 5, 290, 2, 0, 0},
            /* stage 5 proportions: c = 16 must decline here (the
             * tap-pair dense entry owns it at inc 30). */
            {16, 16, 7, 9, 3, 300, 2, 1, 1},
        };
        for (int s = 0; s < 3; s++) {
            const int sc_length = sc_shapes[s].length;
            const int sc_cin = sc_shapes[s].cin;
            const int sc_cout = sc_shapes[s].cout;
            const int sc_kernel = sc_shapes[s].kernel;
            const int sc_pad = sc_shapes[s].pad;
            const int sc_dil = sc_shapes[s].dil;
            const int sc_batch = sc_shapes[s].batch;
            const int sc_out_length =
                sc_length + 2 * sc_pad - sc_dil * (sc_kernel - 1);
            const int sc_in_count = sc_batch * sc_length * sc_cin;
            const int sc_weight_count = sc_cout * sc_cin * sc_kernel;
            const int sc_out_count = sc_batch * sc_out_length * sc_cout;

            float *sc_input = calloc(sc_in_count, sizeof(float));
            for (int i = 0; i < sc_in_count; i++)
                sc_input[i] = (float)((i * 13) % 101 - 50) / 100.0f;

            float *sc_weight = calloc(sc_weight_count, sizeof(float));
            for (int n = 0; n < sc_cout; n++)
                for (int c = 0; c < sc_cin; c++)
                    for (int k = 0; k < sc_kernel; k++)
                        sc_weight[(n * sc_cin + c) * sc_kernel + k] =
                            (float)((n * 17 + c * 7 + k * 3) % 101 - 50) /
                            200.0f;

            float *sc_bias = calloc(sc_cout, sizeof(float));
            /* calloc zeroes it; the no-bias shape keeps the zeros so
             * the reference (which reads bias[out] unconditionally)
             * matches the GPU's has_bias=0 init. */
            if (sc_shapes[s].has_bias)
                for (int n = 0; n < sc_cout; n++)
                    sc_bias[n] = (float)((n * 5) % 11 - 5) / 50.0f;

            h3_gpu_tensor *sc_input_gpu = own(
                &test, h3_gpu_tensor_load(test.gpu, sc_input, sc_in_count,
                                          H3_GPU_F32));
            h3_gpu_tensor *sc_weight_gpu = own(
                &test, h3_gpu_tensor_load(test.gpu, sc_weight,
                                          sc_weight_count, H3_GPU_F32));
            h3_gpu_tensor *sc_bias_gpu = own(
                &test, h3_gpu_tensor_load(test.gpu, sc_bias, sc_cout,
                                          H3_GPU_F32));
            h3_gpu_tensor *sc_output = own(
                &test, h3_gpu_tensor_new(test.gpu, sc_out_count, H3_GPU_F32));

            gpu_ok(&test, h3_gpu_begin(test.gpu), "begin small-c");
            int ok = h3_gpu_conv1d_thin_f32(
                test.gpu, sc_output, sc_input_gpu, sc_weight_gpu,
                sc_shapes[s].has_bias ? sc_bias_gpu : NULL,
                sc_batch, sc_length, sc_cin, sc_cout, sc_kernel,
                sc_pad, sc_dil);
            if (sc_shapes[s].expect_decline) {
                if (ok) {
                    fprintf(stderr, "FAIL tests/test_audio_gpu.c: conv1d "
                            "small-c shape %d: c_in=%d must decline\n",
                            s, sc_cin);
                    exit(1);
                }
            } else {
                gpu_ok(&test, ok, "conv1d thin small-c f32");
            }
            gpu_ok(&test, h3_gpu_submit(test.gpu), "submit small-c");
            if (sc_shapes[s].expect_decline) {
                free(sc_input); free(sc_weight); free(sc_bias);
                continue;
            }

            float *sc_expected = calloc(sc_out_count, sizeof(float));
            for (int b = 0; b < sc_batch; b++)
                conv_reference(sc_expected +
                                   (size_t)b * sc_out_length * sc_cout,
                               sc_input + (size_t)b * sc_length * sc_cin,
                               sc_weight, sc_bias, sc_length, sc_cin, sc_cout,
                               sc_kernel, sc_pad, sc_dil);

            float *sc_got = calloc(sc_out_count, sizeof(float));
            if (!sc_got ||
                !h3_gpu_tensor_read(sc_output, sc_got, sc_out_count))
                die("conv1d small-c readback");
            for (int i = 0; i < sc_out_count; i++) {
                float diff = fabsf(sc_got[i] - sc_expected[i]);
                if (diff > 2e-5f) {
                    fprintf(stderr,
                            "FAIL tests/test_audio_gpu.c: conv1d small-c "
                            "shape %d: index %d expected %.6f got %.6f "
                            "(diff %.6e)\n",
                            s, i, sc_expected[i], sc_got[i], diff);
                    exit(1);
                }
            }

            free(sc_input);
            free(sc_weight);
            free(sc_bias);
            free(sc_expected);
            free(sc_got);
        }
    }

    /* K7 inc 30: tap-pair dense conv1d regression (decoder stage 5
     * residual shapes — c_in == c_out == 16, stride 1, dilated) —
     * pack_gemm + dense_f32's tap-pair m256n16 tile against the
     * stride-1 CPU reference. batch=2 exercises the per-batch row axis and both
     * lengths straddle 256-row M tiles (tail rows clamp + drop). Shape
     * 2 drops the bias (has_bias=0 init). Shape 3 asserts the entry
     * declines c_out != 16 at c_in = 16 (the masked gate is exact:
     * c_in == 16 && c_out == 16 && stride == 1).
     * K7 n8 route: shapes 4-6 are the stage-6 c_in == c_out == 8
     * residuals on the quad-tap n8 tile — the pack zero-pads to
     * align4(kernel) taps (ksize_pad) and the dense entry's c8 gate
     * routes them; the CPU reference reads the tight OIK weight. */
    {
        static const struct {
            int cin, cout, kernel, pad, dil, length, batch;
            int has_bias;
            int expect_decline;
        } mk_shapes[7] = {
            /* stage 5 proportions, k=3 dil=1 — the minimal pair case
             * (1 pair block + 1 masked tail block); length 300 ->
             * output 300, rows 600 (per batch: 256 + 44-row tail). */
            {16, 16, 3, 1, 1, 300, 2, 1, 0},
            /* stage 5 proportions, k=7 dil=3 — length 300 -> output
             * 300, rows 600 (3 tiles: 256 + 256 + 88-row tail). */
            {16, 16, 7, 9, 3, 300, 2, 1, 0},
            /* stage 5 proportions, k=11 dil=5 — length 290 -> output
             * 290, rows 580 (3 tiles: 256 + 256 + 68-row tail). */
            {16, 16, 11, 25, 5, 290, 2, 0, 0},
            /* c_in = 16 with c_out = 32: the masked gate declines
             * (c_in % 32 != 0 and not the masked shape). */
            {16, 32, 3, 1, 1, 300, 1, 1, 1},
            /* K7 n8 route: stage 6 proportions, c_in = c_out = 8 —
             * the quad-tap n8 tile, zero-padded pack. k=3 dil=1
             * (pads to 4 taps). */
            {8, 8, 3, 1, 1, 300, 2, 1, 0},
            /* stage 6, k=7 dil=3 (pads to 8 taps). */
            {8, 8, 7, 9, 3, 300, 2, 0, 0},
            /* stage 6, k=11 dil=5 (pads to 12 taps). */
            {8, 8, 11, 25, 5, 290, 2, 1, 0},
        };
        for (int s = 0; s < 7; s++) {
            const int mk_length = mk_shapes[s].length;
            const int mk_cin = mk_shapes[s].cin;
            const int mk_cout = mk_shapes[s].cout;
            const int mk_kernel = mk_shapes[s].kernel;
            const int mk_pad = mk_shapes[s].pad;
            const int mk_dil = mk_shapes[s].dil;
            const int mk_batch = mk_shapes[s].batch;
            const int mk_out_length =
                mk_length + 2 * mk_pad - mk_dil * (mk_kernel - 1);
            const int mk_in_count = mk_batch * mk_length * mk_cin;
            /* K7 n8 route: the c8 shapes pack zero-padded to
             * align4(kernel) taps; every other shape packs tight. */
            const int mk_pad_taps = (mk_cin == 8 && mk_cout == 8)
                                        ? ((mk_kernel + 3) & ~3)
                                        : mk_kernel;
            const int mk_oik_count = mk_cout * mk_cin * mk_kernel;
            const int mk_packed_count = mk_cout * mk_cin * mk_pad_taps;
            const int mk_out_count = mk_batch * mk_out_length * mk_cout;

            float *mk_input = calloc(mk_in_count, sizeof(float));
            for (int i = 0; i < mk_in_count; i++)
                mk_input[i] = (float)((i * 13) % 101 - 50) / 100.0f;

            float *mk_weight_oik = calloc(mk_oik_count, sizeof(float));
            for (int n = 0; n < mk_cout; n++)
                for (int c = 0; c < mk_cin; c++)
                    for (int k = 0; k < mk_kernel; k++)
                        mk_weight_oik[(n * mk_cin + c) * mk_kernel + k] =
                            (float)((n * 17 + c * 7 + k * 3) % 101 - 50) /
                            200.0f;

            float *mk_bias = calloc(mk_cout, sizeof(float));
            if (mk_shapes[s].has_bias)
                for (int n = 0; n < mk_cout; n++)
                    mk_bias[n] = (float)((n * 5) % 11 - 5) / 50.0f;

            h3_gpu_tensor *mk_input_gpu = own(
                &test, h3_gpu_tensor_load(test.gpu, mk_input, mk_in_count,
                                          H3_GPU_F32));
            h3_gpu_tensor *mk_weight_gpu = own(
                &test, h3_gpu_tensor_load(test.gpu, mk_weight_oik,
                                          mk_oik_count, H3_GPU_F32));
            h3_gpu_tensor *mk_bias_gpu = own(
                &test, h3_gpu_tensor_load(test.gpu, mk_bias, mk_cout,
                                          H3_GPU_F32));
            h3_gpu_tensor *mk_output = own(
                &test, h3_gpu_tensor_new(test.gpu, mk_out_count, H3_GPU_F32));
            h3_gpu_tensor *mk_weight_packed = own(
                &test, h3_gpu_tensor_new(test.gpu, mk_packed_count,
                                         H3_GPU_F32));

            gpu_ok(&test, h3_gpu_begin(test.gpu), "begin masked");
            gpu_ok(&test,
                   h3_gpu_conv1d_pack_gemm_f32(test.gpu, mk_weight_packed,
                                               mk_weight_gpu, mk_cin,
                                               mk_cout, mk_kernel,
                                               mk_pad_taps),
                   "conv1d pack gemm weight (masked)");
            int ok = h3_gpu_conv1d_dense_f32(
                test.gpu, mk_output, mk_input_gpu, mk_weight_packed,
                mk_shapes[s].has_bias ? mk_bias_gpu : NULL, mk_batch,
                mk_length, mk_cin, mk_cout, mk_kernel, mk_pad, mk_dil);
            if (mk_shapes[s].expect_decline) {
                if (ok) {
                    fprintf(stderr, "FAIL tests/test_audio_gpu.c: conv1d "
                            "masked shape %d: c_in=%d c_out=%d must decline\n",
                            s, mk_cin, mk_cout);
                    exit(1);
                }
            } else {
                gpu_ok(&test, ok, "conv1d dense masked f32");
            }
            gpu_ok(&test, h3_gpu_submit(test.gpu), "submit masked");
            if (mk_shapes[s].expect_decline) {
                free(mk_input); free(mk_weight_oik); free(mk_bias);
                continue;
            }

            float *mk_expected = calloc(mk_out_count, sizeof(float));
            for (int b = 0; b < mk_batch; b++)
                conv_reference(mk_expected +
                                   (size_t)b * mk_out_length * mk_cout,
                               mk_input + (size_t)b * mk_length * mk_cin,
                               mk_weight_oik, mk_bias, mk_length, mk_cin,
                               mk_cout, mk_kernel, mk_pad, mk_dil);

            float *mk_got = calloc(mk_out_count, sizeof(float));
            if (!mk_got ||
                !h3_gpu_tensor_read(mk_output, mk_got, mk_out_count))
                die("conv1d masked readback");
            for (int i = 0; i < mk_out_count; i++) {
                float diff = fabsf(mk_got[i] - mk_expected[i]);
                if (diff > 2e-5f) {
                    fprintf(stderr,
                            "FAIL tests/test_audio_gpu.c: conv1d masked "
                            "shape %d: index %d expected %.6f got %.6f "
                            "(diff %.6e)\n",
                            s, i, mk_expected[i], mk_got[i], diff);
                    exit(1);
                }
            }

            free(mk_input);
            free(mk_weight_oik);
            free(mk_bias);
            free(mk_expected);
            free(mk_got);
        }
    }

    /* K7 inc 31: encoder_in cin1k7 regression (the encoder's initial
     * 1->64 k7 pad-3 conv — the last conv1d surface to leave
     * MPSGraph) — pack_cin1 + conv1d_cin1k7 against the stride-1 CPU
     * reference (the reference reads the OIK weight; the entry reads
     * the tap-major pack, so the pair is tested together, exactly as
     * load_normalized_conv / normalize_conv wire them). batch=2
     * exercises the per-batch threadgroup axis; shape 1's length
     * straddles the 8-position chunk boundary (the M tail drops past
     * the output end); shape 0 also asserts the pack's permutation
     * directly. The decline cases assert the entry's exact gates
     * (padding == 3 baked in the kernel, c_out % 4, length % 4). */
    {
        static const struct {
            int cout, pad, length, batch;
            int has_bias;
            int expect_decline;
        } ck_shapes[6] = {
            /* production proportions (encoder.block.0): 1->64, k7,
             * pad 3, length a multiple of HOP_LENGTH. */
            {64, 3, 800, 2, 1, 0},
            /* M tail: length % 8 != 0 but % 4 == 0 — the last
             * position tile drops past the output end. */
            {64, 3, 1004, 2, 0, 0},
            /* small c_out (o_blocks = 2). */
            {8, 3, 16, 1, 1, 0},
            /* c_out % 4 != 0 declines. */
            {66, 3, 800, 1, 1, 1},
            /* length % 4 != 0 declines (batch row base unaligned). */
            {64, 3, 801, 1, 1, 1},
            /* padding != 3 declines (the kernel bakes the pad-3
             * window offset). */
            {64, 1, 800, 1, 1, 1},
        };
        for (int s = 0; s < 6; s++) {
            const int ck_cout = ck_shapes[s].cout;
            const int ck_pad = ck_shapes[s].pad;
            const int ck_length = ck_shapes[s].length;
            const int ck_batch = ck_shapes[s].batch;
            const int ck_out_length = ck_length + 2 * ck_pad - 6;
            const int ck_in_count = ck_batch * ck_length;
            const int ck_weight_count = ck_cout * 7;
            const int ck_out_count = ck_batch * ck_out_length * ck_cout;

            float *ck_input = calloc(ck_in_count, sizeof(float));
            for (int i = 0; i < ck_in_count; i++)
                ck_input[i] = (float)((i * 37) % 201 - 100) / 200.0f;

            float *ck_weight_oik = calloc(ck_weight_count, sizeof(float));
            for (int n = 0; n < ck_cout; n++)
                for (int k = 0; k < 7; k++)
                    ck_weight_oik[n * 7 + k] =
                        (float)((n * 53 + k * 7) % 201 - 100) / 400.0f;

            float *ck_bias = calloc(ck_cout, sizeof(float));
            /* calloc zeroes it; the no-bias shape keeps the zeros so
             * the reference (which reads bias[out] unconditionally)
             * matches the GPU's has_bias=0 init. */
            if (ck_shapes[s].has_bias)
                for (int n = 0; n < ck_cout; n++)
                    ck_bias[n] = (float)((n * 11) % 61 - 30) / 100.0f;

            h3_gpu_tensor *ck_input_gpu = own(
                &test, h3_gpu_tensor_load(test.gpu, ck_input, ck_in_count,
                                          H3_GPU_F32));
            h3_gpu_tensor *ck_weight_gpu = own(
                &test, h3_gpu_tensor_load(test.gpu, ck_weight_oik,
                                          ck_weight_count, H3_GPU_F32));
            h3_gpu_tensor *ck_output = own(
                &test, h3_gpu_tensor_new(test.gpu, ck_out_count, H3_GPU_F32));

            if (ck_shapes[s].expect_decline) {
                gpu_ok(&test, h3_gpu_begin(test.gpu), "begin cin1k7");
                int ok = h3_gpu_conv1d_cin1k7_f32(
                    test.gpu, ck_output, ck_input_gpu, ck_weight_gpu, NULL,
                    ck_batch, ck_length, ck_cout, ck_pad);
                if (ok) {
                    fprintf(stderr, "FAIL tests/test_audio_gpu.c: conv1d "
                            "cin1k7 shape %d: c_out=%d pad=%d length=%d must "
                            "decline\n", s, ck_cout, ck_pad, ck_length);
                    exit(1);
                }
                gpu_ok(&test, h3_gpu_submit(test.gpu), "submit cin1k7 decline");
                free(ck_input); free(ck_weight_oik); free(ck_bias);
                continue;
            }

            h3_gpu_tensor *ck_weight_packed = own(
                &test, h3_gpu_tensor_new(test.gpu, ck_weight_count,
                                         H3_GPU_F32));
            h3_gpu_tensor *ck_bias_gpu = ck_shapes[s].has_bias
                ? own(&test, h3_gpu_tensor_load(test.gpu, ck_bias, ck_cout,
                                                H3_GPU_F32))
                : NULL;

            gpu_ok(&test, h3_gpu_begin(test.gpu), "begin cin1k7 pack");
            gpu_ok(&test,
                   h3_gpu_conv1d_pack_cin1_f32(test.gpu, ck_weight_packed,
                                               ck_weight_gpu, ck_cout, 7),
                   "conv1d pack cin1 weight");
            gpu_ok(&test,
                   h3_gpu_conv1d_cin1k7_f32(
                       test.gpu, ck_output, ck_input_gpu, ck_weight_packed,
                       ck_bias_gpu, ck_batch, ck_length, ck_cout, ck_pad),
                   "conv1d cin1k7 f32");
            gpu_ok(&test, h3_gpu_submit(test.gpu), "submit cin1k7");

            /* The pack's permutation, directly (shape 0): packed
             * [k][c_out] element (t, n) == OIK [c_out][1][k] element
             * (n, t). Exact — the pack is a pure permute. */
            if (s == 0) {
                float *ck_packed = calloc(ck_weight_count, sizeof(float));
                if (!ck_packed ||
                    !h3_gpu_tensor_read(ck_weight_packed, ck_packed,
                                        ck_weight_count))
                    die("cin1k7 pack readback");
                for (int n = 0; n < ck_cout; n++)
                    for (int k = 0; k < 7; k++) {
                        if (ck_packed[k * ck_cout + n] !=
                            ck_weight_oik[n * 7 + k]) {
                            fprintf(stderr,
                                    "FAIL tests/test_audio_gpu.c: cin1k7 "
                                    "pack: [k=%d][n=%d] expected %.6f got "
                                    "%.6f\n", k, n,
                                    ck_weight_oik[n * 7 + k],
                                    ck_packed[k * ck_cout + n]);
                            exit(1);
                        }
                    }
                free(ck_packed);
            }

            float *ck_expected = calloc(ck_out_count, sizeof(float));
            for (int b = 0; b < ck_batch; b++)
                conv_reference(ck_expected +
                                   (size_t)b * ck_out_length * ck_cout,
                               ck_input + (size_t)b * ck_length,
                               ck_weight_oik, ck_bias, ck_length, 1, ck_cout,
                               7, ck_pad, 1);

            float *ck_got = calloc(ck_out_count, sizeof(float));
            if (!ck_got ||
                !h3_gpu_tensor_read(ck_output, ck_got, ck_out_count))
                die("cin1k7 readback");
            for (int i = 0; i < ck_out_count; i++) {
                float diff = fabsf(ck_got[i] - ck_expected[i]);
                if (diff > 2e-5f) {
                    fprintf(stderr,
                            "FAIL tests/test_audio_gpu.c: conv1d cin1k7 "
                            "shape %d: index %d expected %.6f got %.6f "
                            "(diff %.6e)\n",
                            s, i, ck_expected[i], ck_got[i], diff);
                    exit(1);
                }
            }

            free(ck_input);
            free(ck_weight_oik);
            free(ck_bias);
            free(ck_expected);
            free(ck_got);
        }
    }

    for (size_t index = 0; index < test.count; index++)
        h3_gpu_tensor_free(test.owned[index]);
    h3_gpu_free(test.gpu);
    puts("ok: native AudioVAE Metal primitives match host references");
    return 0;
}
