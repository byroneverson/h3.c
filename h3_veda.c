#include "h3_veda.h"

#include "h3_safetensors.h"

#include <errno.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* ------------------------------------------------------------------ */
/* Errors                                                              */

static void veda_fail(char *error, size_t error_size, const char *message) {
    if (error && error_size) snprintf(error, error_size, "%s", message);
}

static void veda_failf(char *error, size_t error_size, const char *format,
                       const char *value) {
    if (error && error_size) snprintf(error, error_size, format, value);
}

/* ------------------------------------------------------------------ */
/* A minimal JSON reader for the bundle's embedded "plans" object.     */
/* Same grammar rules as the safetensors header reader, scoped to the  */
/* plan schema so this stays dependency-free.                          */

typedef struct {
    const char *at;
    const char *end;
    char *error;
    size_t error_size;
} vj_cursor;

static int vj_fail(vj_cursor *cursor, const char *message) {
    veda_fail(cursor->error, cursor->error_size, message);
    return 0;
}

static void vj_ws(vj_cursor *cursor) {
    while (cursor->at < cursor->end &&
           (*cursor->at == ' ' || *cursor->at == '\n' ||
            *cursor->at == '\r' || *cursor->at == '\t')) cursor->at++;
}

static int vj_take(vj_cursor *cursor, char expected) {
    vj_ws(cursor);
    if (cursor->at >= cursor->end || *cursor->at != expected) {
        return vj_fail(cursor, "malformed Veda tile-plan JSON");
    }
    cursor->at++;
    return 1;
}

static char *vj_string(vj_cursor *cursor) {
    vj_ws(cursor);
    if (cursor->at >= cursor->end || *cursor->at != '"') {
        vj_fail(cursor, "expected JSON string in Veda tile plans");
        return NULL;
    }
    cursor->at++;
    size_t maximum = (size_t)(cursor->end - cursor->at);
    char *result = malloc(maximum + 1);
    if (!result) {
        vj_fail(cursor, "out of memory parsing Veda tile plans");
        return NULL;
    }
    size_t length = 0;
    while (cursor->at < cursor->end && *cursor->at != '"') {
        unsigned char value = (unsigned char)*cursor->at++;
        if (value == '\\') {
            if (cursor->at >= cursor->end) goto malformed;
            value = (unsigned char)*cursor->at++;
            switch (value) {
                case '"': result[length++] = '"'; break;
                case '\\': result[length++] = '\\'; break;
                case '/': result[length++] = '/'; break;
                case 'b': result[length++] = '\b'; break;
                case 'f': result[length++] = '\f'; break;
                case 'n': result[length++] = '\n'; break;
                case 'r': result[length++] = '\r'; break;
                case 't': result[length++] = '\t'; break;
                default: goto malformed;
            }
        } else {
            if (value < 0x20) goto malformed;
            result[length++] = (char)value;
        }
    }
    if (cursor->at >= cursor->end) goto malformed;
    cursor->at++;
    result[length] = '\0';
    return result;

malformed:
    free(result);
    vj_fail(cursor, "malformed JSON string in Veda tile plans");
    return NULL;
}

static int vj_uint(vj_cursor *cursor, uint64_t *result) {
    vj_ws(cursor);
    if (cursor->at >= cursor->end || *cursor->at < '0' || *cursor->at > '9') {
        return vj_fail(cursor, "expected unsigned integer in Veda tile plans");
    }
    uint64_t value = 0;
    while (cursor->at < cursor->end && *cursor->at >= '0' && *cursor->at <= '9') {
        unsigned digit = (unsigned)(*cursor->at - '0');
        if (value > (UINT64_MAX - digit) / 10) {
            return vj_fail(cursor, "integer overflow in Veda tile plans");
        }
        value = value * 10 + digit;
        cursor->at++;
    }
    *result = value;
    return 1;
}

static int vj_skip(vj_cursor *cursor);

static int vj_skip_compound(vj_cursor *cursor, char open, char close) {
    if (!vj_take(cursor, open)) return 0;
    vj_ws(cursor);
    if (cursor->at < cursor->end && *cursor->at == close) {
        cursor->at++;
        return 1;
    }
    for (;;) {
        if (open == '{') {
            char *key = vj_string(cursor);
            if (!key) return 0;
            free(key);
            if (!vj_take(cursor, ':')) return 0;
        }
        if (!vj_skip(cursor)) return 0;
        vj_ws(cursor);
        if (cursor->at >= cursor->end) return vj_fail(cursor, "unterminated JSON value");
        if (*cursor->at == close) {
            cursor->at++;
            return 1;
        }
        if (*cursor->at++ != ',') return vj_fail(cursor, "expected JSON comma");
    }
}

static int vj_skip(vj_cursor *cursor) {
    vj_ws(cursor);
    if (cursor->at >= cursor->end) return vj_fail(cursor, "missing JSON value");
    if (*cursor->at == '"') {
        char *value = vj_string(cursor);
        if (!value) return 0;
        free(value);
        return 1;
    }
    if (*cursor->at == '{') return vj_skip_compound(cursor, '{', '}');
    if (*cursor->at == '[') return vj_skip_compound(cursor, '[', ']');
    const char *start = cursor->at;
    while (cursor->at < cursor->end && *cursor->at != ',' &&
           *cursor->at != '}' && *cursor->at != ']' &&
           *cursor->at != ' ' && *cursor->at != '\n' &&
           *cursor->at != '\r' && *cursor->at != '\t') cursor->at++;
    if (cursor->at == start) return vj_fail(cursor, "invalid JSON scalar");
    return 1;
}

/* ------------------------------------------------------------------ */
/* Tile shapes and plans                                               */

int h3_veda_tile_shape_parse(const char *text, h3_veda_tile_shape *shape) {
    if (!text || !shape) return 0;
    char *end;
    unsigned long value = strtoul(text, &end, 10);
    if (end == text || (end && *end != 'x')) return 0;
    unsigned long t = value;
    value = strtoul(end + 1, &end, 10);
    if (end == end + 1 || (end && *end != 'x')) return 0;
    unsigned long h = value;
    value = strtoul(end + 1, &end, 10);
    if (end == end + 1 || (end && *end != '\0')) return 0;
    if (t == 0 || h == 0 || value == 0 ||
        t * h * value != H3_VEDA_TILE || t > 65535 || h > 65535 || value > 65535) {
        return 0;
    }
    shape->t = (uint16_t)t;
    shape->h = (uint16_t)h;
    shape->w = (uint16_t)value;
    return 1;
}

static void plan_free(h3_veda_plan *plan) {
    if (!plan) return;
    free(plan->name);
    free(plan->shapes);
    free(plan->head_shape);
    memset(plan, 0, sizeof(*plan));
}

/* Parses one plan member's object; keys may arrive in any order. */
static int vj_plan_member(vj_cursor *cursor, const char *key,
                          h3_veda_plan *plan, char *error, size_t error_size) {
    int have_grid = 0, have_shapes = 0, have_head_shape = 0;
    if (!vj_take(cursor, '{')) {
        veda_fail(error, error_size, "a Veda tile plan is not an object");
        return 0;
    }
    vj_ws(cursor);
    if (cursor->at < cursor->end && *cursor->at == '}') {
        cursor->at++;
    } else for (;;) {
        char *field = vj_string(cursor);
        if (!field || !vj_take(cursor, ':')) {
            free(field);
            plan_free(plan);
            return 0;
        }
        int ok = 1;
        if (!strcmp(field, "geometry")) {
            char *geometry = vj_string(cursor);
            if (!geometry) ok = 0;
            else if (!plan->name) plan->name = geometry;
            else free(geometry);
        } else if (!strcmp(field, "grid")) {
            if (!vj_take(cursor, '[')) ok = 0;
            else {
                uint64_t value;
                ok = vj_uint(cursor, &value);
                plan->grid[0] = (uint32_t)value;
                for (int axis = 1; ok && axis < 3; axis++) {
                    if (!vj_take(cursor, ',')) { ok = 0; break; }
                    ok = vj_uint(cursor, &value);
                    plan->grid[axis] = (uint32_t)value;
                }
                if (ok && !vj_take(cursor, ']')) ok = 0;
                if (ok && (plan->grid[0] == 0 || plan->grid[1] == 0 ||
                           plan->grid[2] == 0)) {
                    veda_fail(error, error_size, "a Veda tile plan grid is empty");
                    ok = 0;
                }
                have_grid = ok;
            }
        } else if (!strcmp(field, "shapes")) {
            if (!vj_take(cursor, '[')) ok = 0;
            else {
                size_t capacity = 8;
                plan->shapes = malloc(capacity * sizeof(*plan->shapes));
                if (!plan->shapes) {
                    veda_fail(error, error_size, "out of memory reading Veda tile plans");
                    ok = 0;
                } else {
                    vj_ws(cursor);
                    if (cursor->at < cursor->end && *cursor->at == ']') cursor->at++;
                    else for (;;) {
                        char *text = vj_string(cursor);
                        h3_veda_tile_shape shape;
                        if (!text || !h3_veda_tile_shape_parse(text, &shape)) {
                            free(text);
                            ok = 0;
                            break;
                        }
                        free(text);
                        if (plan->shape_count == capacity) {
                            capacity *= 2;
                            h3_veda_tile_shape *values = realloc(
                                plan->shapes, capacity * sizeof(*values));
                            if (!values) {
                                veda_fail(error, error_size,
                                          "out of memory reading Veda tile plans");
                                ok = 0;
                                break;
                            }
                            plan->shapes = values;
                        }
                        plan->shapes[plan->shape_count++] = shape;
                        vj_ws(cursor);
                        if (cursor->at >= cursor->end) {
                            veda_fail(error, error_size, "unterminated Veda shape list");
                            ok = 0;
                            break;
                        }
                        if (*cursor->at == ']') { cursor->at++; break; }
                        if (*cursor->at++ != ',') {
                            veda_fail(error, error_size, "expected shape comma");
                            ok = 0;
                            break;
                        }
                    }
                }
                have_shapes = ok && plan->shape_count > 0;
            }
        } else if (!strcmp(field, "head_shape")) {
            if (!vj_take(cursor, '[')) ok = 0;
            else {
                size_t capacity = 1024;
                plan->head_shape = malloc(capacity * sizeof(*plan->head_shape));
                if (!plan->head_shape) {
                    veda_fail(error, error_size, "out of memory reading Veda tile plans");
                    ok = 0;
                } else {
                    vj_ws(cursor);
                    if (cursor->at < cursor->end && *cursor->at == ']') cursor->at++;
                    else for (;;) {
                        if (!vj_take(cursor, '[')) { ok = 0; break; }
                        vj_ws(cursor);
                        if (cursor->at < cursor->end && *cursor->at == ']') cursor->at++;
                        else for (;;) {
                            uint64_t value;
                            if (!vj_uint(cursor, &value)) { ok = 0; break; }
                            if (value > UINT32_MAX) { ok = 0; break; }
                            size_t count = plan->head_shape_count++;
                            if (count == capacity) {
                                capacity *= 2;
                                uint32_t *values = realloc(
                                    plan->head_shape, capacity * sizeof(*values));
                                if (!values) {
                                    veda_fail(error, error_size,
                                              "out of memory reading Veda tile plans");
                                    ok = 0;
                                    break;
                                }
                                plan->head_shape = values;
                            }
                            plan->head_shape[count] = (uint32_t)value;
                            vj_ws(cursor);
                            if (cursor->at >= cursor->end) {
                                veda_fail(error, error_size,
                                          "unterminated Veda head_shape row");
                                ok = 0;
                                break;
                            }
                            if (*cursor->at == ']') { cursor->at++; break; }
                            if (*cursor->at++ != ',') {
                                veda_fail(error, error_size, "expected head_shape comma");
                                ok = 0;
                                break;
                            }
                        }
                        if (!ok) break;
                        vj_ws(cursor);
                        if (cursor->at >= cursor->end) {
                            veda_fail(error, error_size, "unterminated Veda head_shape");
                            ok = 0;
                            break;
                        }
                        if (*cursor->at == ']') { cursor->at++; break; }
                        if (*cursor->at++ != ',') {
                            veda_fail(error, error_size, "expected head_shape row comma");
                            ok = 0;
                            break;
                        }
                    }
                }
                have_head_shape = ok && plan->head_shape_count > 0;
            }
        } else {
            ok = vj_skip(cursor);
        }
        free(field);
        if (!ok) {
            plan_free(plan);
            return 0;
        }
        vj_ws(cursor);
        if (cursor->at >= cursor->end) {
            veda_fail(error, error_size, "unterminated Veda tile plan");
            plan_free(plan);
            return 0;
        }
        if (*cursor->at == '}') { cursor->at++; break; }
        if (*cursor->at++ != ',') {
            veda_fail(error, error_size, "expected Veda plan comma");
            plan_free(plan);
            return 0;
        }
    }
    if (!have_grid || !have_shapes || !have_head_shape) {
        veda_fail(error, error_size, "a Veda tile plan is missing grid, shapes or head_shape");
        plan_free(plan);
        return 0;
    }
    if (!plan->name) plan->name = strdup(key);
    if (!plan->name) {
        veda_fail(error, error_size, "out of memory naming a Veda tile plan");
        plan_free(plan);
        return 0;
    }
    return 1;
}

static int veda_parse_plans(const char *text, h3_veda_plan **out, size_t *count_out,
                            char *error, size_t error_size) {
    vj_cursor cursor = {text, text + strlen(text), error, error_size};
    h3_veda_plan *plans = NULL;
    size_t count = 0, capacity = 8;
    plans = malloc(capacity * sizeof(*plans));
    if (!plans) {
        veda_fail(error, error_size, "out of memory reading Veda tile plans");
        return 0;
    }
    if (!vj_take(&cursor, '{')) goto fail;
    vj_ws(&cursor);
    if (cursor.at < cursor.end && *cursor.at == '}') {
        cursor.at++;
    } else for (;;) {
        char *key = vj_string(&cursor);
        if (!key || !vj_take(&cursor, ':')) {
            free(key);
            goto fail;
        }
        if (count == capacity) {
            capacity *= 2;
            h3_veda_plan *values = realloc(plans, capacity * sizeof(*values));
            if (!values) {
                free(key);
                veda_fail(error, error_size, "out of memory reading Veda tile plans");
                goto fail;
            }
            plans = values;
        }
        memset(&plans[count], 0, sizeof(plans[count]));
        if (!vj_plan_member(&cursor, key, &plans[count], error, error_size)) {
            free(key);
            goto fail;
        }
        free(key);
        count++;
        vj_ws(&cursor);
        if (cursor.at >= cursor.end) {
            vj_fail(&cursor, "unterminated Veda plan object");
            goto fail;
        }
        if (*cursor.at == '}') { cursor.at++; break; }
        if (*cursor.at++ != ',') {
            vj_fail(&cursor, "expected Veda plan comma");
            goto fail;
        }
    }
    vj_ws(&cursor);
    if (cursor.at != cursor.end) {
        vj_fail(&cursor, "trailing data in Veda tile plans");
        goto fail;
    }
    if (!count) {
        veda_fail(error, error_size, "a Veda predictor without tile plans");
        goto fail;
    }
    *out = plans;
    *count_out = count;
    return 1;

fail:
    for (size_t index = 0; index < count; index++) plan_free(&plans[index]);
    free(plans);
    return 0;
}

/* ------------------------------------------------------------------ */
/* Predictor bundle                                                    */

float h3_veda_fp8_e4m3_to_f32(uint8_t bits) {
    float sign = (bits & 0x80) ? -1.0f : 1.0f;
    int exponent = (int)((bits >> 3) & 0xF);
    float mantissa = (float)(bits & 0x7);
    if (exponent == 0xF && (bits & 0x7) == 0x7) return NAN;
    if (exponent == 0) return ldexpf(sign * mantissa / 8.0f, -6);
    return ldexpf(sign * (1.0f + mantissa / 8.0f), exponent - 7);
}

float h3_veda_projection_weight(const h3_veda_projection *projection,
                                uint32_t dim, uint32_t head,
                                uint32_t row, uint32_t column) {
    if (!projection || !projection->fp8 || !projection->scales) return 0.0f;
    size_t index = ((size_t)head * 3 * dim + row) * dim + column;
    float scaled = h3_veda_fp8_e4m3_to_f32(projection->fp8[index]) *
                   projection->scales[head];
    /* The predictor's math rounds the scaled weight to BF16. */
    uint32_t bits;
    memcpy(&bits, &scaled, sizeof(bits));
    bits += ((bits >> 16) & 1u) + 0x7FFFu;
    bits &= 0xFFFF0000u;
    float rounded;
    memcpy(&rounded, &bits, sizeof(rounded));
    return rounded;
}

static int veda_number(const char *text, uint64_t *out) {
    if (!text) return 0;
    char *end;
    errno = 0;
    unsigned long value = strtoul(text, &end, 10);
    if (!end || *end != '\0' || value > UINT64_MAX) return 0;
    *out = value;
    return 1;
}

static int veda_read_projection(const h3_st_header *header, uint32_t layer,
                                uint32_t heads, uint32_t head_dim,
                                const char *which, h3_veda_projection *out,
                                char *error, size_t error_size) {
    char name[64];
    snprintf(name, sizeof(name), "layers.%u.proj_%s", layer, which);
    const h3_st_tensor *fp8 = h3_st_find(header, name);
    if (!fp8 || fp8->dtype != H3_DTYPE_F8_E4M3 || fp8->ndim != 3 ||
        fp8->shape[0] != heads || fp8->shape[1] != 3 * head_dim ||
        fp8->shape[2] != head_dim) {
        veda_failf(error, error_size, "%s is missing or misshapen", name);
        return 0;
    }
    size_t bytes = (size_t)heads * 3 * head_dim * head_dim;
    out->fp8 = malloc(bytes);
    if (!out->fp8) {
        veda_fail(error, error_size, "out of memory loading a Veda projection");
        return 0;
    }
    if (!h3_st_read_data(header, fp8, out->fp8, bytes, error, error_size)) {
        free(out->fp8);
        out->fp8 = NULL;
        return 0;
    }
    snprintf(name, sizeof(name), "layers.%u.proj_%s.__scale", layer, which);
    const h3_st_tensor *scales = h3_st_find(header, name);
    if (!scales || scales->dtype != H3_DTYPE_F32 || scales->ndim != 1 ||
        scales->shape[0] != heads) {
        veda_failf(error, error_size, "%s is missing or misshapen", name);
        return 0;
    }
    out->scales = malloc((size_t)heads * sizeof(*out->scales));
    if (!out->scales) {
        veda_fail(error, error_size, "out of memory loading Veda scales");
        return 0;
    }
    if (!h3_st_read_data(header, scales, out->scales,
                         (size_t)heads * sizeof(*out->scales), error, error_size)) {
        return 0;
    }
    return 1;
}

int h3_veda_open(const char *path, h3_veda_predictor **out,
                 char *error, size_t error_size) {
    if (!path || !out) return 0;
    *out = NULL;
    if (error && error_size) error[0] = '\0';
    h3_st_header header;
    if (!h3_st_read_header(path, &header, error, error_size)) return 0;
    int ok = 0;
    h3_veda_predictor *predictor = NULL;
    const char *format = h3_st_metadata(&header, "format");
    const char *dtype = h3_st_metadata(&header, "dtype");
    const char *plans_text = h3_st_metadata(&header, "plans");
    uint64_t layers = 0, heads = 0, head_dim = 0;
    if (!format || strcmp(format, H3_VEDA_BUNDLE_FORMAT)) {
        veda_fail(error, error_size, "not a Veda predictor (" H3_VEDA_BUNDLE_FORMAT ")");
        goto done;
    }
    if (!dtype || strcmp(dtype, "float8_e4m3fn")) {
        veda_fail(error, error_size,
                  "h3c reads FP8 Veda predictors, not float16 or BF16 ones");
        goto done;
    }
    if (!veda_number(h3_st_metadata(&header, "num_layers"), &layers) ||
        !veda_number(h3_st_metadata(&header, "num_heads"), &heads) ||
        !veda_number(h3_st_metadata(&header, "head_dim"), &head_dim) ||
        !layers || !heads || !head_dim || layers > 1000 || heads > 1000 ||
        head_dim > 65535) {
        veda_fail(error, error_size, "a Veda predictor lacks valid dimensions");
        goto done;
    }
    const char *keep = h3_st_metadata(&header, "keep_ratio");
    if (!keep) {
        veda_fail(error, error_size, "a Veda predictor lacks keep_ratio");
        goto done;
    }
    char *end;
    double keep_ratio = strtod(keep, &end);
    if (!end || *end != '\0' || !(keep_ratio > 0.0 && keep_ratio <= 1.0)) {
        veda_fail(error, error_size, "keep_ratio is not a fraction");
        goto done;
    }
    if (!plans_text) {
        veda_fail(error, error_size, "a Veda predictor lacks tile plans");
        goto done;
    }
    if (header.tensor_count != 4 * layers) {
        veda_fail(error, error_size, "unexpected tensors in a Veda predictor");
        goto done;
    }
    predictor = calloc(1, sizeof(*predictor));
    if (!predictor) {
        veda_fail(error, error_size, "out of memory");
        goto done;
    }
    predictor->layers = (uint32_t)layers;
    predictor->heads = (uint32_t)heads;
    predictor->head_dim = (uint32_t)head_dim;
    predictor->keep_ratio = keep_ratio;
    if (!veda_parse_plans(plans_text, &predictor->plans, &predictor->plan_count,
                          error, error_size)) {
        goto done;
    }
    for (size_t index = 0; index < predictor->plan_count; index++) {
        h3_veda_plan *plan = &predictor->plans[index];
        plan->layers = predictor->layers;
        plan->heads = predictor->heads;
        /* head_shape_count is the parser's flat element count. */
        if (plan->head_shape_count != (size_t)layers * heads) {
            veda_failf(error, error_size,
                       "plan %s does not cover the predictor's heads", plan->name);
            goto done;
        }
        for (size_t head = 0; head < plan->head_shape_count; head++) {
            if (plan->head_shape[head] >= plan->shape_count) {
                veda_failf(error, error_size,
                           "plan %s references a missing tile shape", plan->name);
                goto done;
            }
        }
    }
    predictor->projections = calloc(layers, sizeof(*predictor->projections));
    if (!predictor->projections) {
        veda_fail(error, error_size, "out of memory");
        goto done;
    }
    for (uint32_t layer = 0; layer < predictor->layers; layer++) {
        if (!veda_read_projection(&header, layer, predictor->heads,
                                  predictor->head_dim, "q",
                                  &predictor->projections[layer][0],
                                  error, error_size) ||
            !veda_read_projection(&header, layer, predictor->heads,
                                  predictor->head_dim, "k",
                                  &predictor->projections[layer][1],
                                  error, error_size)) {
            goto done;
        }
    }
    *out = predictor;
    predictor = NULL;
    ok = 1;

done:
    if (!ok && predictor) h3_veda_free(predictor);
    h3_st_free_header(&header);
    return ok;
}

void h3_veda_free(h3_veda_predictor *predictor) {
    if (!predictor) return;
    if (predictor->projections) {
        for (uint32_t layer = 0; layer < predictor->layers; layer++) {
            for (int side = 0; side < 2; side++) {
                free(predictor->projections[layer][side].fp8);
                free(predictor->projections[layer][side].scales);
            }
        }
        free(predictor->projections);
    }
    if (predictor->plans) {
        for (size_t index = 0; index < predictor->plan_count; index++) {
            plan_free(&predictor->plans[index]);
        }
        free(predictor->plans);
    }
    free(predictor);
}

/* ------------------------------------------------------------------ */
/* Shapes                                                              */

static int veda_shape_cmp(const void *left, const void *right) {
    const h3_veda_tile_shape *a = left, *b = right;
    if (a->t != b->t) return a->t < b->t ? -1 : 1;
    if (a->h != b->h) return a->h < b->h ? -1 : 1;
    if (a->w != b->w) return a->w < b->w ? -1 : 1;
    return 0;
}

int h3_veda_all_shapes(h3_veda_tile_shape *out, size_t capacity) {
    /* The 36 power-of-two triples with product H3_VEDA_TILE, sorted. */
    static const int exponent = 7; /* log2(128) */
    h3_veda_tile_shape shapes[36];
    size_t count = 0;
    for (int i = 0; i <= exponent; i++) {
        for (int j = 0; i + j <= exponent; j++) {
            shapes[count].t = (uint16_t)(1u << i);
            shapes[count].h = (uint16_t)(1u << j);
            shapes[count].w = (uint16_t)(1u << (exponent - i - j));
            count++;
        }
    }
    qsort(shapes, count, sizeof(*shapes), veda_shape_cmp);
    size_t written = count < capacity ? count : capacity;
    if (written) memcpy(out, shapes, written * sizeof(*out));
    return (int)count;
}

size_t h3_veda_shape_tiles(h3_veda_tile_shape shape, const uint32_t grid[3]) {
    size_t tiles = 1;
    const uint32_t extents[3] = {shape.t, shape.h, shape.w};
    for (int axis = 0; axis < 3; axis++) {
        if (!extents[axis]) return 0;
        tiles *= (size_t)(grid[axis] + extents[axis] - 1) / extents[axis];
    }
    return tiles;
}

h3_veda_tile_shape h3_veda_least_padding_shape(const uint32_t grid[3]) {
    h3_veda_tile_shape shapes[36];
    int count = h3_veda_all_shapes(shapes, sizeof(shapes) / sizeof(*shapes));
    /* The shapes that fit the grid; when none do, all of them. */
    const h3_veda_tile_shape *pool = shapes;
    size_t pool_count = (size_t)count;
    size_t fitting = 0;
    for (int index = 0; index < count; index++) {
        if (shapes[index].t <= grid[0] && shapes[index].h <= grid[1] &&
            shapes[index].w <= grid[2]) {
            fitting++;
        }
    }
    if (fitting) {
        static h3_veda_tile_shape filtered[36];
        size_t into = 0;
        for (int index = 0; index < count; index++) {
            if (shapes[index].t <= grid[0] && shapes[index].h <= grid[1] &&
                shapes[index].w <= grid[2]) {
                filtered[into++] = shapes[index];
            }
        }
        pool = filtered;
        pool_count = fitting;
    }
    h3_veda_tile_shape best = pool[0];
    size_t best_tiles = h3_veda_shape_tiles(best, grid);
    double best_max = (double)(best.t > best.h ? (best.t > best.w ? best.t : best.w)
                                              : (best.h > best.w ? best.h : best.w));
    double best_min = (double)(best.t < best.h ? (best.t < best.w ? best.t : best.w)
                                              : (best.h < best.w ? best.h : best.w));
    double best_spread = best_max / best_min;
    for (size_t index = 1; index < pool_count; index++) {
        const h3_veda_tile_shape *shape = &pool[index];
        size_t tiles = h3_veda_shape_tiles(*shape, grid);
        double max_extent = (double)(shape->t > shape->h ?
                                     (shape->t > shape->w ? shape->t : shape->w) :
                                     (shape->h > shape->w ? shape->h : shape->w));
        double min_extent = (double)(shape->t < shape->h ?
                                     (shape->t < shape->w ? shape->t : shape->w) :
                                     (shape->h < shape->w ? shape->h : shape->w));
        double spread = max_extent / min_extent;
        if (tiles < best_tiles ||
            (tiles == best_tiles && (spread < best_spread ||
             (spread == best_spread && veda_shape_cmp(shape, &best) < 0)))) {
            best = *shape;
            best_tiles = tiles;
            best_spread = spread;
        }
    }
    return best;
}

/* ------------------------------------------------------------------ */
/* Plan choice                                                         */

static void veda_plan_copy(h3_veda_plan *dest, const h3_veda_plan *source) {
    memset(dest, 0, sizeof(*dest));
    dest->name = source->name ? strdup(source->name) : NULL;
    dest->grid[0] = source->grid[0];
    dest->grid[1] = source->grid[1];
    dest->grid[2] = source->grid[2];
    dest->shape_count = source->shape_count;
    dest->layers = source->layers;
    dest->heads = source->heads;
    if (source->shape_count) {
        dest->shapes = malloc(source->shape_count * sizeof(*dest->shapes));
        if (dest->shapes) memcpy(dest->shapes, source->shapes,
                                 source->shape_count * sizeof(*dest->shapes));
    }
    size_t entries = source->layers * source->heads;
    if (entries) {
        dest->head_shape = malloc(entries * sizeof(*dest->head_shape));
        dest->head_shape_count = entries;
        if (dest->head_shape) memcpy(dest->head_shape, source->head_shape,
                                     entries * sizeof(*dest->head_shape));
    }
}

/* The plan of the grid with its rows and columns swapped, as a copy the
 * caller owns. */
static int veda_plan_transposed_copy(h3_veda_plan *dest,
                                     const h3_veda_plan *source) {
    veda_plan_copy(dest, source);
    uint32_t rows = dest->grid[1];
    dest->grid[1] = dest->grid[2];
    dest->grid[2] = rows;
    for (size_t index = 0; index < dest->shape_count; index++) {
        uint16_t h = dest->shapes[index].h;
        dest->shapes[index].h = dest->shapes[index].w;
        dest->shapes[index].w = h;
    }
    size_t length = strlen(dest->name ? dest->name : "");
    char *name = malloc(length + 3);
    if (!name) return 0;
    snprintf(name, length + 3, "%s_T", dest->name ? dest->name : "");
    free(dest->name);
    dest->name = name;
    return 1;
}

static double veda_aspect(const uint32_t grid[3]) {
    return log((double)grid[2] / (double)grid[1]);
}

static uint64_t veda_plan_cost(const h3_veda_plan *plan,
                               const uint32_t grid[3]) {
    double distance = fabs(veda_aspect(plan->grid) - veda_aspect(grid));
    uint64_t cost = (uint64_t)llround(distance * 1000.0);
    cost <<= 32;
    cost |= (uint64_t)(plan->grid[0] > grid[0] ? plan->grid[0] - grid[0]
                                              : grid[0] - plan->grid[0]);
    return cost;
}

int h3_veda_select_plan(const h3_veda_plan *plans, size_t plan_count,
                        const uint32_t grid[3], h3_veda_plan_choice *out,
                        char *error, size_t error_size) {
    if (!plans || !plan_count || !grid || !out) {
        veda_fail(error, error_size, "no Veda tile plans to choose from");
        return 0;
    }
    memset(out, 0, sizeof(*out));
    /* The plans and their transposes; the first of equal costs wins. */
    size_t candidates = plan_count * 2;
    h3_veda_plan *copies = calloc(candidates, sizeof(*copies));
    if (!copies) {
        veda_fail(error, error_size, "out of memory choosing a Veda tile plan");
        return 0;
    }
    size_t valid = 0;
    for (size_t index = 0; index < plan_count; index++) {
        veda_plan_copy(&copies[valid++], &plans[index]);
        if (!veda_plan_transposed_copy(&copies[valid++], &plans[index])) {
            for (size_t drop = 0; drop < valid; drop++) plan_free(&copies[drop]);
            free(copies);
            veda_fail(error, error_size, "out of memory choosing a Veda tile plan");
            return 0;
        }
    }
    size_t best = 0;
    uint64_t best_cost = veda_plan_cost(&copies[0], grid);
    for (size_t index = 1; index < valid; index++) {
        uint64_t cost = veda_plan_cost(&copies[index], grid);
        if (cost > best_cost) continue;
        if (cost < best_cost) {
            best = index;
            best_cost = cost;
            continue;
        }
        /* Equal cost: less padding wins; the first of full ties stands. */
        size_t padding = 0, best_padding = 0;
        for (size_t shape = 0; shape < copies[index].shape_count; shape++) {
            padding += h3_veda_shape_tiles(copies[index].shapes[shape], grid);
        }
        for (size_t shape = 0; shape < copies[best].shape_count; shape++) {
            best_padding += h3_veda_shape_tiles(copies[best].shapes[shape], grid);
        }
        if (padding < best_padding) {
            best = index;
        }
    }
    out->plan = copies[best];
    out->exact = out->plan.grid[0] == grid[0] && out->plan.grid[1] == grid[1] &&
                out->plan.grid[2] == grid[2];
    for (size_t index = 0; index < valid; index++) {
        if (index != best) plan_free(&copies[index]);
    }
    free(copies);
    return 1;
}

void h3_veda_plan_choice_free(h3_veda_plan_choice *choice) {
    if (!choice) return;
    plan_free(&choice->plan);
    memset(choice, 0, sizeof(*choice));
}

/* ------------------------------------------------------------------ */
/* Tiling                                                              */

static int veda_double_cmp(const void *left, const void *right) {
    double a = *(const double *)left, b = *(const double *)right;
    return (a > b) - (a < b);
}

/* The (frames, patch rows, patch columns) grid of a segment whose packed
 * positions run over one, row by row, or 0. */
static int veda_segment_grid(const h3_layout *layout, const h3_segment *segment,
                             uint32_t grid[3]) {
    size_t rows = segment->stop - segment->start;
    if (!rows) return 0;
    double *axes[3];
    size_t axis_len[3];
    for (int axis = 0; axis < 3; axis++) {
        axes[axis] = malloc(rows * sizeof(double));
        if (!axes[axis]) goto oom;
        for (size_t row = 0; row < rows; row++) {
            double value = layout->positions[segment->start + row].t;
            if (axis == 1) value = layout->positions[segment->start + row].h;
            if (axis == 2) value = layout->positions[segment->start + row].w;
            axes[axis][row] = value;
        }
        qsort(axes[axis], rows, sizeof(double), veda_double_cmp);
        size_t unique = 1;
        for (size_t row = 1; row < rows; row++) {
            if (axes[axis][row] != axes[axis][unique - 1]) {
                axes[axis][unique++] = axes[axis][row];
            }
        }
        axis_len[axis] = unique;
    }
    uint64_t total = 1;
    for (int axis = 0; axis < 3; axis++) {
        if (axis_len[axis] > UINT32_MAX) goto oom;
        total *= axis_len[axis];
    }
    int ok = total == rows;
    if (ok) {
        for (size_t row = 0; row < rows && ok; row++) {
            const h3_position *position = &layout->positions[segment->start + row];
            ok = position->t == axes[0][row / (axis_len[1] * axis_len[2])] &&
                 position->h == axes[1][row / axis_len[2] % axis_len[1]] &&
                 position->w == axes[2][row % axis_len[2]];
        }
    }
    if (ok) {
        grid[0] = (uint32_t)axis_len[0];
        grid[1] = (uint32_t)axis_len[1];
        grid[2] = (uint32_t)axis_len[2];
    } else {
        grid[0] = grid[1] = grid[2] = 0;
    }
    for (int axis = 0; axis < 3; axis++) free(axes[axis]);
    return ok;
oom:
    for (int axis = 0; axis < 3; axis++) free(axes[axis]);
    return 0;
}

typedef struct {
    size_t start;
    uint32_t grid[3];
    h3_veda_tile_shape shape;
} veda_span;

int h3_veda_target_grid(const h3_layout *layout, uint32_t out[3]) {
    if (!layout || !layout->segments || !layout->positions || !out) return 0;
    const h3_segment *video = NULL;
    for (size_t index = 0; index < layout->segment_count; index++) {
        if (layout->segments[index].kind == H3_SEG_VIDEO) {
            video = &layout->segments[index];
        }
    }
    if (!video) return 0;
    return veda_segment_grid(layout, video, out);
}

int h3_veda_tile(const h3_layout *layout, h3_veda_tile_shape shape,
                 int tile_references, h3_veda_tiling *out,
                 char *error, size_t error_size) {
    if (!layout || !layout->segments || !layout->positions || !out) return 0;
    if (error && error_size) error[0] = '\0';
    if (shape.t == 0 || shape.h == 0 || shape.w == 0 ||
        (size_t)shape.t * shape.h * shape.w != H3_VEDA_TILE) {
        veda_fail(error, error_size, "a Veda tile shape does not hold 128 tokens");
        return 0;
    }
    const h3_segment *video = NULL;
    for (size_t index = 0; index < layout->segment_count; index++) {
        if (layout->segments[index].kind == H3_SEG_VIDEO) video = &layout->segments[index];
    }
    if (!video) {
        veda_fail(error, error_size, "the packed layout has no video segment");
        return 0;
    }
    uint32_t target_grid[3];
    if (!veda_segment_grid(layout, video, target_grid)) {
        veda_fail(error, error_size, "the video segment does not match the latent grid");
        return 0;
    }
    size_t spans_capacity = layout->segment_count + 1;
    veda_span *spans = calloc(spans_capacity, sizeof(*spans));
    char *covered = calloc(layout->seq_len, 1);
    if (!spans || !covered) {
        free(spans);
        free(covered);
        veda_fail(error, error_size, "out of memory tiling the packed layout");
        return 0;
    }
    size_t span_count = 0;
    if (tile_references) {
        for (size_t index = 0; index < layout->segment_count; index++) {
            const h3_segment *segment = &layout->segments[index];
            if (segment->kind != H3_SEG_COND && segment->kind != H3_SEG_REF_IMAGE) {
                continue;
            }
            if (segment->stop <= segment->start) continue;
            /* A segment that is not a grid stays global, which is only
             * slower. */
            uint32_t grid[3];
            if (veda_segment_grid(layout, segment, grid)) {
                spans[span_count].start = segment->start;
                spans[span_count].grid[0] = grid[0];
                spans[span_count].grid[1] = grid[1];
                spans[span_count].grid[2] = grid[2];
                spans[span_count].shape = h3_veda_least_padding_shape(grid);
                span_count++;
            }
        }
    }
    size_t reference_spans = span_count;
    spans[span_count].start = video->start;
    spans[span_count].grid[0] = target_grid[0];
    spans[span_count].grid[1] = target_grid[1];
    spans[span_count].grid[2] = target_grid[2];
    spans[span_count].shape = shape;
    span_count++;

    memset(out, 0, sizeof(*out));
    size_t written = 0;
    out->tokens = layout->seq_len;
    out->order = malloc((out->tokens + 1) * sizeof(*out->order));
    /* Every tile holds at least one row, so tiles cannot exceed rows. */
    out->tile_starts = malloc((out->tokens + 1) * sizeof(*out->tile_starts));
    out->tile_lengths = malloc((out->tokens + 1) * sizeof(*out->tile_lengths));
    if (!out->order || !out->tile_starts || !out->tile_lengths) {
        h3_veda_tiling_free(out);
        free(spans);
        free(covered);
        veda_fail(error, error_size, "out of memory tiling the packed layout");
        return 0;
    }
    for (size_t span = 0; span < span_count; span++) {
        const veda_span *item = &spans[span];
        uint32_t frames = item->grid[0], rows = item->grid[1],
                 columns = item->grid[2];
        for (uint32_t row_box = 0; row_box < rows; row_box += item->shape.h) {
            for (uint32_t column_box = 0; column_box < columns;
                 column_box += item->shape.w) {
                for (uint32_t frame_box = 0; frame_box < frames;
                     frame_box += item->shape.t) {
                    size_t first = written;
                    uint32_t row_stop = row_box + item->shape.h;
                    uint32_t column_stop = column_box + item->shape.w;
                    uint32_t frame_stop = frame_box + item->shape.t;
                    if (row_stop > rows) row_stop = rows;
                    if (column_stop > columns) column_stop = columns;
                    if (frame_stop > frames) frame_stop = frames;
                    for (uint32_t frame = frame_box; frame < frame_stop; frame++) {
                        for (uint32_t row = row_box; row < row_stop; row++) {
                            for (uint32_t column = column_box;
                                 column < column_stop; column++) {
                                size_t packed = item->start +
                                    ((size_t)frame * rows + row) * columns + column;
                                out->order[written++] = packed;
                                covered[packed] = 1;
                            }
                        }
                    }
                    out->tile_starts[out->tiles++] = first;
                    out->tile_lengths[out->tiles - 1] = written - first;
                }
            }
        }
        if (span + 1 == reference_spans) out->reference_tiles = out->tiles;
    }
    out->video_tiles = out->tiles;
    for (size_t span = 0; span < reference_spans; span++) {
        out->reference_tokens += (size_t)spans[span].grid[0] *
                                 spans[span].grid[1] * spans[span].grid[2];
    }
    out->target_tokens = (size_t)target_grid[0] * target_grid[1] * target_grid[2];
    /* Every other row is global: the uncovered rows in sequence order,
     * cut into tiles of 128. */
    for (size_t start = 0; start < out->tokens;) {
        size_t length = 0;
        while (start + length < out->tokens && length < H3_VEDA_TILE) {
            if (!covered[start + length]) {
                out->order[written++] = start + length;
                length++;
            } else {
                start++;
            }
        }
        if (!length) break;
        out->tile_starts[out->tiles] = written - length;
        out->tile_lengths[out->tiles++] = length;
        start += length;
        while (start < out->tokens && covered[start]) start++;
    }
    free(spans);
    free(covered);
    return 1;
}

void h3_veda_tiling_free(h3_veda_tiling *tiling) {
    if (!tiling) return;
    free(tiling->order);
    free(tiling->tile_starts);
    free(tiling->tile_lengths);
    memset(tiling, 0, sizeof(*tiling));
}

size_t h3_veda_tiling_tiles(const h3_veda_tiling *tiling) {
    return tiling ? tiling->tiles : 0;
}

size_t h3_veda_tiling_global_tiles(const h3_veda_tiling *tiling) {
    return tiling ? tiling->tiles - tiling->video_tiles : 0;
}

/* ------------------------------------------------------------------ */
/* Selection                                                           */

static void veda_keep(double sparsity, size_t tokens, size_t columns,
                      h3_veda_column_block *keep) {
    double ratio = 1.0 - sparsity;
    if (ratio >= 1.0 || columns == 0) {
        keep->all = 1;
        return;
    }
    double ideal = (double)((tokens + H3_VEDA_TILE - 1) / H3_VEDA_TILE);
    double budget = ratio * ideal * ideal / (double)columns;
    if (budget < 0.0) budget = 0.0;
    if (budget >= (double)columns) {
        keep->all = 1;
        return;
    }
    double floored = floor(budget);
    size_t low = (size_t)floored;
    if (low < 1) low = 1;
    if (low > columns) low = columns;
    double fraction = budget - (double)low;
    if (fraction < 0.0) fraction = 0.0;
    if (fraction > 1.0) fraction = 1.0;
    fraction = round(fraction * 1e12) / 1e12;
    keep->all = 0;
    keep->low = low;
    keep->high = low + 1 < columns ? low + 1 : columns;
    keep->fraction = fraction;
}

int h3_veda_column_blocks(const h3_veda_tiling *tiling, double sparsity,
                          double reference_sparsity,
                          h3_veda_block_list *out,
                          char *error, size_t error_size) {
    if (!tiling || !out) return 0;
    if (error && error_size) error[0] = '\0';
    if (!(sparsity >= 0.0 && sparsity <= 1.0) ||
        !(reference_sparsity >= 0.0 && reference_sparsity <= 1.0)) {
        veda_fail(error, error_size, "Veda sparsity must be a fraction");
        return 0;
    }
    size_t count = (tiling->reference_tiles > 0 ? 1 : 0) + 1;
    out->blocks = calloc(count, sizeof(*out->blocks));
    out->count = 0;
    if (!out->blocks) {
        veda_fail(error, error_size, "out of memory building Veda column blocks");
        return 0;
    }
    if (tiling->reference_tiles > 0) {
        h3_veda_column_block *block = &out->blocks[out->count++];
        block->start = 0;
        block->end = tiling->reference_tiles;
        veda_keep(reference_sparsity, tiling->reference_tokens,
                  tiling->reference_tiles, block);
    }
    h3_veda_column_block *block = &out->blocks[out->count++];
    block->start = tiling->reference_tiles;
    block->end = tiling->video_tiles;
    veda_keep(sparsity, tiling->target_tokens,
              tiling->video_tiles - tiling->reference_tiles, block);
    return 1;
}

void h3_veda_column_blocks_free(h3_veda_block_list *blocks) {
    if (!blocks) return;
    free(blocks->blocks);
    memset(blocks, 0, sizeof(*blocks));
}

size_t h3_veda_column_block_allowed(const h3_veda_column_block *block,
                                    size_t row) {
    if (!block) return 0;
    if (block->all) return block->end - block->start;
    int extra = floor((double)(row + 1) * block->fraction) >
                floor((double)row * block->fraction);
    return extra ? block->high : block->low;
}

typedef struct {
    float score;
    size_t tile;
} veda_candidate;

static void veda_candidate_sort(veda_candidate *items, size_t count,
                                veda_candidate *scratch) {
    /* Merge sort: best score first, ties to the lower tile. */
    if (count < 2) return;
    size_t half = count / 2;
    veda_candidate_sort(items, half, scratch);
    veda_candidate_sort(items + half, count - half, scratch + half);
    size_t left = 0, right = half, into = 0;
    while (left < half && right < count) {
        int better = items[right].score > items[left].score ||
                     (items[right].score == items[left].score &&
                      items[right].tile < items[left].tile);
        scratch[into++] = better ? items[right++] : items[left++];
    }
    while (left < half) scratch[into++] = items[left++];
    while (right < count) scratch[into++] = items[right++];
    memcpy(items, scratch, count * sizeof(*items));
}

static int veda_size_cmp(const void *left, const void *right) {
    size_t a = *(const size_t *)left, b = *(const size_t *)right;
    return (a > b) - (a < b);
}

int h3_veda_select_video_tiles(const h3_veda_tiling *tiling,
                               const float *scores, size_t row,
                               const h3_veda_block_list *blocks,
                               size_t **kept, size_t *kept_count,
                               char *error, size_t error_size) {
    if (!tiling || !scores || !blocks || !kept || !kept_count) return 0;
    if (error && error_size) error[0] = '\0';
    if (row >= tiling->video_tiles) {
        veda_fail(error, error_size, "a global query tile has no video selection");
        return 0;
    }
    size_t columns = tiling->video_tiles;
    veda_candidate *candidates = malloc(columns * sizeof(*candidates));
    veda_candidate *scratch = malloc(columns * sizeof(*scratch));
    *kept = malloc(columns * sizeof(**kept));
    if (!candidates || !scratch || !*kept) {
        free(candidates);
        free(scratch);
        free(*kept);
        *kept = NULL;
        veda_fail(error, error_size, "out of memory selecting Veda tiles");
        return 0;
    }
    size_t count = 0;
    for (size_t index = 0; index < blocks->count; index++) {
        const h3_veda_column_block *block = &blocks->blocks[index];
        size_t candidates_count = 0;
        for (size_t tile = block->start; tile < block->end; tile++) {
            if (tile == row) {
                candidates[candidates_count++] = (veda_candidate){INFINITY, tile};
            } else if (tiling->tile_lengths[tile] > 0) {
                candidates[candidates_count++] = (veda_candidate){scores[tile], tile};
            }
        }
        veda_candidate_sort(candidates, candidates_count, scratch);
        size_t allowed = h3_veda_column_block_allowed(block, row);
        size_t taken = candidates_count < allowed ? candidates_count : allowed;
        for (size_t pick = 0; pick < taken; pick++) {
            (*kept)[count++] = candidates[pick].tile;
        }
    }
    free(candidates);
    free(scratch);
    qsort(*kept, count, sizeof(**kept), veda_size_cmp);
    *kept_count = count;
    return 1;
}

int h3_veda_attended_tiles(const h3_veda_tiling *tiling, size_t query,
                           const size_t *kept, size_t kept_count,
                           size_t **tiles, size_t *tile_count,
                           char *error, size_t error_size) {
    if (!tiling || !tiles || !tile_count) return 0;
    if (error && error_size) error[0] = '\0';
    if (query >= tiling->tiles) {
        veda_fail(error, error_size, "Veda query tile is out of range");
        return 0;
    }
    size_t globals = 0;
    for (size_t tile = tiling->video_tiles; tile < tiling->tiles; tile++) {
        if (tiling->tile_lengths[tile] > 0) globals++;
    }
    /* A global query tile attends every tile; a video query tile attends
     * its kept video tiles plus every global tile. */
    size_t total = query >= tiling->video_tiles ? tiling->tiles : kept_count + globals;
    *tiles = malloc((total ? total : 1) * sizeof(**tiles));
    if (!*tiles) {
        veda_fail(error, error_size, "out of memory listing Veda tiles");
        return 0;
    }
    size_t count = 0;
    if (query >= tiling->video_tiles) {
        for (size_t tile = 0; tile < tiling->tiles; tile++) {
            if (tiling->tile_lengths[tile] > 0) (*tiles)[count++] = tile;
        }
    } else {
        for (size_t index = 0; index < kept_count; index++) {
            if (kept[index] < tiling->video_tiles &&
                tiling->tile_lengths[kept[index]] > 0) {
                (*tiles)[count++] = kept[index];
            }
        }
        for (size_t tile = tiling->video_tiles; tile < tiling->tiles; tile++) {
            if (tiling->tile_lengths[tile] > 0) (*tiles)[count++] = tile;
        }
    }
    *tile_count = count;
    return 1;
}

/* ------------------------------------------------------------------ */
/* CPU reference                                                       */

/* The predictor's view of one head's video tiles: the mean, maximum and
 * minimum of each tile's rows, projected. [video tiles * dim], owned by
 * the caller. */
static float *veda_predicted_tiles(const float *x, uint32_t heads,
                                   uint32_t head, uint32_t dim,
                                   const h3_veda_tiling *tiling,
                                   const h3_veda_projection *projection) {
    float *out = calloc(tiling->video_tiles * dim, sizeof(*out));
    if (!out) return NULL;
    float *pooled = malloc((size_t)3 * dim * sizeof(*pooled));
    if (!pooled) {
        free(out);
        return NULL;
    }
    for (size_t tile = 0; tile < tiling->video_tiles; tile++) {
        size_t start = tiling->tile_starts[tile];
        size_t length = tiling->tile_lengths[tile];
        memset(pooled, 0, (size_t)3 * dim * sizeof(*pooled));
        if (length) {
            for (uint32_t index = 0; index < dim; index++) {
                double sum = 0.0;
                float maximum = -INFINITY, minimum = INFINITY;
                for (size_t position = 0; position < length; position++) {
                    size_t token = tiling->order[start + position];
                    float value = x[((size_t)token * heads + head) * dim + index];
                    sum += value;
                    if (value > maximum) maximum = value;
                    if (value < minimum) minimum = value;
                }
                pooled[index] = (float)(sum / (double)length);
                pooled[dim + index] = maximum;
                pooled[2 * dim + index] = minimum;
            }
        }
        for (uint32_t column = 0; column < dim; column++) {
            double projected = 0.0;
            for (uint32_t row = 0; row < 3 * dim; row++) {
                projected += (double)pooled[row] *
                             h3_veda_projection_weight(projection, dim, head,
                                                       row, column);
            }
            out[tile * dim + column] =
                (float)(projected + (double)pooled[column]);
        }
    }
    free(pooled);
    return out;
}

int h3_veda_reference(const float *query, const float *key,
                      const float *value, size_t tokens, uint32_t heads,
                      uint32_t dim, const uint32_t *head_shape,
                      const h3_veda_tiling *const *tilings,
                      size_t tilings_count,
                      const h3_veda_projection projections[2],
                      double sparsity, double reference_sparsity,
                      h3_veda_reference_result *out,
                      char *error, size_t error_size) {
    if (!query || !key || !value || !head_shape || !tilings ||
        !projections || !out) {
        return 0;
    }
    if (error && error_size) error[0] = '\0';
    if (!(sparsity >= 0.0 && sparsity <= 1.0) ||
        !(reference_sparsity >= 0.0 && reference_sparsity <= 1.0)) {
        veda_fail(error, error_size, "Veda sparsity must be a fraction");
        return 0;
    }
    memset(out, 0, sizeof(*out));
    out->output = calloc(tokens * heads * dim, sizeof(*out->output));
    if (!out->output) {
        veda_fail(error, error_size, "out of memory computing Veda reference");
        return 0;
    }
    double scale = 1.0 / sqrt((double)dim);
    int ok = 1;
    float *scores = NULL;
    float *queries = NULL, *keys = NULL;
    size_t *key_tokens = NULL;
    for (uint32_t head = 0; head < heads && ok; head++) {
        uint32_t shape = head_shape[head];
        if (shape >= tilings_count || !tilings[shape]) {
            veda_fail(error, error_size, "a Veda head has no tiling");
            ok = 0;
            break;
        }
        const h3_veda_tiling *tiling = tilings[shape];
        h3_veda_block_list blocks;
        if (!h3_veda_column_blocks(tiling, sparsity, reference_sparsity,
                                   &blocks, error, error_size)) {
            ok = 0;
            break;
        }
        free(queries);
        free(keys);
        free(key_tokens);
        free(scores);
        queries = NULL;
        keys = NULL;
        key_tokens = NULL;
        scores = malloc((tiling->video_tiles ? tiling->video_tiles : 1) *
                        sizeof(*scores));
        key_tokens = malloc((tokens ? tokens : 1) * sizeof(*key_tokens));
        if (!scores || !key_tokens) {
            veda_fail(error, error_size, "out of memory computing Veda reference");
            ok = 0;
            h3_veda_column_blocks_free(&blocks);
            break;
        }
        queries = veda_predicted_tiles(query, heads, head, dim, tiling,
                                       &projections[0]);
        keys = veda_predicted_tiles(key, heads, head, dim, tiling,
                                    &projections[1]);
        if (!queries || !keys) {
            veda_fail(error, error_size, "out of memory computing Veda reference");
            ok = 0;
            h3_veda_column_blocks_free(&blocks);
            break;
        }
        for (size_t query_tile = 0; query_tile < tiling->tiles; query_tile++) {
            size_t *kept = NULL, *tiles = NULL;
            size_t kept_count = 0, tile_count = 0;
            if (query_tile < tiling->video_tiles) {
                const float *pooled = &queries[query_tile * dim];
                for (size_t other = 0; other < tiling->video_tiles; other++) {
                    float dot = 0.0f;
                    for (uint32_t index = 0; index < dim; index++) {
                        dot += pooled[index] * keys[other * dim + index];
                    }
                    scores[other] = dot * (float)scale;
                }
                if (!h3_veda_select_video_tiles(tiling, scores, query_tile,
                                                &blocks, &kept, &kept_count,
                                                error, error_size)) {
                    h3_veda_column_blocks_free(&blocks);
                    ok = 0;
                    break;
                }
            }
            out->kept_total += kept_count;
            if (!h3_veda_attended_tiles(tiling, query_tile, kept, kept_count,
                                        &tiles, &tile_count, error, error_size)) {
                free(kept);
                h3_veda_column_blocks_free(&blocks);
                ok = 0;
                break;
            }
            free(kept);
            size_t attended_tokens = 0;
            for (size_t index = 0; index < tile_count; index++) {
                size_t tile = tiles[index];
                for (size_t position = 0; position < tiling->tile_lengths[tile];
                     position++) {
                    key_tokens[attended_tokens++] =
                        tiling->order[tiling->tile_starts[tile] + position];
                }
            }
            free(tiles);
            for (size_t position = 0;
                 position < tiling->tile_lengths[query_tile]; position++) {
                size_t token = tiling->order[tiling->tile_starts[query_tile] +
                                             position];
                double maximum = -INFINITY;
                double *logits = malloc(attended_tokens * sizeof(*logits));
                if (!logits) {
                    veda_fail(error, error_size,
                              "out of memory computing Veda reference");
                    h3_veda_column_blocks_free(&blocks);
                    ok = 0;
                    goto out;
                }
                for (size_t index = 0; index < attended_tokens; index++) {
                    double sum = 0.0;
                    for (uint32_t dimension = 0; dimension < dim; dimension++) {
                        sum += (double)query[((size_t)token * heads + head) * dim +
                                             dimension] *
                               (double)key[((size_t)key_tokens[index] * heads +
                                            head) * dim + dimension];
                    }
                    logits[index] = sum * scale;
                    if (logits[index] > maximum) maximum = logits[index];
                }
                double total = 0.0;
                for (size_t index = 0; index < attended_tokens; index++) {
                    logits[index] = exp(logits[index] - maximum);
                    total += logits[index];
                }
                for (uint32_t dimension = 0; dimension < dim; dimension++) {
                    double sum = 0.0;
                    for (size_t index = 0; index < attended_tokens; index++) {
                        sum += logits[index] *
                               (double)value[((size_t)key_tokens[index] * heads +
                                              head) * dim + dimension];
                    }
                    out->output[((size_t)token * heads + head) * dim + dimension] =
                        (float)(sum / total);
                }
                free(logits);
            }
        }
out:
        free(queries);
        free(keys);
        queries = NULL;
        keys = NULL;
        h3_veda_column_blocks_free(&blocks);
        if (!ok) break;
    }
    free(queries);
    free(keys);
    free(scores);
    free(key_tokens);
    if (!ok) {
        h3_veda_reference_result_free(out);
        return 0;
    }
    return 1;
}

void h3_veda_reference_result_free(h3_veda_reference_result *result) {
    if (!result) return;
    free(result->output);
    memset(result, 0, sizeof(*result));
}

/* ------------------------------------------------------------------ */
/* GPU tables                                                          */

int h3_veda_gpu_tables_build(const h3_veda_tiling *tiling, double sparsity,
                             double reference_sparsity,
                             h3_veda_gpu_tables *out,
                             char *error, size_t error_size) {
    if (!tiling || !out) return 0;
    if (error && error_size) error[0] = '\0';
    /* The routes are ushorts of tiles of 64 and the selection scores at
     * most 4096 video tiles in threadgroup memory, as the kernels hold. */
    if (tiling->video_tiles > 4096 || 2 * tiling->tiles > 65535) {
        veda_fail(error, error_size,
                  "Veda takes up to 4096 video tiles of 128 tokens");
        return 0;
    }
    h3_veda_block_list blocks;
    if (!h3_veda_column_blocks(tiling, sparsity, reference_sparsity,
                               &blocks, error, error_size)) {
        return 0;
    }
    memset(out, 0, sizeof(*out));
    out->tokens = tiling->tokens;
    out->tiles = tiling->tiles;
    out->video_tiles = tiling->video_tiles;
    out->reference_tiles = tiling->reference_tiles;
    size_t words = tiling->tokens + 3 * tiling->tiles + 4 * tiling->tiles +
                   2 * tiling->video_tiles;
    uint32_t *pool = calloc(words ? words : 1, sizeof(*pool));
    if (!pool) {
        h3_veda_column_blocks_free(&blocks);
        veda_fail(error, error_size, "out of memory building Veda GPU tables");
        return 0;
    }
    size_t into = 0;
    out->order = pool + into;
    into += tiling->tokens;
    for (size_t index = 0; index < tiling->tokens; index++)
        out->order[index] = (uint32_t)tiling->order[index];
    out->starts = pool + into;
    into += tiling->tiles;
    for (size_t index = 0; index < tiling->tiles; index++)
        out->starts[index] = (uint32_t)tiling->tile_starts[index];
    out->lengths = pool + into;
    into += tiling->tiles;
    for (size_t index = 0; index < tiling->tiles; index++)
        out->lengths[index] = (uint32_t)tiling->tile_lengths[index];
    out->small_starts = pool + into;
    into += 2 * tiling->tiles;
    out->small_lengths = pool + into;
    into += 2 * tiling->tiles;
    for (size_t tile = 0; tile < tiling->tiles; tile++) {
        size_t start = tiling->tile_starts[tile];
        size_t length = tiling->tile_lengths[tile];
        out->small_starts[2 * tile] = (uint32_t)start;
        out->small_starts[2 * tile + 1] = (uint32_t)(start + H3_VEDA_TILE / 2);
        out->small_lengths[2 * tile] =
            (uint32_t)(length < H3_VEDA_TILE / 2 ? length : H3_VEDA_TILE / 2);
        out->small_lengths[2 * tile + 1] =
            (uint32_t)(length > H3_VEDA_TILE / 2 ? length - H3_VEDA_TILE / 2
                                                 : 0);
    }
    out->allowed = pool + into;
    for (size_t row = 0; row < tiling->video_tiles; row++) {
        /* With references tiled, the first block is theirs. */
        size_t reference = blocks.count == 2 ?
            h3_veda_column_block_allowed(&blocks.blocks[0], row) : 0;
        const h3_veda_column_block *generated = &blocks.blocks[blocks.count - 1];
        out->allowed[2 * row] = (uint32_t)reference;
        out->allowed[2 * row + 1] =
            (uint32_t)h3_veda_column_block_allowed(generated, row);
    }
    h3_veda_column_blocks_free(&blocks);
    return 1;
}

void h3_veda_gpu_tables_free(h3_veda_gpu_tables *tables) {
    if (!tables) return;
    free(tables->order);
    memset(tables, 0, sizeof(*tables));
}
