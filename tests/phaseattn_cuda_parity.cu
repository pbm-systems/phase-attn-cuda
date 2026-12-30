// SPDX-License-Identifier: MIT
//
// Standalone CPU-vs-CUDA parity check for PhaseAttn v3.0 ggml-cuda backend.
// Build via cmake/nvcc against patched llama.cpp v1.2.0 (7b923e60af99239b876f33c192b736623ab573cf).
// Run on the target CUDA GPU host BEFORE launching llama-server with PhaseAttn KV types.
//
// Coverage notes:
//   - Exercises supports_op alignment guards (incl. ne0=64 rejection for PHASE_E8 blck_size=128).
//   - Exercises CPY (F32<->PHASE_*), SET_ROWS (F32 and BF16 src0, I64 and I32 indices), GET_ROWS.
//   - Exercises FLASH_ATTN_EXT across D=64, 128, 256, n_batch=1/2 (fattn-vec) and 16 (MMA_F16),
//     causal / -INFINITY masks, non-contiguous K/V views (to_fp16_nc_cuda), and
//     ggml_flash_attn_ext_rows (sparse QSA decode path with kv_rows != nullptr and -1 padding).
//   - Exercises LIGHTNING_INDEXER across vec, tile, and mma kernels.
//   - convert.cu helpers to_bf16_cuda / to_bf16_nc_cuda / to_fp32_nc_cuda are internal to
//     convert.cuh (not reachable while PHASE_* is excluded from MUL_MAT) and share the exact
//     dequantize_block_cuda<QK, QR, dequantize_phase_*> template exercised via to_fp16_cuda /
//     to_fp16_nc_cuda in test_flash_attn; to_fp32_cuda shares dequantize_block_cont_cuda with
//     to_fp16_cuda (note: ggml_cpy PHASE_* -> F32 below dispatches via cpy.cu::cpy_q_f32).

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cuda.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <random>
#include <utility>
#include <vector>

static int g_failures = 0;

#define CHECK(cond, ...)                                                       \
    do {                                                                       \
        if (!(cond)) {                                                         \
            std::fprintf(stderr, "FAIL [%s:%d]: ", __FILE__, __LINE__);        \
            std::fprintf(stderr, __VA_ARGS__);                                 \
            std::fprintf(stderr, "\n");                                        \
            ++g_failures;                                                      \
            return false;                                                      \
        }                                                                      \
    } while (0)

static ggml_backend_buffer_t alloc_ctx_buffers(ggml_backend_t backend, ggml_context * ctx) {
    return ggml_backend_alloc_ctx_tensors(ctx, backend);
}

static bool test_supports_op_guards(ggml_backend_dev_t dev) {
    const size_t mem = 64 * 1024 * 1024;
    ggml_init_params params = { mem, nullptr, true };
    ggml_context * ctx = ggml_init(params);
    CHECK(ctx != nullptr, "ggml_init failed");

    const ggml_type ptypes[] = { GGML_TYPE_PHASE_Q3, GGML_TYPE_PHASE_Q2, GGML_TYPE_PHASE_E8 };
    for (ggml_type pt : ptypes) {
        const int64_t bad_ne = 48; // not divisible by 64 or 128
        ggml_tensor * src_f32 = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, bad_ne, 4);
        ggml_tensor * dst_q   = ggml_new_tensor_2d(ctx, pt, bad_ne, 4);
        ggml_tensor * idx_i64 = ggml_new_tensor_1d(ctx, GGML_TYPE_I64, 4);
        ggml_tensor * idx_i32 = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 4);

        CHECK(!ggml_backend_dev_supports_op(dev, ggml_cpy(ctx, src_f32, dst_q)),
              "expected CPY F32->%s rejected for ne0=%lld", ggml_type_name(pt), (long long) bad_ne);
        CHECK(!ggml_backend_dev_supports_op(dev, ggml_cpy(ctx, dst_q, ggml_new_tensor_2d(ctx, GGML_TYPE_F32, bad_ne, 4))),
              "expected CPY %s->F32 rejected for ne0=%lld", ggml_type_name(pt), (long long) bad_ne);
        CHECK(!ggml_backend_dev_supports_op(dev, ggml_set_rows(ctx, dst_q, src_f32, idx_i64)),
              "expected SET_ROWS %s rejected for ne0=%lld", ggml_type_name(pt), (long long) bad_ne);
        CHECK(!ggml_backend_dev_supports_op(dev, ggml_get_rows(ctx, dst_q, idx_i32)),
              "expected GET_ROWS %s rejected for ne0=%lld", ggml_type_name(pt), (long long) bad_ne);
    }

    // PHASE_E8 uses blck_size=128, so ne0=64 (valid for Q3/Q2) MUST be rejected for E8.
    {
        const int64_t ne_e8_bad = 64;
        ggml_tensor * src_f32 = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, ne_e8_bad, 4);
        ggml_tensor * dst_e8  = ggml_new_tensor_2d(ctx, GGML_TYPE_PHASE_E8, ne_e8_bad, 4);
        ggml_tensor * idx_i64 = ggml_new_tensor_1d(ctx, GGML_TYPE_I64, 4);
        ggml_tensor * idx_i32 = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 4);

        CHECK(!ggml_backend_dev_supports_op(dev, ggml_cpy(ctx, src_f32, dst_e8)),
              "expected CPY F32->phase_e8 rejected for ne0=64");
        CHECK(!ggml_backend_dev_supports_op(dev, ggml_cpy(ctx, dst_e8, ggml_new_tensor_2d(ctx, GGML_TYPE_F32, ne_e8_bad, 4))),
              "expected CPY phase_e8->F32 rejected for ne0=64");
        CHECK(!ggml_backend_dev_supports_op(dev, ggml_set_rows(ctx, dst_e8, src_f32, idx_i64)),
              "expected SET_ROWS phase_e8 rejected for ne0=64");
        CHECK(!ggml_backend_dev_supports_op(dev, ggml_get_rows(ctx, dst_e8, idx_i32)),
              "expected GET_ROWS phase_e8 rejected for ne0=64");
    }

    ggml_free(ctx);
    std::printf("PASS supports_op alignment guards\n");
    return true;
}

static bool test_cpy_set_get_rows(ggml_backend_t backend, ggml_type pt, const std::vector<float> & src_data, int64_t n_dim, int64_t n_rows) {
    const int64_t n_elem = n_dim * n_rows;
    const size_t q_bytes = ggml_row_size(pt, n_dim) * (size_t) n_rows;

    std::vector<uint8_t> cpu_q(q_bytes);
    ggml_quantize_chunk(pt, src_data.data(), cpu_q.data(), 0, n_rows, n_dim, nullptr);

    std::vector<float> cpu_dq(n_elem);
    ggml_get_type_traits(pt)->to_float(cpu_q.data(), cpu_dq.data(), n_elem);

    // Prepare BF16-rounded input to exercise set-rows.cu BF16 widening path.
    std::vector<ggml_bf16_t> src_bf16(n_elem);
    std::vector<float> src_bf16_f32(n_elem);
    for (int64_t i = 0; i < n_elem; ++i) {
        src_bf16[i] = ggml_fp32_to_bf16(src_data[i]);
        src_bf16_f32[i] = ggml_bf16_to_fp32(src_bf16[i]);
    }
    std::vector<uint8_t> cpu_q_bf16(q_bytes);
    ggml_quantize_chunk(pt, src_bf16_f32.data(), cpu_q_bf16.data(), 0, n_rows, n_dim, nullptr);

    const size_t mem = 64 * 1024 * 1024;
    ggml_init_params params = { mem, nullptr, true };
    ggml_context * ctx = ggml_init(params);
    CHECK(ctx != nullptr, "ggml_init failed");

    ggml_tensor * t_src     = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_dim, n_rows);
    ggml_tensor * t_src_bf  = ggml_new_tensor_2d(ctx, GGML_TYPE_BF16, n_dim, n_rows);
    ggml_tensor * t_dst_q   = ggml_new_tensor_2d(ctx, pt, n_dim, n_rows);
    ggml_tensor * t_out_f   = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_dim, n_rows);
    ggml_tensor * t_set_q   = ggml_new_tensor_2d(ctx, pt, n_dim, n_rows);
    ggml_tensor * t_set_qbf = ggml_new_tensor_2d(ctx, pt, n_dim, n_rows);
    ggml_tensor * t_idx64   = ggml_new_tensor_1d(ctx, GGML_TYPE_I64, n_rows);
    ggml_tensor * t_idx32   = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, n_rows);

    ggml_tensor * op_q     = ggml_cpy(ctx, t_src, t_dst_q);
    ggml_tensor * op_dq    = ggml_cpy(ctx, op_q, t_out_f);
    ggml_tensor * op_sr    = ggml_set_rows(ctx, t_set_q, t_src, t_idx64);
    ggml_tensor * op_gr    = ggml_get_rows(ctx, op_sr, t_idx32);
    ggml_tensor * op_sr_bf = ggml_set_rows(ctx, t_set_qbf, t_src_bf, t_idx64);

    ggml_tensor * t_set_q32 = ggml_new_tensor_2d(ctx, pt, n_dim, n_rows);
    ggml_tensor * op_sr32   = ggml_set_rows(ctx, t_set_q32, t_src, t_idx32);
    ggml_tensor * op_gr32   = ggml_get_rows(ctx, op_sr32, t_idx32);

    ggml_tensor * t_iso_q   = ggml_new_tensor_2d(ctx, pt, n_dim, n_rows);
    ggml_tensor * t_iso_f   = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_dim, n_rows);
    ggml_tensor * op_iso_dq = ggml_cpy(ctx, t_iso_q, t_iso_f);

    ggml_backend_buffer_t buf = alloc_ctx_buffers(backend, ctx);
    CHECK(buf != nullptr, "alloc failed");

    std::vector<int64_t> idx64(n_rows);
    std::vector<int32_t> idx32(n_rows);
    for (int64_t r = 0; r < n_rows; ++r) {
        idx64[r] = n_rows - 1 - r; // reverse order tests indirection
        idx32[r] = (int32_t) (n_rows - 1 - r);
    }

    ggml_backend_tensor_set(t_src,    src_data.data(), 0, src_data.size() * sizeof(float));
    ggml_backend_tensor_set(t_src_bf, src_bf16.data(), 0, src_bf16.size() * sizeof(ggml_bf16_t));
    ggml_backend_tensor_set(t_idx64,  idx64.data(),    0, idx64.size() * sizeof(int64_t));
    ggml_backend_tensor_set(t_idx32,  idx32.data(),    0, idx32.size() * sizeof(int32_t));

    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, op_q);
    ggml_build_forward_expand(gf, op_dq);
    ggml_build_forward_expand(gf, op_sr);
    ggml_build_forward_expand(gf, op_gr);
    ggml_build_forward_expand(gf, op_sr_bf);
    ggml_build_forward_expand(gf, op_sr32);
    ggml_build_forward_expand(gf, op_gr32);
    CHECK(ggml_backend_graph_compute(backend, gf) == GGML_STATUS_SUCCESS, "graph compute failed for %s", ggml_type_name(pt));

    std::vector<uint8_t> gpu_q(q_bytes), gpu_sr_q(q_bytes), gpu_sr_bf(q_bytes), gpu_sr32_q(q_bytes);
    std::vector<float> gpu_dq(n_elem), gpu_gr(n_elem), gpu_gr32(n_elem);
    ggml_backend_tensor_get(t_dst_q,   gpu_q.data(),      0, q_bytes);
    ggml_backend_tensor_get(t_out_f,   gpu_dq.data(),     0, n_elem * sizeof(float));
    ggml_backend_tensor_get(t_set_q,   gpu_sr_q.data(),   0, q_bytes);
    ggml_backend_tensor_get(t_set_qbf, gpu_sr_bf.data(),  0, q_bytes);
    ggml_backend_tensor_get(op_gr,     gpu_gr.data(),     0, n_elem * sizeof(float));
    ggml_backend_tensor_get(t_set_q32, gpu_sr32_q.data(), 0, q_bytes);
    ggml_backend_tensor_get(op_gr32,   gpu_gr32.data(),   0, n_elem * sizeof(float));

    const size_t row_bytes = ggml_row_size(pt, n_dim);
    int64_t diff_bytes_cpy = 0, diff_bytes_sr64 = 0, diff_bytes_sr32 = 0, diff_bytes_sr_bf = 0;
    for (size_t i = 0; i < q_bytes; ++i) {
        if (cpu_q[i] != gpu_q[i]) ++diff_bytes_cpy;
    }
    for (int64_t r = 0; r < n_rows; ++r) {
        const size_t src_off = (size_t) r * row_bytes;
        const size_t dst_off = (size_t) idx64[r] * row_bytes;
        for (size_t b = 0; b < row_bytes; ++b) {
            if (cpu_q[src_off + b] != gpu_sr_q[dst_off + b]) ++diff_bytes_sr64;
            if (cpu_q[src_off + b] != gpu_sr32_q[dst_off + b]) ++diff_bytes_sr32;
            if (cpu_q_bf16[src_off + b] != gpu_sr_bf[dst_off + b]) ++diff_bytes_sr_bf;
        }
    }

    float max_dq_err = 0.0f, max_gr_err = 0.0f, max_gr32_err = 0.0f;
    for (int64_t i = 0; i < n_elem; ++i) {
        max_dq_err   = std::max(max_dq_err,   std::fabs(cpu_dq[i] - gpu_dq[i]));
        max_gr_err   = std::max(max_gr_err,   std::fabs(cpu_dq[i] - gpu_gr[i]));
        max_gr32_err = std::max(max_gr32_err, std::fabs(cpu_dq[i] - gpu_gr32[i]));
    }

    // Also feed exact CPU quantized bytes to CUDA dequant to test dequant path in isolation.
    ggml_backend_tensor_set(t_iso_q, cpu_q.data(), 0, q_bytes);
    ggml_cgraph * gf_dq = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf_dq, op_iso_dq);
    CHECK(ggml_backend_graph_compute(backend, gf_dq) == GGML_STATUS_SUCCESS, "isolated dq compute failed");
    std::vector<float> iso_dq(n_elem);
    ggml_backend_tensor_get(t_iso_f, iso_dq.data(), 0, n_elem * sizeof(float));
    float max_iso_err = 0.0f;
    for (int64_t i = 0; i < n_elem; ++i) {
        max_iso_err = std::max(max_iso_err, std::fabs(cpu_dq[i] - iso_dq[i]));
    }

    ggml_backend_buffer_free(buf);
    ggml_free(ctx);

    CHECK(max_iso_err == 0.0f, "%s isolated dequant mismatch: max_err=%g", ggml_type_name(pt), max_iso_err);
    CHECK(diff_bytes_cpy == 0 && diff_bytes_sr64 == 0 && diff_bytes_sr32 == 0 && diff_bytes_sr_bf == 0,
          "%s quant byte mismatch: cpy=%lld sr64=%lld sr32=%lld sr_bf16=%lld (max_dq=%g max_gr=%g max_gr32=%g)",
          ggml_type_name(pt), (long long) diff_bytes_cpy, (long long) diff_bytes_sr64,
          (long long) diff_bytes_sr32, (long long) diff_bytes_sr_bf,
          max_dq_err, max_gr_err, max_gr32_err);
    std::printf("PASS cpy/set_rows(i64,i32,bf16)/get_rows %s: 0 byte diffs, max_iso_dq_err=0\n", ggml_type_name(pt));
    return true;
}

static bool test_flash_attn(
    ggml_backend_t backend,
    ggml_type tk,
    ggml_type tv,
    int64_t D,
    int64_t n_batch,
    bool use_mask_inf,
    bool non_contig_kv,
    std::mt19937 & rng
) {
    const int64_t n_head = 16;
    const int64_t n_head_kv = 2;
    const int64_t n_kv = 256; // exact multiple of FATTN_KQ_STRIDE so fattn-vec dispatches for n_batch <= 2
    const float scale = 1.0f / std::sqrt((float) D);
    const float neg_inf = -std::numeric_limits<float>::infinity();

    std::normal_distribution<float> nd(0.0f, 0.5f);
    std::vector<float> q_f(D * n_batch * n_head);
    std::vector<float> k_f(D * n_kv * n_head_kv);
    std::vector<float> v_f(D * n_kv * n_head_kv);
    for (auto & x : q_f) x = nd(rng);
    for (auto & x : k_f) x = nd(rng);
    for (auto & x : v_f) x = nd(rng);

    const size_t k_row_bytes = ggml_row_size(tk, D);
    const size_t v_row_bytes = ggml_row_size(tv, D);
    std::vector<uint8_t> k_q(k_row_bytes * (size_t) (n_kv * n_head_kv));
    std::vector<uint8_t> v_q(v_row_bytes * (size_t) (n_kv * n_head_kv));
    ggml_quantize_chunk(tk, k_f.data(), k_q.data(), 0, n_kv * n_head_kv, D, nullptr);
    ggml_quantize_chunk(tv, v_f.data(), v_q.data(), 0, n_kv * n_head_kv, D, nullptr);

    std::vector<float> k_dq(k_f.size()), v_dq(v_f.size());
    ggml_get_type_traits(tk)->to_float(k_q.data(), k_dq.data(), (int64_t) k_f.size());
    ggml_get_type_traits(tv)->to_float(v_q.data(), v_dq.data(), (int64_t) v_f.size());

    // Mask [n_kv, n_batch, 1, 1]: causal/tail -INFINITY when requested, else all zeros.
    std::vector<ggml_fp16_t> mask_h((size_t) (n_kv * n_batch), ggml_fp32_to_fp16(0.0f));
    std::vector<float> mask_f((size_t) (n_kv * n_batch), 0.0f);
    if (use_mask_inf) {
        for (int64_t b = 0; b < n_batch; ++b) {
            const int64_t valid_end = (n_batch == 1) ? (n_kv - 64) : (n_kv - n_batch + b + 1);
            for (int64_t kv = valid_end; kv < n_kv; ++kv) {
                mask_f[b * n_kv + kv] = neg_inf;
                mask_h[b * n_kv + kv] = ggml_fp32_to_fp16(neg_inf);
            }
        }
    }

    // CPU reference attention matching ggml_flash_attn_ext output layout [D, n_head, n_batch].
    std::vector<float> ref(D * n_head * n_batch, 0.0f);
    const int64_t gqa = n_head / n_head_kv;
    for (int64_t b = 0; b < n_batch; ++b) {
        for (int64_t h = 0; h < n_head; ++h) {
            const int64_t hkv = h / gqa;
            const float * qp = q_f.data() + ((h * n_batch) + b) * D;
            std::vector<float> logits(n_kv);
            float m = neg_inf;
            for (int64_t kv = 0; kv < n_kv; ++kv) {
                const float mv = mask_f[b * n_kv + kv];
                if (!std::isfinite(mv)) {
                    logits[kv] = neg_inf;
                    continue;
                }
                const float * kp = k_dq.data() + ((hkv * n_kv) + kv) * D;
                double dot = 0.0;
                for (int64_t d = 0; d < D; ++d) dot += (double) qp[d] * (double) kp[d];
                logits[kv] = (float) (dot * scale) + mv;
                m = std::max(m, logits[kv]);
            }
            double sum = 0.0;
            for (int64_t kv = 0; kv < n_kv; ++kv) {
                logits[kv] = std::isfinite(logits[kv]) ? std::exp(logits[kv] - m) : 0.0f;
                sum += logits[kv];
            }
            float * out = ref.data() + ((b * n_head) + h) * D;
            for (int64_t d = 0; d < D; ++d) {
                double acc = 0.0;
                for (int64_t kv = 0; kv < n_kv; ++kv) {
                    if (logits[kv] == 0.0f) continue;
                    const float * vp = v_dq.data() + ((hkv * n_kv) + kv) * D;
                    acc += (double) logits[kv] * (double) vp[d];
                }
                out[d] = (float) (acc / sum);
            }
        }
    }

    const size_t mem = 64 * 1024 * 1024;
    ggml_init_params params = { mem, nullptr, true };
    ggml_context * ctx = ggml_init(params);
    CHECK(ctx != nullptr, "ggml_init failed");

    ggml_tensor * t_q     = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, D, n_batch, n_head, 1);
    ggml_tensor * t_k_buf = ggml_new_tensor_4d(ctx, tk, D, non_contig_kv ? (2 * n_kv) : n_kv, n_head_kv, 1);
    ggml_tensor * t_v_buf = ggml_new_tensor_4d(ctx, tv, D, non_contig_kv ? (2 * n_kv) : n_kv, n_head_kv, 1);
    ggml_tensor * t_k     = non_contig_kv
        ? ggml_view_4d(ctx, t_k_buf, D, n_kv, n_head_kv, 1,
                       2 * k_row_bytes, 2 * k_row_bytes * n_kv, 2 * k_row_bytes * n_kv * n_head_kv, 0)
        : t_k_buf;
    ggml_tensor * t_v     = non_contig_kv
        ? ggml_view_4d(ctx, t_v_buf, D, n_kv, n_head_kv, 1,
                       2 * v_row_bytes, 2 * v_row_bytes * n_kv, 2 * v_row_bytes * n_kv * n_head_kv, 0)
        : t_v_buf;
    ggml_tensor * t_mask  = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, n_kv, n_batch, 1, 1);
    ggml_tensor * op      = ggml_flash_attn_ext(ctx, t_q, t_k, t_v, t_mask, scale, 0.0f, 0.0f);

    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
    CHECK(buf != nullptr, "alloc failed");
    ggml_backend_tensor_set(t_q,    q_f.data(),    0, q_f.size() * sizeof(float));
    ggml_backend_tensor_set(t_mask, mask_h.data(), 0, mask_h.size() * sizeof(ggml_fp16_t));
    if (non_contig_kv) {
        // Interleave valid rows with distinct quantized sentinel rows so any stride bug fails immediately.
        std::vector<float> sentinel_f(D, -2.5f);
        std::vector<uint8_t> k_sent(k_row_bytes), v_sent(v_row_bytes);
        ggml_quantize_chunk(tk, sentinel_f.data(), k_sent.data(), 0, 1, D, nullptr);
        ggml_quantize_chunk(tv, sentinel_f.data(), v_sent.data(), 0, 1, D, nullptr);
        std::vector<uint8_t> k_pad(k_q.size() * 2), v_pad(v_q.size() * 2);
        for (int64_t r = 0; r < n_kv * n_head_kv; ++r) {
            std::memcpy(k_pad.data() + (size_t) (2 * r) * k_row_bytes, k_q.data() + (size_t) r * k_row_bytes, k_row_bytes);
            std::memcpy(k_pad.data() + (size_t) (2 * r + 1) * k_row_bytes, k_sent.data(), k_row_bytes);
            std::memcpy(v_pad.data() + (size_t) (2 * r) * v_row_bytes, v_q.data() + (size_t) r * v_row_bytes, v_row_bytes);
            std::memcpy(v_pad.data() + (size_t) (2 * r + 1) * v_row_bytes, v_sent.data(), v_row_bytes);
        }
        ggml_backend_tensor_set(t_k_buf, k_pad.data(), 0, k_pad.size());
        ggml_backend_tensor_set(t_v_buf, v_pad.data(), 0, v_pad.size());
    } else {
        ggml_backend_tensor_set(t_k_buf, k_q.data(), 0, k_q.size());
        ggml_backend_tensor_set(t_v_buf, v_q.data(), 0, v_q.size());
    }

    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, op);
    CHECK(ggml_backend_graph_compute(backend, gf) == GGML_STATUS_SUCCESS,
          "flash_attn_ext failed for %s-%s D=%lld n_batch=%lld nc=%d",
          ggml_type_name(tk), ggml_type_name(tv), (long long) D, (long long) n_batch, (int) non_contig_kv);

    std::vector<float> got(ref.size());
    ggml_backend_tensor_get(op, got.data(), 0, got.size() * sizeof(float));
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);

    float max_abs = 0.0f;
    double l2_err = 0.0, l2_ref = 0.0;
    for (size_t i = 0; i < ref.size(); ++i) {
        CHECK(std::isfinite(got[i]), "non-finite FA output for %s-%s D=%lld n_batch=%lld",
              ggml_type_name(tk), ggml_type_name(tv), (long long) D, (long long) n_batch);
        float d = std::fabs(got[i] - ref[i]);
        max_abs = std::max(max_abs, d);
        l2_err += (double) d * d;
        l2_ref += (double) ref[i] * ref[i];
    }
    const double rel_l2 = std::sqrt(l2_err / std::max(l2_ref, 1e-30));
    // Note: V_DOT2_F32_F16_AVAILABLE is AMD HIP only (common-math.cuh:81-83).
    // On NVIDIA CUDA, fattn-vec uses float2 Q_reg/VKQ and only MMA_F16 stages K/V in FP16 via convert.cu.
    CHECK(max_abs < 5e-3f && rel_l2 < 5e-3,
          "FA mismatch %s-%s D=%lld n_batch=%lld mask=%d nc=%d: max_abs=%g rel_l2=%g",
          ggml_type_name(tk), ggml_type_name(tv), (long long) D, (long long) n_batch,
          (int) use_mask_inf, (int) non_contig_kv, max_abs, rel_l2);
    std::printf("PASS flash_attn_ext %s-%s (D=%lld, n_batch=%lld, mask_inf=%d, nc=%d): max_abs=%.6f rel_l2=%.6f\n",
                ggml_type_name(tk), ggml_type_name(tv), (long long) D, (long long) n_batch,
                (int) use_mask_inf, (int) non_contig_kv, max_abs, rel_l2);
    return true;
}

static bool test_flash_attn_rows(ggml_backend_t backend, ggml_type tk, ggml_type tv, std::mt19937 & rng) {
    // Sparse QSA decode path: fattn-vec.cuh:606 restricts kv_rows to Q->ne[1] == 1 and softcap == 0.
    const int64_t D = 256;
    const int64_t n_batch = 1;
    const int64_t n_head = 16;
    const int64_t n_head_kv = 2;
    const int64_t n_rows = 300;
    const int64_t n_kv = 256; // 220 valid rows + 36 negative (-1) padding rows masked to -INFINITY
    const int64_t ne3 = 2;
    const float scale = 1.0f / std::sqrt((float) D);
    const float neg_inf = -std::numeric_limits<float>::infinity();

    std::normal_distribution<float> nd(0.0f, 0.5f);
    std::vector<float> q_f(D * n_batch * n_head * ne3);
    std::vector<float> k_f(D * n_rows * n_head_kv);
    std::vector<float> v_f(D * n_rows * n_head_kv);
    for (auto & x : q_f) x = nd(rng);
    for (auto & x : k_f) x = nd(rng);
    for (auto & x : v_f) x = nd(rng);

    std::vector<uint8_t> k_q(ggml_row_size(tk, D) * (size_t) (n_rows * n_head_kv));
    std::vector<uint8_t> v_q(ggml_row_size(tv, D) * (size_t) (n_rows * n_head_kv));
    ggml_quantize_chunk(tk, k_f.data(), k_q.data(), 0, n_rows * n_head_kv, D, nullptr);
    ggml_quantize_chunk(tv, v_f.data(), v_q.data(), 0, n_rows * n_head_kv, D, nullptr);

    std::vector<float> k_dq(k_f.size()), v_dq(v_f.size());
    ggml_get_type_traits(tk)->to_float(k_q.data(), k_dq.data(), (int64_t) k_f.size());
    ggml_get_type_traits(tv)->to_float(v_q.data(), v_dq.data(), (int64_t) v_f.size());

    std::vector<int32_t> kv_rows((size_t) (n_kv * ne3), -1);
    std::vector<ggml_fp16_t> mask_h((size_t) (n_kv * n_batch * ne3), ggml_fp32_to_fp16(neg_inf));
    for (int64_t i3 = 0; i3 < ne3; ++i3) {
        for (int64_t i = 0; i < 220; ++i) {
            kv_rows[i3 * n_kv + i] = (int32_t) ((i3 * 37 + (n_rows - 1 - i)) % n_rows);
            mask_h[i3 * n_kv + i] = ggml_fp32_to_fp16(0.0f);
        }
    }

    std::vector<float> ref(D * n_head * n_batch * ne3, 0.0f);
    const int64_t gqa = n_head / n_head_kv;
    for (int64_t i3 = 0; i3 < ne3; ++i3) {
        for (int64_t h = 0; h < n_head; ++h) {
            const int64_t hkv = h / gqa;
            const float * qp = q_f.data() + ((i3 * n_head) + h) * D;
            std::vector<float> logits(n_kv, neg_inf);
            float m = neg_inf;
            for (int64_t i = 0; i < n_kv; ++i) {
                const int32_t r = kv_rows[i3 * n_kv + i];
                if (r < 0) continue;
                const float * kp = k_dq.data() + ((hkv * n_rows) + r) * D;
                double dot = 0.0;
                for (int64_t d = 0; d < D; ++d) dot += (double) qp[d] * (double) kp[d];
                logits[i] = (float) (dot * scale);
                m = std::max(m, logits[i]);
            }
            double sum = 0.0;
            for (int64_t i = 0; i < n_kv; ++i) {
                logits[i] = (kv_rows[i3 * n_kv + i] >= 0) ? std::exp(logits[i] - m) : 0.0f;
                sum += logits[i];
            }
            float * out = ref.data() + ((i3 * n_head) + h) * D;
            for (int64_t d = 0; d < D; ++d) {
                double acc = 0.0;
                for (int64_t i = 0; i < n_kv; ++i) {
                    const int32_t r = kv_rows[i3 * n_kv + i];
                    if (r < 0) continue;
                    const float * vp = v_dq.data() + ((hkv * n_rows) + r) * D;
                    acc += (double) logits[i] * (double) vp[d];
                }
                out[d] = (float) (acc / sum);
            }
        }
    }

    const size_t mem = 64 * 1024 * 1024;
    ggml_init_params params = { mem, nullptr, true };
    ggml_context * ctx = ggml_init(params);
    CHECK(ctx != nullptr, "ggml_init failed");

    ggml_tensor * t_q    = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, D, n_batch, n_head, ne3);
    ggml_tensor * t_k    = ggml_new_tensor_4d(ctx, tk, D, n_rows, n_head_kv, 1);
    ggml_tensor * t_v    = ggml_new_tensor_4d(ctx, tv, D, n_rows, n_head_kv, 1);
    ggml_tensor * t_mask = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, n_kv, n_batch, 1, ne3);
    ggml_tensor * t_rows = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n_kv, ne3);
    ggml_tensor * op     = ggml_flash_attn_ext_rows(ctx, t_q, t_k, t_v, t_mask, t_rows, scale, 0.0f, 0.0f);

    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
    CHECK(buf != nullptr, "alloc failed");
    ggml_backend_tensor_set(t_q,    q_f.data(),     0, q_f.size() * sizeof(float));
    ggml_backend_tensor_set(t_k,    k_q.data(),     0, k_q.size());
    ggml_backend_tensor_set(t_v,    v_q.data(),     0, v_q.size());
    ggml_backend_tensor_set(t_mask, mask_h.data(),  0, mask_h.size() * sizeof(ggml_fp16_t));
    ggml_backend_tensor_set(t_rows, kv_rows.data(), 0, kv_rows.size() * sizeof(int32_t));

    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, op);
    CHECK(ggml_backend_graph_compute(backend, gf) == GGML_STATUS_SUCCESS,
          "flash_attn_ext_rows failed for %s-%s", ggml_type_name(tk), ggml_type_name(tv));

    std::vector<float> got(ref.size());
    ggml_backend_tensor_get(op, got.data(), 0, got.size() * sizeof(float));
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);

    float max_abs = 0.0f;
    double l2_err = 0.0, l2_ref = 0.0;
    for (size_t i = 0; i < ref.size(); ++i) {
        CHECK(std::isfinite(got[i]), "non-finite FA_ROWS output for %s-%s", ggml_type_name(tk), ggml_type_name(tv));
        float d = std::fabs(got[i] - ref[i]);
        max_abs = std::max(max_abs, d);
        l2_err += (double) d * d;
        l2_ref += (double) ref[i] * ref[i];
    }
    const double rel_l2 = std::sqrt(l2_err / std::max(l2_ref, 1e-30));
    CHECK(max_abs < 5e-3f && rel_l2 < 5e-3,
          "FA_ROWS mismatch %s-%s: max_abs=%g rel_l2=%g",
          ggml_type_name(tk), ggml_type_name(tv), max_abs, rel_l2);
    std::printf("PASS flash_attn_ext_rows %s-%s (D=256, ne3=2, pad=-1): max_abs=%.6f rel_l2=%.6f\n",
                ggml_type_name(tk), ggml_type_name(tv), max_abs, rel_l2);
    return true;
}

static bool test_lightning_indexer(ggml_backend_t backend, ggml_type tk, int64_t n_head, int64_t n_batch, std::mt19937 & rng) {
    const int64_t D = 128;
    const int64_t n_kv = 128;
    std::normal_distribution<float> nd(0.0f, 0.5f);
    std::vector<float> q_f(D * n_head * n_batch);
    std::vector<float> k_f(D * n_kv);
    std::vector<float> w_f(n_head * n_batch, 1.0f / std::sqrt((float) D));
    for (auto & x : q_f) x = nd(rng);
    for (auto & x : k_f) x = nd(rng);

    std::vector<uint8_t> k_q(ggml_row_size(tk, D) * (size_t) n_kv);
    ggml_quantize_chunk(tk, k_f.data(), k_q.data(), 0, n_kv, D, nullptr);
    std::vector<float> k_dq(k_f.size());
    ggml_get_type_traits(tk)->to_float(k_q.data(), k_dq.data(), (int64_t) k_f.size());

    std::vector<ggml_fp16_t> mask_h((size_t) (n_kv * n_batch), ggml_fp32_to_fp16(0.0f));
    std::vector<float> ref(n_kv * n_batch, 0.0f);
    for (int64_t b = 0; b < n_batch; ++b) {
        for (int64_t kv = 0; kv < n_kv; ++kv) {
            double s = 0.0;
            for (int64_t h = 0; h < n_head; ++h) {
                double dot = 0.0;
                const float * qp = q_f.data() + ((b * n_head) + h) * D;
                const float * kp = k_dq.data() + kv * D;
                for (int64_t d = 0; d < D; ++d) dot += (double) qp[d] * (double) kp[d];
                if (dot > 0.0) s += dot * (double) w_f[b * n_head + h];
            }
            ref[b * n_kv + kv] = (float) s;
        }
    }

    const size_t mem = 64 * 1024 * 1024;
    ggml_init_params params = { mem, nullptr, true };
    ggml_context * ctx = ggml_init(params);
    CHECK(ctx != nullptr, "ggml_init failed");

    ggml_tensor * t_q    = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, D, n_head, n_batch, 1);
    ggml_tensor * t_k    = ggml_new_tensor_4d(ctx, tk, D, 1, n_kv, 1);
    ggml_tensor * t_w    = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, n_head, n_batch, 1, 1);
    ggml_tensor * t_mask = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, n_kv, n_batch, 1, 1);
    ggml_tensor * op     = ggml_lightning_indexer(ctx, t_q, t_k, t_w, t_mask);

    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
    CHECK(buf != nullptr, "alloc failed");
    ggml_backend_tensor_set(t_q,    q_f.data(),    0, q_f.size() * sizeof(float));
    ggml_backend_tensor_set(t_k,    k_q.data(),    0, k_q.size());
    ggml_backend_tensor_set(t_w,    w_f.data(),    0, w_f.size() * sizeof(float));
    ggml_backend_tensor_set(t_mask, mask_h.data(), 0, mask_h.size() * sizeof(ggml_fp16_t));

    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, op);
    CHECK(ggml_backend_graph_compute(backend, gf) == GGML_STATUS_SUCCESS,
          "lightning_indexer failed for %s h=%lld b=%lld", ggml_type_name(tk), (long long) n_head, (long long) n_batch);

    std::vector<float> got(ref.size());
    ggml_backend_tensor_get(op, got.data(), 0, got.size() * sizeof(float));
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);

    float max_abs = 0.0f;
    for (size_t i = 0; i < ref.size(); ++i) {
        CHECK(std::isfinite(got[i]), "non-finite indexer output");
        max_abs = std::max(max_abs, std::fabs(got[i] - ref[i]));
    }
    const float tol = (n_head >= 16) ? 5e-2f : 5e-3f; // mma stages K/Q in half
    CHECK(max_abs < tol, "indexer mismatch %s h=%lld b=%lld: max_abs=%g (tol=%g)",
          ggml_type_name(tk), (long long) n_head, (long long) n_batch, max_abs, tol);
    std::printf("PASS lightning_indexer %s (h=%lld, b=%lld): max_abs=%.6f\n",
                ggml_type_name(tk), (long long) n_head, (long long) n_batch, max_abs);
    return true;
}

static bool bench_flash_attn_decode(ggml_backend_t backend, ggml_type tk, ggml_type tv, std::mt19937 & rng) {
    const int64_t D = 256;
    const int64_t n_head = 16;
    const int64_t n_head_kv = 2;
    const int64_t n_kv = 2048;
    const int64_t n_batch = 1;
    const float scale = 1.0f / std::sqrt((float) D);

    std::normal_distribution<float> nd(0.0f, 0.5f);
    std::vector<float> q_f(D * n_batch * n_head);
    std::vector<float> k_f(D * n_kv * n_head_kv);
    std::vector<float> v_f(D * n_kv * n_head_kv);
    for (auto & x : q_f) x = nd(rng);
    for (auto & x : k_f) x = nd(rng);
    for (auto & x : v_f) x = nd(rng);

    std::vector<uint8_t> k_q(ggml_row_size(tk, D) * (size_t) (n_kv * n_head_kv));
    std::vector<uint8_t> v_q(ggml_row_size(tv, D) * (size_t) (n_kv * n_head_kv));
    ggml_quantize_chunk(tk, k_f.data(), k_q.data(), 0, n_kv * n_head_kv, D, nullptr);
    ggml_quantize_chunk(tv, v_f.data(), v_q.data(), 0, n_kv * n_head_kv, D, nullptr);
    std::vector<ggml_fp16_t> mask_h((size_t) (n_kv * n_batch), ggml_fp32_to_fp16(0.0f));

    const size_t mem = 64 * 1024 * 1024;
    ggml_init_params params = { mem, nullptr, true };
    ggml_context * ctx = ggml_init(params);
    CHECK(ctx != nullptr, "bench_flash_attn_decode ggml_init failed");

    ggml_tensor * t_q    = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, D, n_batch, n_head, 1);
    ggml_tensor * t_k    = ggml_new_tensor_4d(ctx, tk, D, n_kv, n_head_kv, 1);
    ggml_tensor * t_v    = ggml_new_tensor_4d(ctx, tv, D, n_kv, n_head_kv, 1);
    ggml_tensor * t_mask = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, n_kv, n_batch, 1, 1);
    ggml_tensor * op     = ggml_flash_attn_ext(ctx, t_q, t_k, t_v, t_mask, scale, 0.0f, 0.0f);

    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
    if (!buf) { ggml_free(ctx); CHECK(false, "bench_flash_attn_decode alloc failed"); }
    ggml_backend_tensor_set(t_q,    q_f.data(),    0, q_f.size() * sizeof(float));
    ggml_backend_tensor_set(t_k,    k_q.data(),    0, k_q.size());
    ggml_backend_tensor_set(t_v,    v_q.data(),    0, v_q.size());
    ggml_backend_tensor_set(t_mask, mask_h.data(), 0, mask_h.size() * sizeof(ggml_fp16_t));

    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, op);
    const int n_warm = 20, n_iter = 100;
    bool ok = true;
    for (int i = 0; i < n_warm && ok; ++i) ok = (ggml_backend_graph_compute(backend, gf) == GGML_STATUS_SUCCESS);
    ggml_backend_synchronize(backend);
    const auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < n_iter && ok; ++i) ok = (ggml_backend_graph_compute(backend, gf) == GGML_STATUS_SUCCESS);
    ggml_backend_synchronize(backend);
    const auto t1 = std::chrono::steady_clock::now();
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    CHECK(ok, "bench_flash_attn_decode compute failed for %s-%s", ggml_type_name(tk), ggml_type_name(tv));
    const double us = std::chrono::duration<double, std::micro>(t1 - t0).count() / (double) n_iter;
    std::printf("BENCH flash_attn_ext %-9s-%-9s (D=256, n_kv=2048, b=1): %7.2f us/iter\n",
                ggml_type_name(tk), ggml_type_name(tv), us);
    return true;
}

static bool bench_flash_attn_rows(ggml_backend_t backend, ggml_type tk, ggml_type tv, std::mt19937 & rng) {
    const int64_t D = 256;
    const int64_t n_head = 16;
    const int64_t n_head_kv = 2;
    const int64_t n_rows = 8192;
    const int64_t n_kv = 2048;
    const float scale = 1.0f / std::sqrt((float) D);

    std::normal_distribution<float> nd(0.0f, 0.5f);
    std::vector<float> q_f(D * n_head);
    std::vector<float> k_f(D * n_rows * n_head_kv);
    std::vector<float> v_f(D * n_rows * n_head_kv);
    for (auto & x : q_f) x = nd(rng);
    for (auto & x : k_f) x = nd(rng);
    for (auto & x : v_f) x = nd(rng);

    std::vector<uint8_t> k_q(ggml_row_size(tk, D) * (size_t) (n_rows * n_head_kv));
    std::vector<uint8_t> v_q(ggml_row_size(tv, D) * (size_t) (n_rows * n_head_kv));
    ggml_quantize_chunk(tk, k_f.data(), k_q.data(), 0, n_rows * n_head_kv, D, nullptr);
    ggml_quantize_chunk(tv, v_f.data(), v_q.data(), 0, n_rows * n_head_kv, D, nullptr);

    std::vector<int32_t> kv_rows((size_t) n_kv);
    for (int64_t i = 0; i < n_kv; ++i) kv_rows[i] = (int32_t) ((i * 73) % n_rows);
    std::vector<ggml_fp16_t> mask_h((size_t) n_kv, ggml_fp32_to_fp16(0.0f));

    const size_t mem = 64 * 1024 * 1024;
    ggml_init_params params = { mem, nullptr, true };
    ggml_context * ctx = ggml_init(params);
    CHECK(ctx != nullptr, "bench_flash_attn_rows ggml_init failed");

    ggml_tensor * t_q    = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, D, 1, n_head, 1);
    ggml_tensor * t_k    = ggml_new_tensor_4d(ctx, tk, D, n_rows, n_head_kv, 1);
    ggml_tensor * t_v    = ggml_new_tensor_4d(ctx, tv, D, n_rows, n_head_kv, 1);
    ggml_tensor * t_mask = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, n_kv, 1, 1, 1);
    ggml_tensor * t_rows = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n_kv, 1);
    ggml_tensor * op     = ggml_flash_attn_ext_rows(ctx, t_q, t_k, t_v, t_mask, t_rows, scale, 0.0f, 0.0f);

    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
    if (!buf) { ggml_free(ctx); CHECK(false, "bench_flash_attn_rows alloc failed"); }
    ggml_backend_tensor_set(t_q,    q_f.data(),     0, q_f.size() * sizeof(float));
    ggml_backend_tensor_set(t_k,    k_q.data(),     0, k_q.size());
    ggml_backend_tensor_set(t_v,    v_q.data(),     0, v_q.size());
    ggml_backend_tensor_set(t_mask, mask_h.data(),  0, mask_h.size() * sizeof(ggml_fp16_t));
    ggml_backend_tensor_set(t_rows, kv_rows.data(), 0, kv_rows.size() * sizeof(int32_t));

    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, op);
    const int n_warm = 20, n_iter = 100;
    bool ok = true;
    for (int i = 0; i < n_warm && ok; ++i) ok = (ggml_backend_graph_compute(backend, gf) == GGML_STATUS_SUCCESS);
    ggml_backend_synchronize(backend);
    const auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < n_iter && ok; ++i) ok = (ggml_backend_graph_compute(backend, gf) == GGML_STATUS_SUCCESS);
    ggml_backend_synchronize(backend);
    const auto t1 = std::chrono::steady_clock::now();
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    CHECK(ok, "bench_flash_attn_rows compute failed for %s-%s", ggml_type_name(tk), ggml_type_name(tv));
    const double us = std::chrono::duration<double, std::micro>(t1 - t0).count() / (double) n_iter;
    std::printf("BENCH flash_attn_ext_rows %-9s-%-9s (D=256, top_k=2048, n_rows=8192): %7.2f us/iter\n",
                ggml_type_name(tk), ggml_type_name(tv), us);
    return true;
}

static bool bench_set_rows(ggml_backend_t backend, ggml_type pt, std::mt19937 & rng) {
    const int64_t n_dim = 256;
    const int64_t n_rows = 8192; // 8 MiB F32 input so timings reflect encoder/bandwidth, not launch overhead
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> data((size_t) (n_dim * n_rows));
    for (auto & x : data) x = nd(rng);

    const size_t mem = 64 * 1024 * 1024;
    ggml_init_params params = { mem, nullptr, true };
    ggml_context * ctx = ggml_init(params);
    CHECK(ctx != nullptr, "bench_set_rows ggml_init failed");

    ggml_tensor * t_src = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_dim, n_rows);
    ggml_tensor * t_dst = ggml_new_tensor_2d(ctx, pt, n_dim, n_rows);
    ggml_tensor * t_idx = ggml_new_tensor_1d(ctx, GGML_TYPE_I64, n_rows);
    ggml_tensor * op    = ggml_set_rows(ctx, t_dst, t_src, t_idx);

    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
    if (!buf) { ggml_free(ctx); CHECK(false, "bench_set_rows alloc failed"); }
    std::vector<int64_t> idx((size_t) n_rows);
    for (int64_t r = 0; r < n_rows; ++r) idx[r] = r;
    ggml_backend_tensor_set(t_src, data.data(), 0, data.size() * sizeof(float));
    ggml_backend_tensor_set(t_idx, idx.data(),  0, idx.size() * sizeof(int64_t));

    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, op);
    const int n_warm = 20, n_iter = 200;
    bool ok = true;
    for (int i = 0; i < n_warm && ok; ++i) ok = (ggml_backend_graph_compute(backend, gf) == GGML_STATUS_SUCCESS);
    ggml_backend_synchronize(backend);
    const auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < n_iter && ok; ++i) ok = (ggml_backend_graph_compute(backend, gf) == GGML_STATUS_SUCCESS);
    ggml_backend_synchronize(backend);
    const auto t1 = std::chrono::steady_clock::now();
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    CHECK(ok, "bench_set_rows compute failed for %s", ggml_type_name(pt));
    const double us = std::chrono::duration<double, std::micro>(t1 - t0).count() / (double) n_iter;
    std::printf("BENCH set_rows %-9s (D=%lld, rows=%lld): %7.2f us/iter\n",
                ggml_type_name(pt), (long long) n_dim, (long long) n_rows, us);
    return true;
}

int main(int argc, char ** argv) {
    bool run_bench = true;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--no-bench") == 0) {
            run_bench = false;
        } else {
            std::fprintf(stderr, "Usage: %s [--no-bench]\n", argv[0]);
            return 2;
        }
    }
    ggml_backend_t backend = ggml_backend_cuda_init(0);
    if (!backend) {
        std::fprintf(stderr, "FATAL: ggml_backend_cuda_init(0) failed\n");
        return 2;
    }
    ggml_backend_dev_t dev = ggml_backend_get_device(backend);

    test_supports_op_guards(dev);

    std::mt19937 rng(12345);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    const int64_t n_dim = 256, n_rows = 64;
    std::vector<float> data(n_dim * n_rows);
    for (auto & x : data) x = nd(rng);
    std::fill(data.begin(), data.begin() + 256, 0.0f);
    std::fill(data.begin() + 256, data.begin() + 384, 1.5f);
    std::fill(data.begin() + 384, data.begin() + 512, -1.5f);
    for (int c = 0; c < 8; ++c) data[512 + c] = 0.5f;
    for (int c = 0; c < 8; ++c) data[520 + c] = (c == 0) ? -0.5f : 0.5f;

    for (ggml_type pt : { GGML_TYPE_PHASE_Q3, GGML_TYPE_PHASE_Q2, GGML_TYPE_PHASE_E8 }) {
        test_cpy_set_get_rows(backend, pt, data, n_dim, n_rows);
    }

    const std::pair<ggml_type, ggml_type> fa_pairs[] = {
        { GGML_TYPE_PHASE_Q3, GGML_TYPE_PHASE_Q3 },
        { GGML_TYPE_PHASE_Q2, GGML_TYPE_PHASE_Q2 },
        { GGML_TYPE_PHASE_E8, GGML_TYPE_PHASE_E8 },
        { GGML_TYPE_PHASE_Q2, GGML_TYPE_PHASE_E8 },
        { GGML_TYPE_PHASE_Q3, GGML_TYPE_PHASE_Q2 },
        { GGML_TYPE_PHASE_Q3, GGML_TYPE_PHASE_E8 },
    };
    for (auto [tk, tv] : fa_pairs) {
        test_flash_attn(backend, tk, tv, 256, 1,  false, false, rng); // fattn-vec ncols=1
        test_flash_attn(backend, tk, tv, 256, 2,  false, false, rng); // fattn-vec ncols=2
        test_flash_attn(backend, tk, tv, 256, 16, true,  false, rng); // MMA_F16 causal mask
    }
    // Tail -INFINITY mask on fattn-vec + D=64/128 head dims + non-contiguous K/V (to_fp16_nc_cuda).
    test_flash_attn(backend, GGML_TYPE_PHASE_Q3, GGML_TYPE_PHASE_Q3, 256, 1,  true,  false, rng);
    test_flash_attn(backend, GGML_TYPE_PHASE_Q3, GGML_TYPE_PHASE_Q3, 64,  1,  false, false, rng);
    test_flash_attn(backend, GGML_TYPE_PHASE_Q3, GGML_TYPE_PHASE_Q3, 128, 1,  false, false, rng);
    test_flash_attn(backend, GGML_TYPE_PHASE_Q2, GGML_TYPE_PHASE_E8, 128, 1,  false, false, rng);
    test_flash_attn(backend, GGML_TYPE_PHASE_Q3, GGML_TYPE_PHASE_Q3, 256, 16, true,  true,  rng);
    test_flash_attn(backend, GGML_TYPE_PHASE_Q2, GGML_TYPE_PHASE_E8, 256, 16, true,  true,  rng);

    // Sparse QSA decode path (kv_rows != nullptr, -1 padding masked to -INFINITY).
    test_flash_attn_rows(backend, GGML_TYPE_PHASE_Q3, GGML_TYPE_PHASE_Q3, rng);
    test_flash_attn_rows(backend, GGML_TYPE_PHASE_Q2, GGML_TYPE_PHASE_E8, rng);

    for (ggml_type tk : { GGML_TYPE_Q4_0, GGML_TYPE_Q8_0, GGML_TYPE_PHASE_Q3, GGML_TYPE_PHASE_Q2, GGML_TYPE_PHASE_E8 }) {
        test_lightning_indexer(backend, tk, 4,  1,  rng); // vec kernel
        test_lightning_indexer(backend, tk, 4,  16, rng); // tile kernel
        test_lightning_indexer(backend, tk, 16, 4,  rng); // mma kernel
    }

    if (g_failures == 0 && run_bench) {
        const std::pair<ggml_type, ggml_type> bench_pairs[] = {
            { GGML_TYPE_Q8_0,     GGML_TYPE_Q8_0 },
            { GGML_TYPE_PHASE_Q3, GGML_TYPE_PHASE_Q3 },
            { GGML_TYPE_PHASE_Q2, GGML_TYPE_PHASE_Q2 },
            { GGML_TYPE_PHASE_Q2, GGML_TYPE_PHASE_E8 },
            { GGML_TYPE_PHASE_E8, GGML_TYPE_PHASE_E8 },
        };
        for (auto [tk, tv] : bench_pairs) {
            bench_flash_attn_decode(backend, tk, tv, rng);
        }
        for (auto [tk, tv] : bench_pairs) {
            bench_flash_attn_rows(backend, tk, tv, rng);
        }
        for (ggml_type pt : { GGML_TYPE_Q8_0, GGML_TYPE_PHASE_Q3, GGML_TYPE_PHASE_Q2, GGML_TYPE_PHASE_E8 }) {
            bench_set_rows(backend, pt, rng);
        }
    }

    ggml_backend_free(backend);
    if (g_failures > 0) {
        std::fprintf(stderr, "FAILED: %d check(s) failed\n", g_failures);
        return 1;
    }
    std::printf("ALL PHASEATTN CUDA PARITY CHECKS PASSED\n");
    return 0;
}
