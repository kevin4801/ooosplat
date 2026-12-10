// Mac-Splat GPU SIFT matcher kernel. See README.md; benchmark #13 in the mac-splat repo.
//
// For every row of A (query descriptors) find the best and second-best dot product over all rows of B.
// Descriptors are COLMAP uint8 SIFT descriptors divided by 512 and stored as half. k/512 is exact in half, and
// the fp32 accumulation of 128 products of such values is exact, so the dot products equal COLMAP's integer dot
// products divided by 512^2.
//

#include <metal_stdlib>
using namespace metal;

constant constexpr uint DIM = 128;
constant constexpr uint KSTEPS = DIM / 8;      // 16

struct Params {
    uint na;      // valid rows of A
    uint nb;      // valid rows of B
};

struct T2 { float b; float s; int i; };

inline T2 t2_merge(T2 x, T2 y) {
    T2 r;
    if (y.b > x.b || (y.b == x.b && y.i < x.i)) { r.b = y.b; r.i = y.i; r.s = max(x.b, y.s); }
    else { r.b = x.b; r.i = x.i; r.s = max(x.s, y.b); }
    return r;
}

// ---------------------------------------------------------------------------------------------------------------
// v3: A^T fragments live in registers (loaded transposed once); B fragments stream from device memory untransposed.
// acc = B_block (8 B rows x 8 dims) * A^T (8 dims x 8 A rows) -> (B row, A row). Each lane tracks the top-2 for
// the 2 A rows it holds per row block, over B rows that arrive in ascending order; 8 lanes share an A row.
template <uint RB>
[[kernel]] void top2_rows_v3(device const half *A [[buffer(0)]],
                             device const half *B [[buffer(1)]],
                             constant Params &p [[buffer(2)]],
                             device float *out_best [[buffer(3)]],
                             device float *out_second [[buffer(4)]],
                             device int *out_idx [[buffer(5)]],
                             uint tg [[threadgroup_position_in_grid]],
                             ushort sg [[simdgroup_index_in_threadgroup]],
                             ushort lane [[thread_index_in_simdgroup]])
{
    constexpr uint ROWS = RB * 8;
    threadgroup T2 red[4][ROWS][8];
    const uint row0 = (tg * 4 + sg) * ROWS;

    simdgroup_half8x8 at[RB][KSTEPS];
    _Pragma("clang loop unroll(full)") for (uint rb = 0; rb < RB; ++rb)
        _Pragma("clang loop unroll(full)") for (uint k = 0; k < KSTEPS; ++k)
            simdgroup_load(at[rb][k], A + (row0 + rb * 8) * DIM + k * 8, DIM, ulong2(0, 0), true);

    const ushort qid = lane / 4;
    const ushort fm = (qid & 4) + ((lane / 2) % 4);
    const ushort fn = (qid & 2) * 2 + (lane % 2) * 2;

    float best[RB][2], second[RB][2];
    int idx[RB][2];
    _Pragma("clang loop unroll(full)") for (uint rb = 0; rb < RB; ++rb)
        _Pragma("clang loop unroll(full)") for (uint q = 0; q < 2; ++q) { best[rb][q] = -1.0f; second[rb][q] = -1.0f; idx[rb][q] = -1; }

    const uint nblocks = (p.nb + 7) / 8;
    for (uint cb = 0; cb < nblocks; ++cb) {
        simdgroup_float8x8 acc[RB];
        _Pragma("clang loop unroll(full)") for (uint rb = 0; rb < RB; ++rb) acc[rb] = simdgroup_float8x8(0);
        device const half *bsrc = B + cb * 8 * DIM;
        _Pragma("clang loop unroll(full)") for (uint k = 0; k < KSTEPS; ++k) {
            simdgroup_half8x8 b;
            simdgroup_load(b, bsrc + k * 8, DIM);
            _Pragma("clang loop unroll(full)") for (uint rb = 0; rb < RB; ++rb)
                simdgroup_multiply_accumulate(acc[rb], b, at[rb][k], acc[rb]);
        }
        const uint col = cb * 8 + fm;   // B index for this lane's elements
        if (col < p.nb) {
            _Pragma("clang loop unroll(full)") for (uint rb = 0; rb < RB; ++rb) {
                auto e = acc[rb].thread_elements();
                _Pragma("clang loop unroll(full)") for (uint q = 0; q < 2; ++q) {
                    const float v = e[q];
                    if (v > best[rb][q]) { second[rb][q] = best[rb][q]; best[rb][q] = v; idx[rb][q] = int(col); }
                    else if (v > second[rb][q]) { second[rb][q] = v; }
                }
            }
        }
    }
    _Pragma("clang loop unroll(full)") for (uint rb = 0; rb < RB; ++rb)
        _Pragma("clang loop unroll(full)") for (uint q = 0; q < 2; ++q)
            red[sg][rb * 8 + fn + q][fm] = T2{best[rb][q], second[rb][q], idx[rb][q]};
    simdgroup_barrier(mem_flags::mem_threadgroup);
    if (lane < ROWS) {
        T2 r = red[sg][lane][0];
        for (uint s = 1; s < 8; ++s) r = t2_merge(r, red[sg][lane][s]);
        const uint row = row0 + lane;
        if (row < p.na) { out_best[row] = r.b; out_second[row] = r.s; out_idx[row] = r.i; }
    }
}
template [[host_name("top2_rows_v3_rb1")]] [[kernel]] void top2_rows_v3<1>(device const half *, device const half *, constant Params &, device float *, device float *, device int *, uint, ushort, ushort);
template [[host_name("top2_rows_v3_rb2")]] [[kernel]] void top2_rows_v3<2>(device const half *, device const half *, constant Params &, device float *, device float *, device int *, uint, ushort, ushort);
template [[host_name("top2_rows_v3_rb4")]] [[kernel]] void top2_rows_v3<4>(device const half *, device const half *, constant Params &, device float *, device float *, device int *, uint, ushort, ushort);
