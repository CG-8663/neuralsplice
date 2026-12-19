// Keep the 16 values per lane and 32-lane reduction of MLX affine qmv_fast.
// A lane fetches each pair of packed words once for all R input rows.
const uint lane = thread_index_in_simdgroup;
const uint base = thread_position_in_grid.y * O;
float sums[R][O] = {};
for (uint col = lane * 16; col < K; col += 512) {
    float values[R][16], total[R] = {};
    for (int r = 0; r < R; ++r) {
        for (int i = 0; i < 16; i += 4) {
            auto a = x + r * K + col + i;
            total[r] += float(a[0]) + float(a[1]) + float(a[2]) + float(a[3]);
            values[r][i] = a[0];
            values[r][i + 1] = a[1] / 16.f;
            values[r][i + 2] = a[2] / 256.f;
            values[r][i + 3] = a[3] / 4096.f;
        }
    }
    for (int j = 0; j < O; ++j) {
        const uint index = (base + j) * K + col;
        const ushort4 weights = ((const device ushort4*)w)[index / 16];
        const float scale = s[index / 64], bias = b[index / 64];
        for (int r = 0; r < R; ++r) {
            float dot = 0;
            for (int i = 0; i < 4; ++i) {
                const ushort bits = weights[i];
                dot += values[r][4*i] * (bits & 15) + values[r][4*i+1] * (bits & 240)
                     + values[r][4*i+2] * (bits & 3840) + values[r][4*i+3] * (bits & 61440);
            }
            sums[r][j] += scale * dot + total[r] * bias;
        }
    }
}
for (int r = 0; r < R; ++r) {
    for (int j = 0; j < O; ++j) {
        float value = simd_sum(sums[r][j]);
        if (!lane) out[r*N + base + j] = T(value);
    }
}
