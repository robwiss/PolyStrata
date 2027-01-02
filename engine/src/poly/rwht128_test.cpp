// src/poly/rwht128_test.cpp - CPU unit tests for Famelos-Hive RWHT128 (cpu_famelos_rwht128).
//
// Verifies the symmetric involutory 128-wide Rademacher Walsh-Hadamard transform
// Q = D @ H_128 @ D / sqrt(128) (godspede/inkling-llama-hive, Apache-2.0):
//   (a) involution Q(Q(x)) ~= x (max |err| < 1e-5)
//   (b) energy conservation ||Q(x)||_2 ~= ||x||_2 and orthogonality <Q(x), Q(y)> ~= <x, y>
//   (c) multi-block (n = 128, 256, 1152, 2048, 2304, 3072) exactness against naive O(128^2) matrix product.
#include "cpu_experts.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

namespace {

constexpr uint64_t kSignLo = 0xD53A14921020E1CDULL;
constexpr uint64_t kSignHi = 0x9327923F37B82F9BULL;

int g_checks = 0;

void check(bool ok, const char* what, double val = 0.0) {
    ++g_checks;
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s (val=%.9g)\n", what, val);
        std::exit(1);
    }
}

double sign_of(int i) {
    const uint64_t w = (i < 64) ? kSignLo : kSignHi;
    return ((w >> (i & 63)) & 1ULL) ? -1.0 : 1.0;
}

int popcount7(int v) {
    int c = 0;
    while (v) {
        c += v & 1;
        v >>= 1;
    }
    return c;
}

using Mat128 = std::array<std::array<double, 128>, 128>;

Mat128 build_reference_q() {
    Mat128 q{};
    const double inv_sqrt128 = 1.0 / std::sqrt(128.0);
    for (int r = 0; r < 128; ++r) {
        const double sr = sign_of(r);
        for (int c = 0; c < 128; ++c) {
            const double h = (popcount7(r & c) & 1) ? -1.0 : 1.0;
            q[(size_t) r][(size_t) c] = sr * h * sign_of(c) * inv_sqrt128;
        }
    }
    return q;
}

void naive_rwht128(const Mat128& q, const std::vector<float>& in, std::vector<double>& out, int n) {
    out.resize(in.size());
    for (size_t i = 0; i < in.size(); ++i) out[i] = (double) in[i];
    for (int base = 0; base + 128 <= n; base += 128) {
        for (int r = 0; r < 128; ++r) {
            double acc = 0.0;
            for (int c = 0; c < 128; ++c) acc += q[(size_t) r][(size_t) c] * (double) in[(size_t) (base + c)];
            out[(size_t) (base + r)] = acc;
        }
    }
}

double l2_norm(const std::vector<float>& v) {
    double s = 0.0;
    for (float x : v) s += (double) x * (double) x;
    return std::sqrt(s);
}

double dot_product(const std::vector<float>& a, const std::vector<float>& b) {
    double s = 0.0;
    for (size_t i = 0; i < a.size(); ++i) s += (double) a[i] * (double) b[i];
    return s;
}

void test_reference_matrix_properties(const Mat128& q) {
    double max_sym_err = 0.0;
    double max_inv_err = 0.0;
    for (int r = 0; r < 128; ++r) {
        for (int c = 0; c < 128; ++c) {
            max_sym_err = std::max(max_sym_err, std::fabs(q[(size_t) r][(size_t) c] - q[(size_t) c][(size_t) r]));
            double acc = 0.0;
            for (int k = 0; k < 128; ++k) acc += q[(size_t) r][(size_t) k] * q[(size_t) k][(size_t) c];
            const double want = (r == c) ? 1.0 : 0.0;
            max_inv_err = std::max(max_inv_err, std::fabs(acc - want));
        }
    }
    check(max_sym_err < 1e-15, "reference Q is symmetric (Q == Q^T)", max_sym_err);
    check(max_inv_err < 1e-13, "reference Q is involutory (Q @ Q == I)", max_inv_err);
}

void test_edge_vectors(const Mat128& q) {
    using strata::poly::cpu_famelos_rwht128;

    // All-zero block stays exact zero.
    {
        std::vector<float> z(128, 0.0f);
        cpu_famelos_rwht128(z.data(), 128);
        double max_abs = 0.0;
        for (float v : z) max_abs = std::max(max_abs, std::fabs((double) v));
        check(max_abs == 0.0, "zero vector maps to exact zero", max_abs);
    }

    // Standard basis vectors across low/high sign words (indices 0, 63, 64, 127).
    for (int idx : {0, 1, 63, 64, 127}) {
        std::vector<float> e(128, 0.0f);
        e[(size_t) idx] = 1.0f;
        std::vector<double> ref;
        naive_rwht128(q, e, ref, 128);

        std::vector<float> y = e;
        cpu_famelos_rwht128(y.data(), 128);

        double max_ref_err = 0.0;
        for (int i = 0; i < 128; ++i)
            max_ref_err = std::max(max_ref_err, std::fabs((double) y[(size_t) i] - ref[(size_t) i]));
        check(max_ref_err < 1e-6, "basis vector matches naive Q * e_i", max_ref_err);

        // Outlier spreading: every coordinate has magnitude 1 / sqrt(128).
        double max_entry = 0.0;
        for (float v : y) max_entry = std::max(max_entry, std::fabs((double) v));
        check(std::fabs(max_entry - 1.0 / std::sqrt(128.0)) < 1e-6, "basis impulse spreads to 1/sqrt(128)", max_entry);

        cpu_famelos_rwht128(y.data(), 128);
        double max_inv_err = 0.0;
        for (int i = 0; i < 128; ++i)
            max_inv_err = std::max(max_inv_err, std::fabs((double) y[(size_t) i] - (double) e[(size_t) i]));
        check(max_inv_err < 1e-6, "basis vector involution Q(Q(e_i)) == e_i", max_inv_err);
    }

    // Outlier-spike vector (activation incoherence test case).
    {
        std::mt19937 rng(20261208);
        std::normal_distribution<float> dist(0.0f, 0.25f);
        std::vector<float> x(128);
        for (float& v : x) v = dist(rng);
        x[17] = 25.0f;
        x[91] = -18.5f;

        std::vector<float> y = x;
        cpu_famelos_rwht128(y.data(), 128);
        const double nx = l2_norm(x);
        const double ny = l2_norm(y);
        check(std::fabs(ny - nx) / nx < 1e-6, "outlier vector preserves L2 norm", std::fabs(ny - nx) / nx);

        cpu_famelos_rwht128(y.data(), 128);
        double max_inv_err = 0.0;
        for (int i = 0; i < 128; ++i)
            max_inv_err = std::max(max_inv_err, std::fabs((double) y[(size_t) i] - (double) x[(size_t) i]));
        check(max_inv_err < 1e-5, "outlier vector involution max |err| < 1e-5", max_inv_err);
    }
}

void test_multiblock_exactness_and_orthogonality(const Mat128& q) {
    using strata::poly::cpu_famelos_rwht128;
    std::mt19937 rng(128128);
    std::normal_distribution<float> dist(0.0f, 1.5f);

    for (int n : {128, 256, 1152, 2048, 2304, 3072}) {
        std::vector<float> x((size_t) n), y((size_t) n);
        for (int i = 0; i < n; ++i) {
            x[(size_t) i] = dist(rng);
            y[(size_t) i] = dist(rng);
        }

        std::vector<double> ref_x;
        naive_rwht128(q, x, ref_x, n);

        std::vector<float> qx = x;
        std::vector<float> qy = y;
        cpu_famelos_rwht128(qx.data(), n);
        cpu_famelos_rwht128(qy.data(), n);

        // (c) Exactness against naive O(128^2) D * H_128 * D / sqrt(128) matrix product.
        double max_ref_err = 0.0;
        for (int i = 0; i < n; ++i)
            max_ref_err = std::max(max_ref_err, std::fabs((double) qx[(size_t) i] - ref_x[(size_t) i]));
        check(max_ref_err < 1e-5, "multi-block matches naive O(128^2) oracle", max_ref_err);

        // (b) Energy conservation ||Q(x)||_2 == ||x||_2 and orthogonality <Q(x), Q(y)> == <x, y>.
        const double nx = l2_norm(x);
        const double nqx = l2_norm(qx);
        const double ny = l2_norm(y);
        const double nqy = l2_norm(qy);
        check(std::fabs(nqx - nx) / nx < 1e-5, "energy conservation ||Q(x)||_2 ~= ||x||_2",
              std::fabs(nqx - nx) / nx);
        check(std::fabs(nqy - ny) / ny < 1e-5, "energy conservation ||Q(y)||_2 ~= ||y||_2",
              std::fabs(nqy - ny) / ny);

        const double dot_xy = dot_product(x, y);
        const double dot_qxy = dot_product(qx, qy);
        const double rel_dot_err = std::fabs(dot_qxy - dot_xy) / (nx * ny);
        check(rel_dot_err < 1e-5, "orthogonality <Q(x), Q(y)> ~= <x, y>", rel_dot_err);

        // (a) Involution Q(Q(x)) == x.
        std::vector<float> qqx = qx;
        cpu_famelos_rwht128(qqx.data(), n);
        double max_inv_err = 0.0;
        for (int i = 0; i < n; ++i)
            max_inv_err = std::max(max_inv_err, std::fabs((double) qqx[(size_t) i] - (double) x[(size_t) i]));
        check(max_inv_err < 1e-5, "multi-block involution Q(Q(x)) ~= x (max |err| < 1e-5)", max_inv_err);
    }
}

void test_partial_tail_untouched(const Mat128& q) {
    using strata::poly::cpu_famelos_rwht128;

    // Non-multiple length: full 128-element prefix transforms, trailing 7 elements stay untouched.
    std::vector<float> buf(135);
    for (int i = 0; i < 135; ++i) buf[(size_t) i] = (float) (i - 67) * 0.125f;
    std::vector<double> ref;
    naive_rwht128(q, buf, ref, 135);

    std::vector<float> out = buf;
    cpu_famelos_rwht128(out.data(), 135);
    double max_err = 0.0;
    for (int i = 0; i < 128; ++i)
        max_err = std::max(max_err, std::fabs((double) out[(size_t) i] - ref[(size_t) i]));
    check(max_err < 1e-5, "prefix 128-block transforms when trailing elements exist", max_err);
    for (int i = 128; i < 135; ++i)
        check(out[(size_t) i] == buf[(size_t) i], "trailing partial elements (<128) remain untouched",
              (double) (out[(size_t) i] - buf[(size_t) i]));

    // Zero / sub-block lengths are no-ops.
    std::vector<float> small(64, 3.25f);
    cpu_famelos_rwht128(small.data(), 0);
    cpu_famelos_rwht128(small.data(), 64);
    for (float v : small) check(v == 3.25f, "n < 128 leaves buffer untouched", (double) v);
}

}  // namespace

int main() {
    const Mat128 q = build_reference_q();
    test_reference_matrix_properties(q);
    test_edge_vectors(q);
    test_multiblock_exactness_and_orthogonality(q);
    test_partial_tail_untouched(q);
    std::printf("poly_rwht128_test: %d checks passed\n", g_checks);
    return 0;
}
