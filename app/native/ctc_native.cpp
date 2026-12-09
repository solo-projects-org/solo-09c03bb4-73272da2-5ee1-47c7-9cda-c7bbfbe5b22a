// 分块 CTC 后验聚合热路径（C++17，纯 ctypes 调用，不依赖 Python 头）。
//
// 背景
// ----
// 旧实现 posterior_coefficients 为整张词表分配 g[T,V] 并按类循环 V 次
// （每次对 A+D 做 logsumexp）。当转录只涉及少数标签、词表 V 很大时：
//   1. 聚合临时缓冲与传给反传的后验系数均按 T*V 增长；
//   2. O(T*V*U) 的按类 Python/torch 循环成为热路径。
//
// 本实现只遍历展开状态序列 z（长度 U=2L+1，与 V 无关）：
//   gamma[t,u] = exp(A[t,u] + D[t,u] - logZ)          // 状态后验
// 按状态的标签 z[u] 聚合（同一标签在 z 中至多出现 L+1 次），输出
//   coef[t,j] = 后验（非负），labels[j] = 对应标签 id
// 其中 j 枚举 z 中的“去重标签”，数量 <= L+1，与 V 无关。
// 代理标量改为 (coef * logp[:, labels]).sum()，数学上与旧的稠密
// (g * logp).sum()（g=-coef）完全一致：未出现的标签后验为 0。
//
// 数值：log 空间 LSE 聚合后再一次 exp，float64 下与 torch 参考误差 ~1e-16。
//
// 内存：仅分配 T*U（A/D 输入）、T*M（coef 输出）、U（labels）量级，
// 函数内不存在任何按词表 V 定长的缓冲。

#include <cmath>
#include <cstdint>
#include <cstddef>
#include <limits>
#include <vector>

namespace {

// 数值稳定的 log-add-exp
inline double log_add_exp(double a, double b) {
    if (std::isinf(a) && a < 0.0) return b;
    if (std::isinf(b) && b < 0.0) return a;
    if (a > b) {
        return a + std::log1p(std::exp(b - a));
    }
    return b + std::log1p(std::exp(a - b));
}

}  // namespace

// 参数
//   T            块内有效帧数
//   U            展开目标长度（2L+1）
//   A            [T*U] 前向 log-alpha 表（行主序，t 行 u 列）
//   D            [T*U] 后向 log-beta/D 表（行主序）
//   z            [U]   展开状态对应的标签 id（空白=0）
//   log_z        整段归一化常数 logZ
//   coef_out     [T*M] 输出：去重标签上的后验系数（非负），M=*M_out
//   labels_out   [M]   输出：coef 每一列对应的标签 id（调用方按 U 分配）
//   M_out        输出：去重标签数
//
// 返回 0 成功；非 0 为参数错误。
#if defined(_WIN32)
#define CTC_EXPORT __declspec(dllexport)
#else
#define CTC_EXPORT __attribute__((visibility("default")))
#endif
extern "C" CTC_EXPORT int ctc_aggregate_posteriors(
        int64_t T, int64_t U,
        const double* A, const double* D, const int64_t* z,
        double log_z,
        double* coef_out, int64_t* labels_out, int64_t* M_out) {
    if (T <= 0 || U <= 0 || A == nullptr || D == nullptr ||
            z == nullptr || coef_out == nullptr || labels_out == nullptr ||
            M_out == nullptr) {
        return 1;
    }

    // 1) 标签去重，保持首次出现顺序（确定性输出，便于对账）。
    //    z 中同一标签会在多个状态出现（每个目标标签 1 次 + 空白 L+1 次），
    //    col_of_u[u] 记录状态 u 归属的去重列号。
    std::vector<int64_t> uniq;
    uniq.reserve(static_cast<size_t>(U));
    std::vector<int64_t> col_of_u(static_cast<size_t>(U), -1);
    for (int64_t u = 0; u < U; ++u) {
        int64_t lab = z[u];
        if (lab < 0) return 2;
        int64_t col = -1;
        for (int64_t j = 0; j < static_cast<int64_t>(uniq.size()); ++j) {
            if (uniq[static_cast<size_t>(j)] == lab) { col = j; break; }
        }
        if (col < 0) {
            col = static_cast<int64_t>(uniq.size());
            uniq.push_back(lab);
            labels_out[col] = lab;
        }
        col_of_u[static_cast<size_t>(u)] = col;
    }
    const int64_t M = static_cast<int64_t>(uniq.size());
    *M_out = M;

    // 2) 逐帧：先在 log 空间按去重标签 LSE 聚合 log P(state|x)，再统一 exp。
    //    log_gamma[t,u] = A[t,u] + D[t,u] - logZ
    std::vector<double> neg_inf_row(static_cast<size_t>(M),
                                    -std::numeric_limits<double>::infinity());
    for (int64_t t = 0; t < T; ++t) {
        const double* a_row = A + t * U;
        const double* d_row = D + t * U;
        double* out_row = coef_out + t * M;
        for (int64_t j = 0; j < M; ++j) {
            out_row[j] = neg_inf_row[static_cast<size_t>(j)];
        }
        for (int64_t u = 0; u < U; ++u) {
            double lg = a_row[u] + d_row[u] - log_z;
            int64_t col = col_of_u[static_cast<size_t>(u)];
            double& slot = out_row[col];
            slot = log_add_exp(slot, lg);
        }
        for (int64_t j = 0; j < M; ++j) {
            double v = out_row[j];
            // 不可达标签：后验严格为 0（避免 exp(-inf) 实现差异）
            out_row[j] = std::isinf(v) ? 0.0 : std::exp(v);
        }
    }
    return 0;
}
