// C++ 内核独立单测（不依赖 torch）：与 Python/torch 参考实现交叉验证前的
// 手写数值用例，覆盖去重聚合、重复标签、不可达状态（-inf）与行和归一化。
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <vector>

extern "C" int ctc_aggregate_posteriors(
        int64_t T, int64_t U,
        const double* A, const double* D, const int64_t* z,
        double log_z,
        double* coef_out, int64_t* labels_out, int64_t* M_out);

static int failures = 0;
static void check(bool cond, const char* name) {
    std::printf("[%s] %s\n", cond ? "PASS" : "FAIL", name);
    if (!cond) ++failures;
}

int main() {
    // z = [0, 5, 0, 5, 0]（targets=[5,5]），U=5；去重标签应为 [0,5]，M=2
    {
        const int64_t T = 2, U = 5;
        const int64_t z[5] = {0, 5, 0, 5, 0};
        // 构造 A/D 使每帧 log_gamma = A+D-logZ 为已知值
        // 帧 0：状态 log 后验 [ln .25, ln .5, -inf, -inf, ln .25]
        //   -> 标签 0: LSE(ln.25,-inf,ln.25)=.5；标签 5: LSE(ln.5,-inf)=.5
        // 帧 1：[ln .1, ln .2, ln .3, ln .4, 0.0(=ln1)]
        //   -> 标签 0: LSE(ln.1,ln.3,0)=1.4；标签 5: LSE(ln.2,ln.4)=.6
        double A[10] = {0, 0, 0, 0, 0, 0, 0, 0, 0, 0};
        double D[10];
        const double logZ = 1.0;
        const double lg[10] = {
            std::log(.25), std::log(.5),
            -std::numeric_limits<double>::infinity(),
            -std::numeric_limits<double>::infinity(),
            std::log(.25),
            std::log(.1), std::log(.2), std::log(.3), std::log(.4), std::log(1.0)};
        for (int i = 0; i < 10; ++i) D[i] = lg[i] + logZ;  // A=0 -> A+D-logZ=lg
        double coef[4];
        int64_t labels[5], M = -1;
        int rc = ctc_aggregate_posteriors(T, U, A, D, z, logZ, coef, labels, &M);
        check(rc == 0, "rc==0");
        check(M == 2, "M==2 unique labels {0,5}");
        check(labels[0] == 0 && labels[1] == 5, "label order [blank,5]");
        double e00 = .25 + .25, e01 = .5;
        double e10 = .1 + .3 + 1.0, e11 = .2 + .4;
        auto close = [](double a, double b) { return std::fabs(a - b) < 1e-12; };
        check(close(coef[0], e00), "frame0 blank posterior=.5");
        check(close(coef[1], e01), "frame0 label5 posterior=.5");
        check(close(coef[2], e10), "frame1 blank posterior=1.4");
        check(close(coef[3], e11), "frame1 label5 posterior=.6");
        check(close(coef[0] + coef[1], 1.0) && close(coef[2] + coef[3], 2.0),
              "row sums match hand totals");
    }

    // 参数错误返回非 0
    {
        double dummy[1] = {0};
        int64_t zd[1] = {0}, lab[1], M;
        int rc = ctc_aggregate_posteriors(0, 1, dummy, dummy, zd, 0.0,
                                          dummy, lab, &M);
        check(rc != 0, "T<=0 rejected");
    }

    std::printf(failures ? "\nNATIVE TESTS FAILED: %d\n" : "\nNATIVE TESTS ALL PASSED\n",
                failures);
    return failures ? 1 : 0;
}
