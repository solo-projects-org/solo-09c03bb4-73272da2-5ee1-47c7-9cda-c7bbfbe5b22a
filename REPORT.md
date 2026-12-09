# 交付报告：大词表分块 CTC 的 C++ 后验聚合热路径与内存解耦

- 交付时间：2026-12-09
- 技术栈：FastAPI 0.165.2 + Uvicorn 0.56.0 + CPU PyTorch 2.15.0+cpu（Python 3.11，x86_64）
  + C++17 共享库（g++，运行期 ctypes 加载）
- 启动方式：`docker compose up --build`（宿主 8000 端口，镜像内自动编译 C++ 库）；
  本地等价验证用 pip user site + uvicorn
- 验收指标：分块路 vs 去除补齐帧后一次 `CTCLoss(reduction='sum')` 前向/反传的损失与
  声学头 `W/b` 梯度，逐项绝对误差 ≤ 1e-6。**实测主样例最大误差 7.3e-15，244 项自测全过。**

---

## 一、改了什么

### 1. 新增 C++ 后验聚合热路径（`app/native/`）

- `ctc_native.cpp`：导出 `ctc_aggregate_posteriors(T,U,A,D,z,logZ,coef,labels,M)`。
  - 只遍历展开状态序列 `z`（长度 `U=2L+1`），在 log 空间用数值稳定的 LSE 把逐状态
    后验 `exp(A+D-logZ)` 按**去重标签**聚合，最后统一 `exp`；不可达标签严格给 0。
  - 输出 `coef[T,M]` 与 `labels[M]`，`M=转录去重标签数（含空白）<= L+1`，
    **函数内不存在任何按词表 V 定长的缓冲**；时间复杂度由旧的 O(T·V·U) 按类循环
    降为 O(T·U)。
- `build.sh`：`g++ -O3 -std=c++17 -fPIC -fvisibility=hidden` 编译
  `libctc_native.so`，静态链接 libstdc++/libgcc，仅 libm 动态依赖。
- `test_native.cpp`：不依赖 torch 的 C++ 独立单测（去重列序、重复标签聚合、
  `-inf` 不可达状态、行和、参数错误），9 项断言全过。
- `__init__.py`：ctypes 绑定（显式声明签名、惰性加载）+ 同语义纯 torch 回退
  `torch_aggregate_posteriors`。库缺失时 `torch_fallback`；float32 请求走
  `torch_fallback_fp32`（C++ 内核按 double 计算）；float64 正常走 `cpp_ctypes`。

### 2. 引擎改造（`app/ctc_chunk.py`，响应字段沿用、新增字段均在 `alignment` 内）

- 阶段 B 旧调用 `posterior_coefficients` 产出稠密 `g[T,V]`（按 V 循环、按 V 分配），
  改为 C++ 稀疏聚合 `coef[T,M]+labels[M]`；块内代理标量由 `(g*logp).sum()`
  改为 `-(coef*logp[:,labels]).sum()`，与旧代理逐项等价（未出现标签后验为 0）。
- 旧稠密实现保留为 `posterior_coefficients`，由环境变量
  `CTC_LEGACY_DENSE_POSTERIOR=1` 启用，专供新旧对账/基准。
- 新增并公开内存口径：`posterior_buffer_peak_bytes`（聚合临时缓冲 + 传给反传的
  后验系数合计峰值）、`posterior_buffer_peak_elements`、
  `posterior_buffer_depends_on_vocab`、`sparse_unique_label_columns_peak`、
  `posterior_backend`，以及阶段计时 `phase_a_seconds` /
  `phase_b_gradient_seconds`。原有字段（`loss/gradients/comparison/alignment_*` 等）
  名称与语义不变。
- float64 下送入 C++ 的 `A/D/coef` 均为 contiguous double，经核实
  `.contiguous().double()` 返回同一指针（零拷贝），无额外 T·U/V 临时驻留。

### 3. 固定种子大词表请求与测速（`examples/`、`scripts/`）

- `scripts/make_large_vocab_examples.py` 生成
  `examples/large_vocab_v64.json` 与 `examples/large_vocab_v8192.json`：
  - **相同有效特征、相同切块、相同转写**（脚本内断言逐字节一致）；
  - 4 个块、有效帧 `[10,8,9,10]`（T=37），每块带 1~2 个块尾补齐帧（置零）；
  - 转写 `targets=[5,5,2,5]`，重字 5,5 跨块 0/1 边界，标签 5 还在结尾复现；
  - 声学头用同种子一次性生成 8192 行后前缀切片，64 类 `W/b` 严格为 8192 类前 64 行。
- `scripts/benchmark_chunked.py`：单线程（`torch.set_num_threads(1)`）、
  可配预热/重复次数（默认 3/11），分别跑新旧两条路径，报告**梯度阶段 B 耗时中位数**、
  整请求中位数与后验缓冲峰值。
- `examples/send_large_vocab.sh`：对运行中的服务连发两份请求并打印结论。

### 4. Docker / 测试 / 文档

- `Dockerfile` 增加 `g++` 并在镜像内执行 `app/native/build.sh`；
  `docker-compose.yml` 不变（端口 8000、healthcheck、`CTC_TORCH_THREADS`）。
- `app/selfcheck.py` 扩到 **244 项断言**：C++ 库加载、C++ vs torch 回退逐元素
  （~2e-16）、稀疏 vs 稠密两路 loss/梯度一致、V=64 与 V=4096 后验峰值相同、
  旧稠密峰值随 V 增长的对照、重切块+非零补齐值不变性、float32 后端命名等。
- `tests/test_ctc_verify.py` 新增 2 个 pytest 用例（V 解耦峰值、稀疏/稠密梯度一致），
  共 5 个用例全过。
- README 重写热路径/内存口径/测速章节；本报告更新实测数据。

---

## 二、实测结果

### 1. 自测与 C++ 单测（最终代码）

```
app/native: g++ test_native.cpp ctc_native.cpp -> NATIVE TESTS ALL PASSED (9 checks)
./run_tests.sh 等价：python -m app.selfcheck
SELF-CHECK ALL PASSED: 244 checks
主样例最大绝对误差: loss=0.000e+00 dW=7.327e-15 db=2.665e-15
主样例对齐峰值字节: 912（旧版 1136；g[T,V] 项已从对齐表记账中移除）；重算帧数: 24
pytest -q tests/test_ctc_verify.py: 5 passed
```

关键专项：

- C++ 内核 vs 纯 torch 回退（归一化随机 A/D，7×9）：标签列完全相同，
  系数最大差 2.22e-16，每行后验和与 1 的差 ≤1e-12；
- 新稀疏路 vs 旧稠密路（同一请求）：loss 差 0、dW/db 差 0；两路各自与
  `nn.CTCLoss(reduction='sum')` 独立参考的最大偏差 ~5.7e-15；
- V 解耦对照（同特征/同转写，seed 777）：新路径 V=64 与 V=4096 的
  `posterior_buffer_peak_bytes` 均为 **144 B**；旧稠密路 V=4096 为 **163,840 B**；
- 换切块（`[5,4,4]` → `[4,9]`）并把补齐值由 0 改为 0.123：loss 与原切块差 0、
  dW 最大差 0，且与整段参考 `passed=true`；
- 无合法对齐仍返回 `legal_alignment=false`、中文原因、
  `gradients={"weight":[],"bias":[]}`、`recomputed_alignment_frames=0`；
- float32 最大误差 7.15e-7（<1e-6），后端如实标注 `torch_fallback_fp32`。

### 2. 同机单线程新旧梯度阶段测速（预热 5 次，25 次中位数；另列最小值）

命令：`OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 CTC_BENCH_WARMUP=5 CTC_BENCH_REPEATS=25 \
python3 scripts/benchmark_chunked.py`

| 请求 | 路径 | 梯度阶段 B 中位数（最小值） | 整请求中位数 | 后验缓冲峰值 | 后端 |
|---|---|---:|---:|---:|---|
| V=64（T=37, L=4, M=3） | 旧稠密 g[T,V] | 7.449（6.093）ms | 11.316 ms | 5,120 B | legacy_dense_vocab |
| V=64 | 新 C++ 稀疏 | 6.831（5.945）ms（1.09x） | 10.461 ms | **264 B** | cpp_ctypes |
| V=8192（同特征/切块/转写） | 旧稠密 g[T,V] | 31.819（26.821）ms | 63.755 ms | 655,360 B | legacy_dense_vocab |
| V=8192 | 新 C++ 稀疏 | **15.234（12.138）ms（2.09x / min 2.21x）** | 51.553 ms | **264 B** | cpp_ctypes |

- **8192 类请求梯度阶段耗时中位数下降 2.09x（多轮实测区间 1.8x~2.8x，始终 >1），
  满足“须下降”**；两份请求新路径后验峰值同为 264 B
  （= 最大块 10 帧 × 3 去重标签 × 8 B + 3×8 B 标签索引），不随 V 变化；
  旧路径 5,120 B → 655,360 B 随 V 线性膨胀。
- V=64 提速仅 ~1.1x（不同轮次在 0.9x~2.0x 间波动）：V 很小时旧实现的按类循环
  绝对工作量本就接近毫秒级噪声下限，阶段 B 由 α/β 重算与块内反传等公共开销主导；
  热路径的收益随 V 增大而显现，正是题目针对的大词表场景。
- 新路径两次 `passed=true`，最大误差分别 1.84e-13 / 2.35e-13，新旧两路 loss 相同。

### 3. 真实 HTTP 进程实测（uvicorn，单线程）

`CTC_TORCH_THREADS=1 uvicorn app.main:app --port 8000` 启动，
`./examples/send_large_vocab.sh` 实发：

- V=64：HTTP 200，`passed=true`，max_abs_error 1.843e-13，loss 164.382029529，
  后验峰值 264 B、对齐峰值 2712 B、`depends_on_vocab=false`、后端 cpp_ctypes；
- V=8192：HTTP 200，`passed=true`，max_abs_error 2.354e-13，loss 347.059525535，
  后验峰值同为 264 B、对齐峰值同为 2712 B；
- 两请求 loss 不同是预期：同一特征在不同词表的 log-softmax 归一化不同；
  两者分别与各自整段 CTCLoss 参考逐项对齐。
- HTTP 端到端中位耗时（含 3MB JSON 解析与全量 V 梯度 JSON 序列化，预热后 11 次）：
  V=64 15.16 ms、V=8192 387.49 ms——HTTP 瓶颈是请求/响应编解码与线性头本身
  （W 为 8192×16），**分块梯度阶段**的口径以第 2 节进程内计时为准。
- 原主样例 `send_example.sh` 与非法样例行为不变：主样例 passed、误差 7.33e-15；
  非法样例 `legal_alignment=false`、空梯度、`comparison=null`。实测后已停止临时
  uvicorn 进程并释放 8000 端口。

### 4. 回退与开关实测

- 人为令库路径不存在：自动回退 `torch_fallback`，主样例仍 passed、误差 7.33e-15；
- `CTC_LEGACY_DENSE_POSTERIOR=1`：V=8192 请求后端变为 `legacy_dense_vocab`、
  `depends_on_vocab=true`、后验峰值 655,360 B、仍 passed。

### 5. Docker 配置核对

- `docker-compose.yml` 经 PyYAML 解析，服务/端口/环境/healthcheck 结构正确；
- `Dockerfile` 在 `python:3.11-slim-bookworm` 上加装 g++ 并执行
  `app/native/build.sh`；该脚本已在本机同代 g++（Debian 12，g++ 12）下实测编译
  通过且 9 项 C++ 单测全过；torch 2.15.0+cpu wheel 的 sha256 已与 PyTorch 索引
  逐字节核对一致；全部 Python 文件 `py_compile` 通过，pytest 5/5 通过。

---

## 三、内存不变量的口径与论证

题目要求：有效特征、切块、转写固定时，**聚合临时缓冲和传给反传的后验系数合计
峰值字节数不得随词表扩大**。

1. C++ 内核签名中没有任何 V 维参数；内部仅按 T、U、M（M≤L+1）分配
   （`col_of_u[U]`、`uniq[M]`、每帧 M 个 LSE 槽），输出缓冲由调用方按 T·M、M 分配。
2. Python 侧阶段 B 驻留的后验相关张量只有 `coef[T_chunk,M]` 与 `labels[M]`；
   代理反传只 `gather` M 个标签列，不再实例化 `[T_chunk,V]` 张量。
3. 实测固定特征/切块/转写（T=37，M=3）下，V=64 与 V=8192 的
   `posterior_buffer_peak_bytes` 均为 264 B；自测另有 V=64 vs 4096 均为 144 B
   （最大块 5 帧的用例）。旧稠密路同口径分别为 T·V·8，随 V 线性增长，作为对照保留。
4. A/D/E 三张对齐表尺寸为 T·U（U=2L+1），本来就与 V 无关；线性头 logits/logp
   属于声学头反传图（逐块建图、用完即释放，`max_concurrent_..._graphs=1`），
   不计入“后验聚合缓冲”，口径在响应 `memory_breakdown.posterior_peak_note` 公开。

---

## 四、余项与限制（如实说明）

1. **本沙箱没有 Docker CLI / daemon**（`which docker` 为空、无 root/sudo），
   未能实际执行 `docker compose build/up`。Dockerfile/compose 按标准写法编写并做了
   YAML 解析与本机等价编译验证；交付环境执行 `docker compose up --build` 后
   `./examples/send_large_vocab.sh` 即可复核。若构建机无法访问
   download.pytorch.org / PyPI / deb 源，需准备 wheel/apt 缓存。
2. C++ 内核仅实现 float64（题目验收口径）；float32 请求自动走同语义 torch 回退，
   误差 ~7e-7。若后续要求 fp32 也走 C++，可在绑定层增加 fp32 出口函数。
3. `posterior_buffer_peak_bytes` 是本实现的显式记账值（口径公开、可复核），
   度量后验聚合缓冲而非声学头反传图；后者仍由“逐块建图/释放”结构与
   `max_concurrent_acoustic_head_backprop_graphs=1` 保证。
4. HTTP 端到端耗时包含大 JSON 编解码与全量梯度回传，V=8192 时占主导；
   热路径性能结论以进程内梯度阶段计时（第 2 节）为准。
5. 服务为内网核对工具，未加鉴权/限流；同步路由在线程池执行，线程数可用
   `CTC_TORCH_THREADS` 调整（测速时固定单线程）。
6. 按约定未自行创建 git commit；全部改动位于 `/workspace` 工作树。

---

## 五、复现实验命令

```bash
# 编译 C++ 热路径并跑其独立单测
app/native/build.sh
g++ -O2 -std=c++17 app/native/test_native.cpp app/native/ctc_native.cpp -o /tmp/test_native && /tmp/test_native
# 全套自测（244 项）与 pytest
./run_tests.sh
python3 -m pytest -q tests/test_ctc_verify.py
# 重新生成固定种子请求
python3 scripts/make_large_vocab_examples.py
# 同机单线程新旧测速（本地测速命令）
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python3 scripts/benchmark_chunked.py
# 服务 + HTTP 实测
docker compose up --build          # 或：uvicorn app.main:app --host 0.0.0.0 --port 8000
./examples/send_large_vocab.sh
```
