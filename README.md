# qwen-image-acc

Qwen-Image-2.1 文生图在**单张 RTX 4090（24 GB）**上的去噪延迟基线，附冻结的输入、预编码条件、
计时口径与逐图原始记录。目的是让不同方法在同一批 prompt、同一批 embedding、同一个计时定义下可比。

- 主指标：1024×1024、batch size 1 的**单图去噪延迟** `denoise_ms`（`p50` / `p95` / 同卡加速比）。
- 参照集：`data/paid_latency.jsonl` 的 30 条 prompt，seed 42，一次跑完 30 条。
- 分母：官方 Base BF16 40 步，同卡同后端。

## 头部结果（单张 RTX 4090 24 GB，1024²，30 条配对集）

| 配置 | 说明 | P50 秒 | 加速比 | 峰值预留显存 |
|---|---|---:|---:|---:|
| `base` | 官方 Base BF16，40 步 | 20.67 | 1.00× | 14.2 GiB |
| `base-25` | Base 直接减到 25 步 | 12.92 | 1.60× | 14.2 GiB |
| `base-16` | Base 直接减到 16 步 | 8.27 | 2.50× | 14.2 GiB |
| `base-8` | Base 直接减到 8 步 | 4.14 | 4.99× | 14.2 GiB |
| `turbo` | 官方 Turbo，8 步 + 发布 sigma grid | 4.14 | 4.99× | 14.2 GiB |
| `lightning` | LightX2V 4 步 LoRA + 动态 shift | **2.10** | **9.82×** | 14.0 GiB |
| `dbcache` | Base + DBCache（阈值 0.10） | 8.76 | 2.36× | 14.3 GiB |
| `taylorseer` | Base + DBCache + 一阶 TaylorSeer | 8.76 | 2.36× | 14.4 GiB |
| `fp8` | Base DiT TorchAO W8A8 FP8 | 19.82 | 1.04× | 14.8 GiB |
| `int8wo` | Base DiT TorchAO W8A16（3 条） | 22.36 | 0.92× | 13.9 GiB |

三条可直接用的结论：

1. **每步成本恒为 0.517 s**：40/25/16/8 四档实测与步数折算偏差 0.1%，管线已被 DiT 前向打满，
   没有调度/内核开销可挖。纯减步的收益可以按步数比直接折算。
2. **蒸馏模型的加速比等于步数比**：`turbo` 8 步与 `base-8` 纯减步同为 4.14 s；它们在同样步数下
   的优势只能体现在质量上。定性抽检里 4 步 `lightning` 的文字渲染甚至比 40 步 `base` 更干净
   （`base` 把 `I moved` 画成了 `I-moved`），见 `samples/`。
3. **量化不是本管线的有效加速维度**：只减字节的量化在 compute-bound 管线上必然无效——
   `W8A16` 把权重从 13.9 GiB 压到 7.5 GiB，延迟反而慢 8%。只有把计算搬到 INT4 张量核的融合方案
   才可能真正加速（`W4A4`），但缺发布方加载器，未能验证。详见报告第九节。

完整报告：`results/BASELINE_4090_REPORT.md`。图表：`results/latency_4090.png`。

## 你能复现什么，不能复现什么

**结论先说：加速比必须你自己在这张卡上重测一遍 `base`。** 绝对延迟可以和我们对齐，
但不同物理卡的算力/散热/驱动差异会让分母漂移，直接引用我们的 `base` 当分母是错的。

| 目标 | 能否复现 | 条件与说明 |
|---|---|---|
| 同批 prompt 的**绝对延迟** | 能，误差 ~1% | 我们 30 条 `base` 的 min–max 是 20.50–20.81 s。同型号卡、同驱动、空载即可落在这个量级 |
| `lightning` 的 **9.82×** 这类加速比 | 能，但**必须自己重测 base** | 分子分母要同卡同后端同一次开机。用 `tools/compare_runs.py` 配对计算 |
| latent **逐位一致** | 未验证 | BF16 GPU 运算跨 cuBLAS/cuDNN 版本可能有微小差异，我们没做跨机对拍，不要假设 bit-exact |
| 缓存类命中步数与加速比 | 能，需同阈值 | `residual_diff_threshold=0.10`、`max_continuous_cached_steps=3`；命中数会随 prompt 内容小幅变化（实测 23–24/40 步） |
| `fp8` 的 1.04× | 能 | 需要 sm_89 及以上；TorchAO 路径与我们的环境锁定版本一致 |
| `W4A4` 的 1.84× | **不能** | 权重是 nvfp4 网格打包，缺 `wcscales`，需发布方 `quantize.nunchaku_io`。见报告第九节 |
| 文字 / GenEval / Clean-FID 的**具体数值** | 不能 | 我们只跑了 12/6/4 条脚手架验证，没有完整集结果，见下节 |

### 怎么对齐（用配对工具，不要改动口径）

在**同一张卡、同一次开机**上先跑 `base`，再跑你的方法，然后：

```bash
P=.venv/bin/python
$P tools/compare_runs.py --base runs/my/base --cand runs/my/mymethod \
   --ref results/records/base --json runs/my/speed.json
```

输出配对加速比、按 prompt 的 bootstrap 95% 区间，并用 `--ref` 核对你的 `base` 相对我们
发布值漂移多少（超过 5% 会提示"别拿参照的绝对延迟当分母"）。

> 注意：`score_general.py summarize` 只在两份记录的 `physical_gpu`/`host`/`platform` **完全相等**时
> 才给加速比，跨机器会静默返回 `None`。这是防止误用的设计。日常迭代请用上面的 `compare_runs.py`。

## 质量评测：目前只有脚手架验证

`results/quality-scaffold/` 里是评分链路在 **12 条冒烟样本**上的端到端结果（不是质量结论）：

| 指标 | 配置 | 样本量 | 结果 |
|---|---|---:|---|
| 文字 CER ↓ | base / turbo | 12 图、15 片段、148 字 | 0.68% / 1.35% |
| 文字区块完全匹配率 ↑ | base / turbo | 15 | 93.3% / 93.3% |
| 布局关系通过率 ↑ | base / turbo | 7 | 100% / 100% |
| HPSv2.1 ↑ | base | 6 图 | 0.2168 |
| GenEval 正确率 | base | 6 图（6 类各 1） | 2/6 |
| Clean-FID ↓ | base | 4 对 COCO | 288.6 |

这些数只能证明**链路通、量级对**：样本量小到无法区分优劣（两个配置的 `exact_span_rate` 都是
93.3%，各错 1 个），FID 288 完全是噪声。正式质量数字必须用 `paid_latency`(30) /
`paid_geneval72`(72) / `paid_coco128`(128) 重跑，流程见 `results/quality-scaffold/README.md`。

## 仓库结构

```
data/            冻结的 prompt 集（paid_sets.json 记录抽样种子）
  paid_latency.jsonl        30 条配对测速集（本次全部数字都出自这一份）
  paid_text_remaining.jsonl 另外 90 条文字测试
  paid_geneval72.jsonl      GenEval 预算子集 72 条
  paid_coco128.jsonl        Clean-FID 预算子集 128 条
  text_test.jsonl geneval.jsonl coco_fid.jsonl  完整集
embeddings/      30 条配对集的预编码条件（base/ 与 turbo/，文件名是 prompt 的 sha256）
harness/         计时与评分脚本、依赖锁定、权重清单（asset-lock.json）
results/         报告、图表、汇总、逐图原始记录
  records/           每个配置的 samples.jsonl（30 条）与 run.json
  records-quant/     W8A16 的记录
  records-smoke/     冒烟试验（3 条/配置）
  quality-scaffold/  12/6/4 条的评测链路验证（见上节）
samples/         解码样图（5 个配置 × 3 个 prompt）
tools/           报告/图表生成，以及 compare_runs.py 配对比较
```

## 我要测自己的方法，怎么接？

**三个不要动**：`denoise_ms` 的定义、文本编码方式（用 `embeddings/` 里现成的条件）、
prompt 集与 seed。动了任何一条，结果就不能和上表并列。

1. 按 `harness/fetch_assets.py` + `asset-lock.json` 拉权重（含 revision 与 SHA256 校验）。
2. 在 `harness/run_baselines.py` 的 `PRESETS` 里加一条预设，指向你的权重/配置；
   若替换 DiT，仿照 `lightning-v2` 分支用 `QwenImage21Transformer2DModel.from_pretrained`，
   或仿照 `dbcache` 分支在 `enable_cache(...)` 处接你的缓存策略。
3. 先跑 `base` 再跑你的方法（同一张卡、同一次开机）：

```bash
P=.venv/bin/python
$P run_baselines.py generate --preset base \
   --prompts data/paid_latency.jsonl --seeds 42 \
   --warmup 1 --height 1024 --width 1024 --latent-only --output runs/my/base
$P run_baselines.py generate --preset <你的预设> \
   --prompts data/paid_latency.jsonl --seeds 42 \
   --warmup 1 --height 1024 --width 1024 --latent-only --output runs/my/mymethod
$P tools/compare_runs.py --base runs/my/base --cand runs/my/mymethod --ref results/records/base
```

详见 `REPRODUCE.md`：环境锁定、3090/4090 分工、评分流程、以及踩过的六个坑。

## 口径要点

- `denoise_ms`：首次 DiT 前向进入 → 最后一次 scheduler 更新后 `cuda.synchronize`。
  含 prefix KV 首次构建与缓存判定，不含文本编码、VAE 解码、磁盘 IO。
- BF16 DiT + **FP32 VAE 分进程**解码。同卡同时驻留会在 1024² 解码 OOM。
- **`turbo` 用自带的 VAE**（`models/turbo/vae`，是同一模型架构的 bf16 存档，
  `latents_mean`/`latents_std` 与 `base` 逐项相同，加载时统一转 fp32）。
  它比 `base` 的 fp32 存档多一次 bf16 舍入；要做严格的跨配置画质对比，
  建议把两份 latent 统一用 `models/base/vae` 解码。
- 预编码条件是 BF16、`image=None`、官方模板，回放前校验 prompt sha256 与编码器 revision。
- 所有配置共用同一批 prompt ID、同一种子、同一张卡、同一后端，故可做配对比较。

## 第三方许可

本仓库**不再分发模型权重**，只记录 revision 与校验值。Qwen-Image-2.1 及其蒸馏权重为
**Qwen Research License（仅限非商业）**；数据来自 LongText-Bench、GenEval、COCO 验证集镜像，
各自遵循原许可。详见 `NOTICE.md`。
