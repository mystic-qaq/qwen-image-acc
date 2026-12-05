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
   的优势全部体现在质量上——**同样是 8 步，纯减步的 `base-8` 文字 CER 是 0.562，蒸馏的 `turbo`
   是 0.353**。4 步 `lightning` 甚至做到 0.293（比 40 步 `base` 的 0.347 更好），见下节与 `samples/quality/`。
3. **量化不是本管线的有效加速维度**：只减字节的量化在 compute-bound 管线上必然无效——
   `W8A16` 把权重从 13.9 GiB 压到 7.5 GiB，延迟反而慢 8%。只有把计算搬到 INT4 张量核的融合方案
   才可能真正加速（`W4A4`），但缺发布方加载器，未能验证。详见报告第九节。

完整报告：速度部分 `results/BASELINE_4090_REPORT.md`，质量部分 `results/QUALITY_REPORT.md`。
图表：`results/latency_4090.png`；质量表格：`results/quality/tables.md`。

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
| 文字 / GenEval / Clean-FID 的**数值** | 能，需同评分环境 | 120 条文字 + GenEval-72 + COCO-128 全部做了，逐图记录与 OCR 文本都在仓库里。但要复现**绝对 CER** 需同一 OCR 栈（RapidOCR）、同一归一化规则；GenEval 需官方 scorer 与检测器权重 |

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

## 质量评测（预算子集，3090 GPU 生成与评分）

三套质量集都跑了，**不是冒烟**：文字 120 条、GenEval-72、COCO-128。其中 30 条测速复用的
prompt 图直接取 4090 的解码结果，其余 90 条文字 + GenEval + COCO 在 3090 上生成
（同一套内部不混卡），评分统一在 3090 上做。所有数字由 `tools/quality_tables.py`
从逐图记录重算，OCR 文本、检测框、GenEval 判定都在 `results/quality/`。
完整叙述见 `results/QUALITY_REPORT.md`。

### 文字质量 · 30 条配对测速集（4090 生成，30 图 / 105 个文字块 / 1675 字符）

| 配置 | CER ↓ | 区块完全匹配 ↑ | 漏字率 ↓ | 布局通过 ↑ | 联合通过 ↑ | zh CER | en CER |
|---|---:|---:|---:|---:|---:|---:|---:|
| `base` 40 步 | 0.347 | 0.543 | 0.000 | 1.000 | 0.278 | 0.211 | 0.406 |
| `base-25` | 0.355 | 0.543 | 0.000 | 1.000 | 0.278 | 0.213 | 0.418 |
| `base-16` | 0.323 | 0.505 | 0.000 | 1.000 | 0.278 | 0.294 | 0.336 |
| `base-8` | **0.562** | **0.343** | **0.067** | 1.000 | **0.000** | 0.447 | **0.624** |
| `turbo` 8 步 | 0.353 | 0.533 | 0.000 | 1.000 | 0.278 | 0.269 | 0.399 |
| `lightning` 4 步 | **0.293** | **0.600** | 0.000 | 1.000 | 0.278 | **0.209** | **0.330** |
| `dbcache` | 0.370 | 0.543 | 0.000 | 1.000 | 0.278 | 0.198 | 0.448 |
| `taylorseer` | 0.344 | 0.533 | 0.000 | 1.000 | 0.278 | 0.213 | 0.401 |
| `fp8` | 0.346 | 0.543 | 0.000 | 1.000 | 0.278 | 0.205 | 0.411 |

### 文字质量 · 90 条剩余集（3090 生成，90 图 / 382 块 / 7503 字符，长文本为主）

| 配置 | CER ↓ | 区块完全匹配 ↑ | 漏字率 ↓ | 布局通过 ↑ | 联合通过 ↑ | zh CER | en CER |
|---|---:|---:|---:|---:|---:|---:|---:|
| `base` | 0.374 | 0.508 | 0.018 | 1.000 | 0.091 | 0.200 | 0.433 |
| `turbo` | 0.373 | 0.495 | 0.018 | 1.000 | 0.091 | 0.244 | 0.417 |
| `lightning` | 0.379 | 0.487 | 0.016 | 1.000 | 0.091 | **0.176** | 0.447 |

### 通用质量（3090 生成，单种子 42）

| 配置 | GenEval ↑ | 正确/总数 | HPSv2.1 ↑ | Clean-FID ↓ |
|---|---:|---:|---:|---:|
| `base` | 0.444 | 32/72 | 0.2591 | 173.58 |
| `turbo` | 0.458 | 33/72 | 0.2643 | 179.05 |
| `lightning` | **0.569** | **41/72** | **0.2762** | 175.13 |

GenEval 分项（每桶 12 条）：`lightning` 的优势主要来自 counting（**7/12** vs base 2/12）
与 two_object（8/12 vs 6/12），这也是它 GenEval 高出 9 分的原因。

### 五条能直接用的结论

1. **伤文字的是“裸减步”，不是“加速”。** 同权重砍到 8 步（`base-8`）CER 从 0.347 恶化到
   0.562、出现 6.7% 漏字、联合通过率归零；而同样 8 步的蒸馏 `turbo` 仍有 0.353。
2. **4 步 `lightning` 的文字质量总体无损、中文占优。** 30 条集 CER 0.293（最好）；
   90 条难集上总体打平（0.379 vs 0.374），中文更好（0.176 vs 0.200）。英文略差（0.447 vs 0.433）。
3. **`turbo` 对中文有系统性小幅损伤。** 0.269 vs 0.211（30 条）、0.244 vs 0.200（90 条），
   两个独立样本集同向复现，不是噪声。
4. **缓存类：`taylorseer` 同速下严格优于 `dbcache`。** 两者都 2.36×，但 `dbcache` 把英文 CER
   从 0.406 拉到 0.448，一阶泰勒补偿后回到 0.401——跳步伤细节，预测能修。
5. **`fp8` 文字无损**（0.346 ≈ 0.347）且 allocated 显存减半（14.2 → 8.1 GiB），
   它的定位是省显存，不是提速（1.04×）。

### 怎么读这些数字（重要）

- **两套文字集不能混卡比绝对 CER**：30 条是 4090 生成、90 条是 3090 生成。表内相对比较有效，
  跨表比绝对值的偏差里混着卡差异。
- **都是预算子集**：GenEval 72 条单种子（官方 553 条 × 4 种子取最优）、COCO-128（官方 5000）。
  单种子分数系统性偏低，**只用于配置间相对比较，不要当论文数字**。
- **Clean-FID 绝对值无意义**：128 张子集的上偏很大，三配置差 <5.5 属噪声范围内，
  只能说"没有配置出现分布崩坏"。
- **覆盖不对称**：文字 30 条集有全部 9 个配置（含 `base-25`/`base-16`/`base-8`/`dbcache`/`taylorseer`），
  但 90 条集、GenEval-72、COCO-128 只做了 `base`/`turbo`/`lightning`。所以减步与缓存类的质量判断
  只有 30 条文字集（105 个目标块）这一份证据，没有 GenEval/FID 侧的独立验证。
- **跨卡不能逐位复现**：同一 prompt/seed 在 4090 与 3090 的 base latent cosine 0.993–0.998、
  RGB PSNR 19.6–25.2 dB，结构一致但细节有别。所以质量比较一律同卡内做，表见
  `results/quality/tables.md` 第 5 节。
- `results/quality-scaffold/` 保留为**评分链路的 12/6/4 条自检**（用来对量级、查 OCR 环境），
  正式的 120/72/128 结果在 `results/quality/`。

## 仓库结构

```
data/            冻结的 prompt 集（paid_sets.json 记录抽样种子）
  paid_latency.jsonl        30 条配对测速集（速度表全部出自这一份）
  paid_text_remaining.jsonl 另外 90 条文字测试（与上面合计 120 条文字集）
  paid_geneval72.jsonl      GenEval 预算子集 72 条
  paid_coco128.jsonl        Clean-FID 预算子集 128 条
  text_test.jsonl geneval.jsonl coco_fid.jsonl  完整集
embeddings/      30 条配对集的预编码条件（base/ 与 turbo/，文件名是 prompt 的 sha256）
harness/         计时与评分脚本、依赖锁定、权重清单（asset-lock.json）
  quality/           质量评测的实际运行脚本（OCR / GenEval / COCO / 解码调度）
results/         报告、图表、汇总、逐图原始记录
  BASELINE_4090_REPORT.md   速度报告（十章，含量化定论）
  QUALITY_REPORT.md         质量报告原件（3090 侧，120/72/128）
  records/           每个配置的 samples.jsonl（30 条）与 run.json
  records-quant/     W8A16 的记录
  records-smoke/     冒烟试验（3 条/配置）
  quality/           质量评测的原始记录与自动生成的表格
    text30/            9 个配置 × 30 图 的 CER/匹配/布局 汇总 + 逐图 OCR 明细
    text90/            3 个配置 × 90 图（同结构）
    geneval/           3 个配置 × 72 条的 official scorer 输出 + HPS
    coco/              3 个配置 × 128 条的 Clean-FID
    generations/       3090 生成记录（逐图去噪耗时，用于算 GPU-hours）
    parity/            4090 vs 3090 跨卡一致性（重算值）
    tables.md          由 tools/quality_tables.py 自动生成，勿手改
    summary.json       机器可读汇总
  quality-scaffold/  12/6/4 条的评分链路自检（对量级用，不是结论）
samples/         解码样图
  quality/text/      9 配置 × 3 个代表性 prompt（按逐图 CER 差异挑的）
  quality/parity-3090/  3090 侧同 prompt 的对照图
tools/           报告/图表/质量表格生成，以及 compare_runs.py 配对比较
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
