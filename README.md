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
   的优势只能体现在质量上，需要在 3090 侧评分证明。
3. **量化不是本管线的有效加速维度**：只减字节的量化在 compute-bound 管线上必然无效——
   `W8A16` 把权重从 13.9 GiB 压到 7.5 GiB，延迟反而慢 8%。只有把计算搬到 INT4 张量核的融合方案
   才可能真正加速（详见报告第九节）。

完整报告：`results/BASELINE_4090_REPORT.md`。图表：`results/latency_4090.png`。

## 仓库结构

```
data/            冻结的 prompt 集与抽样脚本产物（paid_sets.json 记录抽样种子）
  paid_latency.jsonl        30 条配对测速集（本次全部数字都出自这一份）
  paid_text_remaining.jsonl 另外 90 条文字测试
  paid_geneval72.jsonl      GenEval 预算子集 72 条
  paid_coco128.jsonl        Clean-FID 预算子集 128 条
  text_test.jsonl geneval.jsonl coco_fid.jsonl  完整集
embeddings/      30 条配对集的预编码条件（base/ 与 turbo/，文件名是 prompt 的 sha256）
harness/         计时与评分脚本、依赖锁定、权重清单（asset-lock.json）
results/         报告、图表、汇总、逐图原始记录
  records/         每个配置的 samples.jsonl（30 条）与 run.json
  records-quant/   W8A16 的记录
  records-smoke/   冒烟试验（3 条/配置）
samples/         解码样图（5 个配置 × 3 个 prompt）
tools/           报告与图表的生成脚本（所有数字从 records 重算，不手填）
```

## 我要测自己的方法，怎么接？

**前提：不要改 `denoise_ms` 的定义，也不要重新编码文本。** 用本仓库 `embeddings/` 里的条件、
`data/paid_latency.jsonl` 的 30 条 prompt、seed 42，才能和上表直接并列。

1. 按 `harness/fetch_assets.py` + `asset-lock.json` 拉权重（含 revision 与 SHA256 校验）。
2. 在 `harness/run_baselines.py` 的 `PRESETS` 里加一条预设，指向你的权重/配置；
   若替换 DiT，仿照 `lightning-v2` 分支用 `QwenImage21Transformer2DModel.from_pretrained`，或仿照
   `dbcache` 分支在 `enable_cache(...)` 处接你的缓存策略。
3. 跑：

```bash
P=.venv/bin/python
$P run_baselines.py generate --preset <你的预设> \
   --prompts data/paid_latency.jsonl --seeds 42 \
   --warmup 1 --height 1024 --width 1024 --latent-only --output runs/mymethod
```

4. 和对齐：

```bash
$P score_general.py summarize --base results/records/base --output runs/mymethod-speed.json runs/mymethod
```

`--base` 指向本仓库的记录目录即可复用这条基线；bootstrap 95% 区间要求样本 ≥ 30 条。

详见 `REPRODUCE.md`，包含环境锁定、3090/4090 分工、评分流程和踩过的坑。

## 口径要点

- `denoise_ms`：首次 DiT 前向进入 → 最后一次 scheduler 更新后 `cuda.synchronize`。
  含 prefix KV 首次构建与缓存判定，不含文本编码、VAE 解码、磁盘 IO。
- BF16 DiT + **FP32 VAE 分进程**解码。同卡同时驻留会在 1024² 解码 OOM。
- 预编码条件是 BF16、`image=None`、官方模板，回放前校验 prompt sha256 与编码器 revision。
- 所有配置共用同一批 prompt ID、同一种子、同一张卡、同一后端，故可做配对比较。

## 第三方许可

本仓库**不再分发模型权重**，只记录 revision 与校验值。Qwen-Image-2.1 及其蒸馏权重为
**Qwen Research License（仅限非商业）**；数据来自 LongText-Bench、GenEval、COCO 验证集镜像，
各自遵循原许可。详见 `NOTICE.md`。
