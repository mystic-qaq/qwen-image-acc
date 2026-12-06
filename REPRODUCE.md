# 复现步骤

分两段：**3090 侧**准备权重与预编码 → **租用机（4090）侧**测速 → **回 3090** 解码与评分。
文本编码器不上租用机，这是能把 BF16 DiT 塞进 24 GB 的前提。

## 0. 环境

```bash
# 租用机 / 本地服务器通用
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python \
  --index https://download.pytorch.org/whl/cu130 --default-index https://pypi.org/simple \
  --index-strategy unsafe-best-match --constraint requirements-linux-lock.txt \
  --requirement requirements-inference.txt
```

锁定版本见 `harness/requirements-linux-lock.txt`，关键项：

| 包 | 版本 |
|---|---|
| torch / torchvision | 2.12.1+cu130 / 0.27.1+cu130 |
| diffusers | 0.43.0 |
| transformers | 5.24.1 |
| cache-dit | 1.5.7 |
| torchao | 0.18.0 |

`python -c 'import torch; assert torch.cuda.get_device_capability(0) >= (8,9)'` —— FP8 路径要求 sm_89 以上。

## 1. 拉权重（不要手工下载）

```bash
python harness/fetch_assets.py base turbo lightning --check --denoise-only
```

`harness/asset-lock.json` 固定了每个仓库的 revision 与逐文件 SHA256。租用机只需要
**DiT + VAE + processor**，不需要两个文本编码器（约省 17.5 GB）。

## 2. 预编码（3090 侧，有文本编码器的机器）

`harness/run_baselines.py encode` 按官方 revision 加载 `text_encoder` 与 `processor`，用 BF16、
`image=None`、单 prompt 调 `encode_prompt`，只保存 `prompt_embeds` 与可能为空的 `prompt_embeds_mask`
到 CPU。文件名是 prompt 的 sha256，metadata 里写入编码器 revision 与 prompt 哈希，回放时强制校验。

```bash
P=.venv/bin/python
$P run_baselines.py encode --model base
$P run_baselines.py encode --model turbo
```

**本仓库 `embeddings/` 已含 30 条配对集的预编码**，测试这批 prompt 时可直接跳过这一步。
换新 prompt 才需要重跑 encode。

同机回放对拍（可选，用于确认回放与原生编码逐位一致）：

```bash
$P run_baselines.py parity --model base --limit 3 --steps 8 --output runs/parity-base
```

## 3. 测速（租用机）

先用冒烟集确认路径与显存，再放量：

```bash
bash run_trial.sh runs/trial          # 10 个配置 × 3 条，产出 status.tsv / speed-summary.json / gpu-hours.tsv
```

正式配对测速**必须成对做**：先在你这张卡上跑 `base`，再跑候选，中间不要重启进程以外的东西。
`score_general.py summarize` 要求两份记录的 `physical_gpu` / `host` / `platform` 完全相等才给加速比
（跨机器会返回 `None`，这是防止拿别人的卡当分母）；日常迭代用 `tools/compare_runs.py`，
它只要求 prompt 集、分辨率、seed 一致，并会把你的 `base` 与发布值做漂移核对。

正式配对测速（本仓库的数字出自这条命令）：

```bash
P=.venv/bin/python
for p in base base-25 base-16 base-8 turbo lightning dbcache taylorseer; do
  $P run_baselines.py generate --preset $p \
     --prompts data/paid_latency.jsonl --seeds 42 \
     --warmup 1 --height 1024 --width 1024 --latent-only --output runs/lat/$p
done
$P score_general.py summarize --base runs/lat/base --output runs/lat/speed-summary.json \
   runs/lat/base-25 runs/lat/base-16 runs/lat/base-8 runs/lat/turbo runs/lat/lightning \
   runs/lat/dbcache runs/lat/taylorseer
$P score_general.py estimate --summary runs/lat/speed-summary.json > runs/lat/gpu-hours.tsv
```

要点：

- `--latent-only`：只存 latent，省磁盘也省时间；解码留到 3090。
- `--warmup 1`：预热不计入统计，但会用第一条 prompt 跑一整轮。
- 半途中断可用**同一命令同一输出目录**续跑（按 `sample_id` 已完成的会跳过）。
- **不要**给 40 步配置开 `--profile`。实测 profiler trace 在一个 40 步 int8 配置上膨胀到 3.0 GB，
  解析阶段的 `key_averages()` 会把进程拖死数分钟，得不偿失。要拆内核时间，单独跑一个短 profile。

## 4. 解码与评分（回 3090）

```bash
P=.venv/bin/python
$P run_baselines.py decode --run runs/lat/base --output runs/lat/base-rgb --limit 4
$P evaluate_text.py --prompts data/paid_latency.jsonl --run runs/lat/base-rgb
$P score_general.py hps   --prompts data/paid_geneval72.jsonl --run runs/geneval/base-rgb --output runs/geneval/base-rgb/hps.json
$P score_general.py geneval-input --prompts data/paid_geneval72.jsonl --run runs/geneval/base-rgb --output runs/geneval/base-rgb/official-input
.venv-geneval/bin/python run_geneval.py runs/geneval/base-rgb/official-input --out runs/geneval/base-rgb/geneval.jsonl
$P score_general.py fid --prompts data/paid_coco128.jsonl --run runs/coco/base-rgb \
   --references models/coco/val2017 --scratch runs/coco/base-rgb/fid-input --output runs/coco/base-rgb/fid.json
```

VAE 用 FP32 独立进程解码；`denoise_ms` 里不含解码，解码单独记在 `isolated_vae_ms`。

跑完想确认评分环境是否正常，可以和 `results/quality_3090/scaffold/` 里的 12/6/4 条验证结果对量级：
base 的文字 CER 应在 1% 量级、`exact_span_rate` 约 93%、布局通过率 100%；
6 张图上的 HPSv2.1 约 0.22。对不上先查 OCR 语言设置与检测阈值，不要直接怀疑模型。

> 注意：脚手架那 12 条是**短文本海报**，CER 天然低；正式 120 条文字集以长文本为主，
> base 的 CER 是 0.35 量级（见 `results/quality_3090/tables.md`）。不要拿 0.7% 去对 35% 而以为跑错了。
>
> **〔2026-12-06 起〕** 上述 CER 为 v1 历史口径（含匹配/标点假错，见 `results/reports/TEXT_CER_AUDIT.md`）。
> 正式质量结论请用 v2 评分器：
>
> ```bash
> $P harness/score_text_v2.py --runs runs/lat/base-rgb/text_metrics ... \
>    --out results/text_scoring/v2 --gold results/text_scoring/audit_gold.jsonl
> ```
>
> 主指标 span_accuracy（order-free、去标点），副指标 cer_punct；
> 金标准回归必须 agree=314 disagree=0。主表见 `results/reports/TEXT_METRICS_V2.md`。

### 4.1 完整质量评测（我们实际跑的那一套）

仓库里提交的是 120 条文字 / GenEval-72 / COCO-128 的结果，复现顺序与批跑脚本见
`results/quality_3090/README.md`；实际调度用的 shell 在 `harness/quality/`：

```bash
bash harness/quality/decode-all.sh     # 9 个配置的 30 条集：latent → RGB
bash harness/quality/ocr-score.sh      # 9 个配置 × 30 图的 CER / 布局
bash harness/quality/gen-worker.sh     # 3090 侧生成 text90 / geneval / coco
bash harness/quality/score-worker.sh   # 解码 + OCR / HPS / GenEval / Clean-FID
```

脚本里的根目录是原始运行条件（`/home/xy/image_acc`），换机器改这几行即可。

### 4.2 T 轴文献对照补充（批 6–9，2026-12-06 晚–12-07）

```bash
bash harness/t_batch6.sh   # dcache / taylor-seer / Δ-DiT 原调度与反序 / bc12 同预算对照 + vcache≡x0cache 等价检查（8 题）
bash harness/t_batch7.sh   # dcache / taylor-seer / dd-stage 30 条确认 + ta12 文字感知块缓存（8 题）
bash harness/t_batch8.sh   # ta12 30 条确认
mkdir -p runs/taxis8 && cp results/t_axis/drift/token_masks.json runs/taxis8/
bash harness/t_batch9.sh   # 文字/背景 token 漂移拆分探针（8 题，背景复用可行性，报告 §13）
python tools/t_equiv_check.py --a runs/taxis30/vcache --b runs/taxis30/x0cache --out equiv.json
```

脚本根目录同为 `/home/xy/image_acc`（平铺布局）。结果与结论见 `results/reports/T_AXIS_REPORT.md` §10、§13；
8 题与 30 条集的 v2 输出**分开存放**（`results/text_scoring/v2_debug8/` 与 `results/text_scoring/v2/`），
评分器按 run 目录名命名输出，混放会同名覆盖。

## 5. 重新生成本报告

```bash
python tools/make_report.py      # 读 results/speed_4090/records/**/samples.jsonl，重算所有数字，写 results/reports/BASELINE_4090_REPORT.md
python tools/make_chart.py       # 延迟柱状图 + 延迟-步数线性图（需要 pip install matplotlib，推理环境里没有）
python tools/quality_tables.py   # 读 results/quality_3090/**，重算质量表格，写 results/quality_3090/tables.md + summary.json
```

报告里没有一个手填的数字：p50/p95、加速比、bootstrap 区间、显存、GPU-hours、
质量指标（CER / 匹配率 / GenEval / HPS / FID）全部从原始记录计算。
**已验证**：用本仓库提交的 `results/speed_4090/records/` 重跑 `make_report.py`，输出与
`results/reports/BASELINE_4090_REPORT.md` 的**数值部分逐字节一致**（§5 为手写定性抽检，不参与重算）；
`quality_tables.py` 重算的表格与
`results/reports/QUALITY_REPORT.md` 的数值逐项一致。串过这两条链路，说明记录是完整自洽的。

## 踩过的坑（复现时容易再遇到）

| 现象 | 原因 | 处理 |
|---|---|---|
| `pip install` 报依赖已满足，但 `import torch` 缺模块 | 半途中断的传输留下空目录，`dist-info` 却还在 | 删掉残缺包目录重装；或直接用镜像自带 torch，再补装其余 |
| 1024² 解码 OOM | BF16 DiT 与 FP32 VAE 同进程驻留 | 去噪与解码分进程 |
| profiler trace 数 GB、进程假死 | 40 步 × 全量活动 trace | 不给正式循环开 profile |
| 2048² 解码 OOM | 分辨率翻 4 倍、注意力超线性 | `decode --vae-tiling`；去噪峰值约 16.1 GiB，24 GB 卡可承受 |
| `TorchAO` INT4 报 `Requires mslk >= 1.0.0` | `mslk` 不在 PyPI | 本环境下 INT4 权重路径不可用，见报告第九节 |
| 缓存类配置看起来"步数没变快" | `denoise_ms/steps` 按名义 40 步折算 | 用 `samples.jsonl` 里的 `cache_blocks[].cached_steps` 算实际前向数 |
