# 质量评测原始记录（120 条文字 / GenEval-72 / COCO-128）

这里放的是**跑出来的东西**，不是结论。数字由 `tools/quality_tables.py` 从这些记录重算，
生成 `tables.md` 与 `summary.json`；叙述性结论见 `../reports/QUALITY_REPORT.md` 与根目录 README。

> **〔口径勘误 2026-12-06〕** 本目录的文字 CER / 完全匹配为 **v1 历史口径**，约八成编辑数
> 为匹配/标点假错（审计见 `../reports/TEXT_CER_AUDIT.md`）。**正式质量结论以 v2 为准**：
> `../reports/TEXT_METRICS_V2.md` + `../text_scoring/v2/`（span_accuracy，314 条人工金标准回归全一致）。
> 本目录记录保留作逐图核对与历史复现之用。GenEval/HPS/Clean-FID 记录不受影响。

## 评测了什么

| 集合 | prompt 文件 | 条数 | 生成卡 | 评分 | 指标 |
|---|---|---:|---|---|---|
| 文字（测速复用集） | `data/paid_latency.jsonl` | 30 | RTX 4090 | 3090 / RapidOCR | CER、区块完全匹配、漏字率、布局通过、联合通过 |
| 文字（剩余集） | `data/paid_text_remaining.jsonl` | 90 | RTX 3090 | 3090 / RapidOCR | 同上 |
| GenEval 预算子集 | `data/paid_geneval72.jsonl` | 72（6 类 × 12） | RTX 3090 | 官方 scorer（mmdet + Mask2Former） | 正确率、分项 |
| 美学分 | 同 GenEval 的 72 张 | 72 | RTX 3090 | HPSv2.1（`HPS_v2.1_compressed.pt`） | HPSv2.1 |
| Clean-FID | `data/paid_coco128.jsonl` | 128 | RTX 3090 | clean-fid，参考 COCO val2017 | Clean-FID（clean 模式） |

文字 30 + 90 = 120 条，覆盖 `data/text_test.jsonl` 全集，两组 prompt 不重叠。
所有生成的 seed 都是 42，分辨率 1024²，batch 1。

**覆盖是对称的，注意差别**：文字 30 条集有全部 9 个配置（`base` `base-25` `base-16` `base-8`
`turbo` `lightning` `dbcache` `taylorseer` `fp8`），但 90 条剩余集、GenEval-72、Clean-FID-128
只做了 `base` / `turbo` / `lightning`。所以"减步类"和"缓存类"的质量结论只有 30 条文字集
（105 个目标文字块）这一份证据，没有 GenEval / FID 侧的独立验证。

## 目录

```
text30/<preset>/summary.json      evaluate_text.py 的汇总（all + 分语言）
text30/<preset>/per_image.jsonl   逐图：OCR 原始文本+置信度+框，目标片段匹配明细（edits/characters/exact）
text90/<preset>/...               同上，90 条剩余集
geneval/<preset>/geneval.jsonl    官方 scorer 逐图判定：tag / prompt / correct / reason / 检测框 details
geneval/<preset>/hps.json         HPSv2.1 逐图与均值
coco/<preset>/fid.json            Clean-FID（images_per_set=128, mode=clean）
generations/<suite>/<preset>/     3090 生成记录：run.json（config、prompt_ids）+ samples.jsonl（逐图 denoise_ms、tokens、显存）
parity/parity.json                4090 vs 3090 同 prompt/seed 的 latent 与 RGB 差异（本仓库重算）
logs/                             实际运行时的工作脚本日志（解码、OCR、评分、调度）
tables.md / summary.json          自动生成，勿手改
```

`<preset>` 取值：文字 30 条集为 `base base-25 base-16 base-8 turbo lightning dbcache taylorseer fp8`；
文字 90 条集、GenEval、COCO 为 `base turbo lightning`。

## 指标定义

- **CER**：OCR 文本与目标文本都做 NFC 归一化并去掉所有空白后，按字符级编辑距离 / 目标字符数。
  大小写与标点保留（不做 lowercase、不剥标点）。多行目标按检测框合并后再比。
- **区块完全匹配**：一个目标文字块（如整句标语）只有 OCR 读到的内容整体一致才算匹配；
  部分命中算错，但编辑距离仍按字符累计。
- **漏字率**：目标块完全没有匹配到任何 OCR 框的比例。
- **布局通过**：目标里声明的相对位置关系（如 A 在 B 左侧/上方）是否成立。
- **联合通过**：文字块匹配 **且** 布局关系成立。
- **GenEval**：官方 `evaluate_images.py` + `summary_scores.py`，检测器 Mask2Former（COCO 配置）。
- **Clean-FID**：clean-fid 的 `clean` 模式，参考集 COCO val2017 中抽的 128 张。

## 三个必须知道的口径问题

1. **30 条与 90 条不能混卡比绝对 CER。** 前者在 4090 生成，后者在 3090 生成。
   同一 prompt/seed 的跨卡 latent cosine 只有 0.993–0.998（见 `parity/parity.json`），
   长文本细节差异更明显。表内相对比较有效，跨表比绝对值会把卡差异算进方法差异。
2. **都是预算子集。** GenEval 官方协议是 553 条 × 4 种子取最优，这里是 72 条单种子；
   COCO 官方 5000 张，这里 128 张。**绝对值系统性偏低，只能做配置间相对比较。**
3. **Clean-FID 的绝对值不要引用。** 128 张子集的上偏很大，三配置相差 <5.5 在噪声内。

## 复现方式

```bash
# 1) 生成（每套集合，preset 换成 base/turbo/lightning）
P=.venv/bin/python
$P run_baselines.py generate --preset base --prompts data/paid_text_remaining.jsonl \
   --seeds 42 --warmup 1 --height 1024 --width 1024 --latent-only --output runs/q/text90/base

# 2) 解码（FP32 VAE 独立进程）
$P run_baselines.py decode --run runs/q/text90/base --output runs/q/text90/base-rgb

# 3) 文字 / 布局
$P evaluate_text.py --prompts data/paid_text_remaining.jsonl \
   --run runs/q/text90/base-rgb --output runs/q/score/text90/base

# 4) GenEval + HPS（需要 .venv-geneval，见 harness/quality/setup_geneval.sh）
$P score_general.py hps --prompts data/paid_geneval72.jsonl --run runs/q/... --output hps.json
$P score_general.py geneval-input --prompts data/paid_geneval72.jsonl --run runs/q/... --output official-input
.venv-geneval/bin/python run_geneval.py official-input --out geneval.jsonl

# 5) Clean-FID（需要 COCO val2017 参考集，见 harness/quality/setup_coco.py）
$P score_general.py fid --prompts data/paid_coco128.jsonl --run runs/q/... \
   --references models/coco/val2017 --scratch fid-input --output fid.json
```

`harness/quality/` 下的 `*.sh` 是我们实际跑批的调度脚本（路径硬编码为
`/home/xy/image_acc`，是原始运行条件，按自己的根目录改即可）。

## 生成图片在哪

图片体积大（1470 张 PNG ≈ 1.6 GB），没有进 git。两种获取方式：

- 用本仓库 Release 的 `quality-latents-3090.tar.gz`（3 配置 × 290 张 = 870 个 latent），
  解压后按上面的第 2 步解码即可得到逐位相同的 RGB；
- 文字 30 条集的 latent 已在 v1.0 baseline Release 里（9 配置 × 30 条），无需重跑。

`../samples/quality/text/` 里另有 9 配置 × 3 个代表性 prompt 的解码图，仅用于目视对照。
