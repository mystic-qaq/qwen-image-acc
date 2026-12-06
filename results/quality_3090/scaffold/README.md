# 评分链路自检（12/6/4 条冒烟样本，不是质量结论）

这里的文件只回答一个问题：**评分链路是通的，且你跑出来的量级应该和这里一致。**
它们跑在 `data/smoke.jsonl` 的 12 条冒烟样本上，样本量远不足以支撑任何质量排名。

> **正式的完整质量结果不在这里**，在 `results/quality_3090/`：文字 120 条（30 + 90）、
> GenEval-72、COCO-128，9 / 3 个配置，含逐图 OCR 明细与官方 scorer 判定。
> 本目录保留的意义是对量级——如果你的 OCR 环境在这 12 张图上跑出 20% 的 CER，
> 说明评分环境配错了，而不是模型有问题。

## 实测结果（12 条冒烟样本）

| 指标 | 配置 | 样本量 | 结果 | 文件 |
|---|---|---:|---|---|
| 文字 CER ↓ | base 40 步 | 12 图 / 15 目标片段 / 148 字 | **0.68%** | `text-base/summary.json` |
| 文字区块完全匹配率 ↑ | base 40 步 | 15 | **93.3%** | `text-base/summary.json` |
| 布局关系通过率 ↑ | base 40 步 | 7 | **100%** | `text-base/summary.json` |
| 文字 CER ↓ | turbo 8 步 | 12 图 / 15 片段 / 148 字 | **1.35%** | `text-turbo/summary.json` |
| 文字区块完全匹配率 ↑ | turbo 8 步 | 15 | **93.3%**（缺字率 6.7%） | `text-turbo/summary.json` |
| 布局关系通过率 ↑ | turbo 8 步 | 7 | **100%** | `text-turbo/summary.json` |
| HPSv2.1 ↑ | base 40 步 | 6 图 | **0.2168** | `geneval/hps.json` |
| GenEval 正确率 | base 40 步 | 6 图（6 个类别各 1） | **2/6** | `geneval/geneval.jsonl` |
| Clean-FID ↓ | base 40 步 | 4 对 COCO | **288.6** | `fid/fid.json` |

## 怎么读这些数字

- **文字指标可用作量级参考。** base 与 turbo 在同一批 12 张图上 CER 分别是 0.68% 和 1.35%，
  差距在一个百分点量级内，符合"8 步蒸馏会掉一点文字精度但不多"的预期。
  但 15 个目标片段太小，两个配置的 `exact_span_rate` 都是 93.3%（各错 1 个），
  **分辨不出优劣**，只能说"都还不错"。
- **GenEval 2/6 没有意义。** 6 张图、6 个类别各 1 张，一张错就等于该类别 0 分。
  这里只验证了官方 scorer 能正确调用检测器并给出 `correct`/`reason`。
- **Clean-FID 288.6 不要引用。** 4 对图的 FID 噪声极大，量级完全由样本量决定。
  它只证明 `cleanfid` 能跑通 `mode="clean"` 与参照目录链接。
- **per_image.jsonl 的字段格式是重点。** OCR 框、原字符串、`edits`/`characters`/`exact`、
  `relations`/`joint_pass` 都保留了下来，人工复核可以直接用。照这个格式产出，就能和
  项目里已有的 `evaluate_text.py aggregate` 对齐。

## 跑正式质量评测

```bash
# 1) 在租用机（或任意有卡机器）产出 latent
$P run_baselines.py generate --preset base --prompts data/paid_latency.jsonl \
   --seeds 42 --warmup 1 --height 1024 --width 1024 --latent-only --output runs/lat/base

# 2) 回 3090 解码（FP32 VAE，独立进程）
$P run_baselines.py decode --run runs/lat/base --output runs/lat/base-rgb

# 3) 文字：OCR + 排版
$P evaluate_text.py --prompts data/paid_latency.jsonl --run runs/lat/base-rgb
#    → runs/lat/base-rgb/text_metrics/{per_image.jsonl,summary.json}

# 4) 通用指标
$P score_general.py hps --prompts data/paid_geneval72.jsonl --run runs/ge/base-rgb --output runs/ge/base-rgb/hps.json
$P score_general.py geneval-input --prompts data/paid_geneval72.jsonl --run runs/ge/base-rgb --output runs/ge/base-rgb/official-input
.venv-geneval/bin/python run_geneval.py runs/ge/base-rgb/official-input --out runs/ge/base-rgb/geneval.jsonl
$P score_general.py fid --prompts data/paid_coco128.jsonl --run runs/co/base-rgb \
   --references models/coco/val2017 --scratch runs/co/base-rgb/fid-input --output runs/co/base-rgb/fid.json
```

GenEval 用官方 scorer（`.venv-geneval` 环境）；对类别取宏平均，不要直接对图片取平均。
