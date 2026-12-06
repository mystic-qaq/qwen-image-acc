# 文字质量修正口径（v2）主表

日期：2026-12-06 · 评分器：`harness/score_text_v2.py` · 逐 span 记录：`results/text_scoring/v2/`
背景与假错分解见 `TEXT_CER_AUDIT.md`；本文件是**修正后的质量结论依据**。

## 0. 口径

- **span_accuracy（主指标）**：目标串去标点后能否被 OCR 框的**紧凑子集、order-free** 完整拼出
  （允许跨行/跨面板组合、合并框的 token-run 拆分；跨 target 不重复占用同一文本段）。
  对应 LongText-Bench 官方 order-free Text Accuracy 的 OCR 近似实现。
- **cer_punct（副指标）**：同匹配下的去标点编辑距离 / 去标点字符数，仅作诊断。
- 标点字形风格差异（' vs "）不计错；v1 的"阅读序连续拼接 + 保留标点"口径作废（见勘误）。
- **金标准回归**：314 个人工判定 span（`results/text_scoring/audit/audit_gold.jsonl`）上
  v2 与 `recoverable_from_ocr` 标签 **314/314 一致**。
- 残差偏差：艺术字/手写体/小字的 OCR 误读仍会使 v2 低估（30 条集约 4 span/配置）；
  人工审计字形口径见 §3。VLM-OCR 复核列为后续工作。

## 1. 基线九配置（30 条配对集，4090 生成 / 3090 评分）

| 配置 | span_accuracy ↑ | cer_punct ↓ | v1 CER（作废口径） |
|---|---:|---:|---:|
| base 40 步 | 0.933 | 0.013 | 0.347 |
| base-25 | 0.943 | 0.007 | 0.355 |
| base-16 | 0.924 | 0.023 | 0.323 |
| **base-8** | **0.533** | **0.331** | 0.562 |
| turbo 8 步 | 0.943 | 0.011 | 0.353 |
| lightning 4 步 | 0.943 | 0.012 | 0.293 |
| dbcache | 0.933 | 0.008 | 0.370 |
| taylorseer | 0.924 | 0.008 | 0.344 |
| fp8 | 0.933 | 0.009 | 0.346 |

**区分度恢复**：裸减步 base-8 崩塌（0.533）与其余配置（0.92–0.94）清晰分离；
健康配置之间差异 ≤2 span，属 OCR 噪声带。v1 口径下"lightning 文字最优"不再成立
（0.943 与 base-25/turbo 并列，差异在噪声内）。

## 2. T 轴配置（3090 生成与评分）

| 配置 | span_accuracy ↑ | cer_punct ↓ |
|---|---:|---:|
| ref lightning 4 步 | 0.943 | 0.006 |
| s3-uniform 3 步 | 0.924 | 0.014 |
| **s3-b 3 步** | 0.924 | 0.014 |
| vcache | 0.933 | 0.016 |
| x0cache | 0.933 | 0.016 |
| taylor-a50 | 0.924 | 0.019 |
| vcache-s1（跳早期步） | 0.857 | 0.035 |
| 路由 字符≤200→3 步 | 0.933 | — |
| **s2-uniform 2 步** | **0.790** | **0.077** |

90 条长文本集：

| 配置 | span_accuracy ↑ | cer_punct ↓ |
|---|---:|---:|
| base | 0.788 | 0.105 |
| turbo | 0.775 | 0.090 |
| lightning | 0.788 | 0.066 |
| ref（T 轴重测） | 0.788 | 0.066 |
| s3-b | 0.770 | 0.080 |

## 3. 人工审计字形口径（30 条集，金标准）

base / ref / s3-b 的真实字形错误各 3 span（zh_192 笔画、zh_139 滑雅、en_139 Comdeic/Comdelic），
**审计 span_accuracy 均为 102/105 = 0.971**。

- 30 条集 v2 中 ref 与 s3-b 的 2 span 差（en_190 text0、en_139 text1）经金标准判定
  **模型渲染均正确**，差值来自 s3-b 侧的 OCR 误读（小字行读成 "zz o y"、冠词漏读）。
  即 **3 步在 30 条集上真实质量与 4 步持平**，v2 自动口径的 −0.019 是 OCR 噪声。
- 90 条集 ref→s3-b 净 −7 span，双向翻转 37 处（McNemar p≈0.32，span 级不显著）；
  字符级 cer_punct +1.5pp（显著）。**语言归属未定论**：按 prompt 语言拆分，
  英文侧净 −11 span（cer_punct +0.0197，显著，未人工审计）、中文侧净 −1（+0.0048，不显著）、
  layout 净 +5。zh_177/zh_183/zh_25 是目视确认的真错样本，但不足以支撑"长中文是失效边界"；
  旧稿该归因已勘误（T_AXIS_REPORT §11）。90 条集未全量人工审计，净差值作指示性结论。

## 4. 复现

```bash
python harness/score_text_v2.py --runs results/quality_3090/text30/base ... \
    --out results/text_scoring/v2 --gold results/text_scoring/audit/audit_gold.jsonl
# 回归要求：gold regression agree=314 disagree=0
```

任何评分器改动必须先通过该回归；新增人工判定追加到 `audit_gold.jsonl`。