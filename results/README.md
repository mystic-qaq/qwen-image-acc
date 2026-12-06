# results/ 目录导航

一句话：**这里只放证据，结论在 [`reports/`](reports/)。**
每个子目录对应一类实验或一类证据，名字直接说它是什么，不再用 `taxis2…taxis7` 这种编号。

## 30 秒速查

| 我想找… | 去哪 |
|---|---|
| 各配置的延迟/加速比原始数据 | `speed_4090/records/<preset>/samples.jsonl` |
| 9 个配置的速度汇总表 | `speed_4090/speed-summary.json`、报告 [`reports/BASELINE_4090_REPORT.md`](reports/BASELINE_4090_REPORT.md) |
| 文字 CER / 匹配率的原始打分 | `quality_3090/text30/<preset>/per_image.jsonl`（v1 口径，已作废，仅作历史） |
| 修正后的文字质量（v2 口径） | `text_scoring/v2/<run>/text_metrics/summary.json`，主表 [`reports/TEXT_METRICS_V2.md`](reports/TEXT_METRICS_V2.md) |
| 人工审计的判定与读图证据 | `text_scoring/audit/`（`audit_gold.jsonl` 314 span、`audit-sheets/` 接触表） |
| 3 步 vs 4 步的 30 条配对 | `t_axis/step_confirm30/`（`ref/` 与 `s3-b/`，含 `pareto.png`） |
| 块级缓存负结果 / 阶段敏感度 | `t_axis/budget/`、`t_axis/stage_scan/` |
| 块级漂移热力图 | `t_axis/drift/drift_heatmap.png`（原始 profile 在 `profile-base/`、`profile-lightning/`；文字/背景拆分探针在 `token_drift/`，汇总 `drift_split_summary.md`） |
| 文献对照（dcache/TaylorSeer/Δ-DiT/ta12） | `t_axis/lit_debug8/`（8 题）、`t_axis/lit_confirm30/`（30 条） |
| GenEval / HPS / Clean-FID | `quality_3090/geneval/`、`quality_3090/coco/` |
| T 轴配置的 GenEval | `t_axis/geneval72/` |

## 目录结构

```
results/
├── reports/                 5 份正式报告（结论层，其余都是证据）
│     BASELINE_4090_REPORT.md   速度基线（十章，含量化定论）
│     QUALITY_REPORT.md         质量评测原件（v1 口径，附勘误指针）
│     T_AXIS_REPORT.md          T 轴探索（方法 / 负面结果 / 边界 / 文献对照）
│     TEXT_CER_AUDIT.md         文字 CER 审计（假错从哪来）
│     TEXT_METRICS_V2.md        v2 口径主表（现行质量结论）
│
├── speed_4090/              4090 上的配对测速（一类证据：速度）
│     records/<preset>/         9 配置 × 30 条：samples.jsonl + run.json
│     records-quant/int8wo/     W8A16 的 3 条记录
│     records-smoke/            10 配置 × 3 条冒烟 + status.tsv
│     speed-summary.json        汇总（p50/p95/加速比/CI/显存）
│     gpu-hours.tsv             按配置的 GPU-hours 估算
│     latency_4090.png          延迟图
│
├── quality_3090/            3090 上的质量评测（一类证据：质量）
│     text30/                   9 配置 × 30 图（v1 逐图 OCR 明细，历史口径）
│     text90/                   3 配置 × 90 图（长文本难集）
│     geneval/                  3 配置 × 72 条 official scorer 输出 + hps.json
│     coco/                     3 配置 × 128 条 Clean-FID
│     generations/              3090 生成记录（逐图去噪耗时，算 GPU-hours 用）
│     parity/                   4090 vs 3090 跨卡一致性
│     logs/                     解码/评分日志（运行证据）
│     tables.md summary.json    由 tools/quality_tables.py 生成，勿手改
│     scaffold/                 12/6/4 条评分链路自检（对量级用，不是结论）
│
├── text_scoring/            文字评分链路：v1 勘误 → v2（一类证据：评测方法本身）
│     audit/                    人工审计：314 span 金标准、逐 span 重评分、
│                               27 MB 接触表、10 MB 读图样张、OCR UTF-8 核对
│     v2/                       v2 评分器逐 run 输出：text30/（9 配置）、text90/（3 配置）、
│                               以及 T 轴/文献对照的 19 个 <run>/；共 31 份 summary.json + table.md
│     v2_debug8/                8 题补充实验的 v2 输出（与 30 条集分开，避免同名覆盖）
│
└── t_axis/                  T 轴实验（一类证据：时间步维度）
      step_debug8/               Tier 1 8 题调试集（16 run：ref/s3-*/vcache/taylor-a*）
      step_confirm30/            Tier 1 30 条确认（含 pareto.png、psnr.json）
      stage_scan/                Tier 2 留一阶段敏感度（33 run，含 skip-map）
      budget/                    Tier 2 预算策略对照（bc24/bc32/bc40，28 run）
      grid/                      Tier 1 σ 网格精调（s3-c/d/e、s2-uniform）
      step2_90set/               2 步崩塌点 + 90 条长文本验证
      lit_debug8/ lit_confirm30/ 文献对照（dcache / taylor-seer / Δ-DiT / ta12）
      drift/                    块级漂移 profiling、CSV、热力图、文字/背景拆分探针
      geneval72/                T 轴配置的 GenEval-72 + HPS
```

## 每个 run 目录里有什么

- `<variant>/`：`run.json`（配置快照：preset、sigmas、seed、GPU、库版本、prompt 集 sha256）+ `samples.jsonl`（逐样本 `denoise_ms`、显存、步数）。
- `<variant>-rgb/`：解码后的 `samples.jsonl` + `text_metrics/`（`per_image.jsonl` 逐图 OCR 框与逐 span 编辑数、`summary.json` 汇总），部分带 `hps.json`。
- 图片（PNG）与 latent 不入库：`.gitignore` 排除 `*.safetensors`，解码图只在 `samples/` 保留少量样张。

## 命名约定

| 后缀/词 | 含义 |
|---|---|
| `-rgb` | 已解码 + 已跑 OCR 的同一批样本（`text_metrics/` 在里面） |
| `step_*` | 整步级（Tier 1） |
| `stage_*` / `budget` | 层-时耦合（Tier 2） |
| `lit_*` | 文献方法复现/对照 |
| `s2/s3-*` | 2 步 / 3 步调度变体 |
| `bc<N>-*` | 块级缓存，跳过 N 个 block-forward |
| `ta12` | 文字感知块缓存（idea.md 主打方案） |

**勿手改**：`tables.md`、`summary.json`、`pareto.png`、`drift_*.csv/png`、`drift_split_summary.md`、`v2/**/summary.json`
都是脚本产物；改记录后重跑对应脚本即可。

## 旧路径 → 新路径（给还在用旧笔记的人）

| 旧 | 新 |
|---|---|
| `results/BASELINE_4090_REPORT.md` 等 5 个 md | `results/reports/` |
| `results/records{,-quant,-smoke}/` | `results/speed_4090/` |
| `results/speed-summary.json`、`gpu-hours.tsv`、`latency_4090.png` | `results/speed_4090/` |
| `results/quality/` | `results/quality_3090/` |
| `results/quality-scaffold/` | `results/quality_3090/scaffold/` |
| `results/text_v2/` | `results/text_scoring/v2/` |
| `results/text_v2_debug8/` | `results/text_scoring/v2_debug8/` |
| `results/taxis/audit_*`、`audit-sheets/`、`visual/`、`ocr_truth_check.txt` | `results/text_scoring/audit/` |
| `results/taxis/`（其余 run） | `results/t_axis/step_debug8/` |
| `results/taxis/profile-*`、`drift_*` | `results/t_axis/drift/` |
| `results/taxis30/` | `results/t_axis/step_confirm30/` |
| `results/taxis2/` | `results/t_axis/stage_scan/` |
| `results/taxis3/` | `results/t_axis/budget/` |
| `results/taxis4/` | `results/t_axis/grid/` |
| `results/taxis5/` | `results/t_axis/step2_90set/` |
| `results/taxis6/` | `results/t_axis/lit_debug8/` |
| `results/taxis7/` | `results/t_axis/lit_confirm30/` |
| `results/geneval-t/` | `results/t_axis/geneval72/` |

## 复现（整理后仍然端到端可跑）

```bash
python tools/make_report.py        # 读 speed_4090/records/** → 写 reports/BASELINE_4090_REPORT.md
python tools/quality_tables.py     # 读 quality_3090/** → 写 tables.md + summary.json
python tools/t_axis_tables.py --root results/t_axis/step_confirm30 \
       --variants ref s3-b         # T 轴配对速度-质量表
python harness/score_text_v2.py --runs results/quality_3090/text30/base \
       results/t_axis/step_confirm30/ref-rgb/text_metrics \
       results/t_axis/step_confirm30/s3-b-rgb/text_metrics \
       --out /tmp/v2 --gold results/text_scoring/audit/audit_gold.jsonl   # 期望 agree=314 disagree=0
```

## 体积说明

`results/` 共约 46 MB，其中 **37 MB 是 `text_scoring/audit/` 的人工审计读图素材**
（`audit-sheets/` 27 MB 接触表 + `visual/` 10 MB 样张）。它们只服务于一次性的 CER 审计，
不需要随每次实验更新；如果要给仓库瘦身，这是唯一值得按需删除的目录（删掉不影响任何脚本复现）。
