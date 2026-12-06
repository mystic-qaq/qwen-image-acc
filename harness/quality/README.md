# 质量评测的实际运行脚本（原始条件）

这些是我们在 Server3090 + 4090 上跑 120 条文字 / GenEval-72 / COCO-128 时用的脚本，
保持原样提交，作为**运行条件的证据**，不是通用的开箱即用工具：

- 根目录硬编码为 `/home/xy/image_acc`（组内机器），`.venv` / `.venv-geneval` 也是当时的路径；
- 换机器时改每个脚本开头的 `cd` 与解释器路径即可，逻辑不用动；
- 评分逻辑本身在 `harness/`（`evaluate_text.py`、`score_general.py`、`run_geneval.py`），
  这里只是批处理调度。

| 脚本 | 作用 |
|---|---|
| `decode-all.sh` | 9 个配置 × 30 条集的 latent → RGB（FP32 VAE，逐配置一个进程） |
| `ocr-score.sh` | 9 个配置 × 30 图的 CER / 区块匹配 / 布局（等 decode 完成再打分） |
| `gen-worker.sh` | 3090 上的生成 worker：按队列跑 text90 / geneval / coco，可绑不同 GPU |
| `score-worker.sh` | 3090 上的评分 worker：解码 → OCR / HPS / GenEval / Clean-FID，带完成标记可重入 |
| `parity.sh`、`parity-rgb.sh` | 跨卡核验：同 prompt/seed 在 3090 上重跑 base 并解码 |
| `parity-compare.py` | 最初的跨卡对比（只比 latent）；通用版见 `tools/parity_compare.py` |
| `setup_geneval.sh` | 建 GenEval 官方 scorer 的独立环境（torch 2.0.1+cu118 + mmcv/mmdet） |
| `setup_coco.py` | 校验并解包 COCO val2017（用于 Clean-FID 参考集） |

复现步骤见 `results/quality_3090/README.md`；结论见 `results/reports/QUALITY_REPORT.md`。
