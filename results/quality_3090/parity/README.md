# 跨卡一致性核验（4090 vs 3090）

`parity.json` 是 `tools/parity_compare.py` 的原始输出，可以自己重跑：

```bash
python tools/parity_compare.py \
  --a runs/4090/base --b runs/3090/base \
  --rgb-a runs/4090/base-rgb --rgb-b runs/3090/base-rgb \
  --output results/quality_3090/parity/parity.json
```

## 这次比较的两侧

| | A | B |
|---|---|---|
| 卡 | RTX 4090（sm_89） | RTX 3090（sm_86） |
| 配置 | `base`，40 步，BF16 DiT | 同 |
| seed | 42 | 同 |
| prompt 条件 | `embeddings/base/<sha256>.safetensors`（同一份） | 同 |
| 解码 | FP32 VAE，独立进程 | 同 |

3 个样本（`longtext_en_185`、`longtext_zh_185`、`layout_test_021`）覆盖了英文长文本、中文长文本
与布局类 prompt。两侧的运行目录名不同，是因为我们在两张卡上用的是不同的输出根目录；
`--a/--b` 指向含 `latents/` 的 run 目录即可。

## 结果怎么读

- **latent cosine 0.993–0.998**：结构一致。相对 L2 6–12%，MSE 0.006–0.020（latent 尺度下）。
- **RGB PSNR 19.6–25.2 dB、相关 0.95–0.98、平均像素差 2–6/255**：肉眼看是同一张图，
  细节有别。长文本样本差异更大，因为字形依赖高频细节，对浮点非确定性更敏感。
- **不要期待逐位一致**：40 步去噪在两种 SM 架构上累积的浮点差异就是这个量级。

## 为什么这条结论重要

质量评测的图全部在 3090 上生成、速度全部在 4090 上测，属于跨卡分工。
本文件的作用是证明这个分工下的**质量比较仍然同卡内自洽**（所有配置都在 3090 上生成），
同时明确：**4090 的 latent 与 3090 的 latent 不能混在一起做像素级对比**。
