# NOTICE — 第三方许可

本仓库**不包含也不分发任何模型权重**。`harness/asset-lock.json` 只记录上游仓库的 revision
与逐文件 SHA256，用于校验使用者自行下载的权重。

## 模型

| 用途 | 上游 | revision | 许可 |
|---|---|---|---|
| 主基线 DiT / VAE / processor | `Qwen/Qwen-Image-2.1` | `d26bb61231c349cf6b7896fa83353113880e1ba3` | Qwen Research License（**仅限非商业**） |
| Turbo 8 步权重 | `Qwen/Qwen-Image-2.1-Turbo` | `fc13ba1986fcb905854dc8de2f52eee395f49b5b` | 同上 |
| Lightning 4 步 LoRA | `lightx2v/Qwen-Image-2.1-Lightning` | `6b0a1176327c01522a44276c5da67331a025b6fc` | 见上游 |

模型权重的一切权利归上游，本仓库的使用者需自行遵守其许可条款。

## 数据

| 数据集 | 上游 | revision | 说明 |
|---|---|---|---|
| LongText-Bench | `X-Omni/LongText-Bench` | `429e30e9c1e0dea535038ae4238ea6ec42823098` | 文字渲染与排版 |
| GenEval | `djghosh13/geneval` | `af4902f24d3ca90ebbb446dd9891a59e0f82725f` | 语义遵循 |
| COCO val2017 镜像 | `pcuenq/coco-2017-mirror` | `a4cd8b69bd45a35e9a0a9c8692f3a7f4f23321fe` | Clean-FID 参照 |
| HPSv2.1 | `xswu/HPSv2` | — | 美学评分权重 |

`data/*.jsonl` 是从上述数据集抽取的 **prompt 子集**，抽样种子与规则记录在 `data/paid_sets.json`
与 `harness/prepare_paid_sets.py`。各数据集遵循其原始许可；COCO 图像本身不在本仓库内。

## 代码

`harness/`、`tools/` 下的脚本为本项目编写，随仓库提供，未附带特定开源许可。
如需对外开源，请补充 LICENSE 后再公开仓库。
