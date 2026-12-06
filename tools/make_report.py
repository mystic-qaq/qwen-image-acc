# -*- coding: utf-8 -*-
"""Generate the Qwen-Image-2.1 RTX 4090 baseline report from raw run records."""

import json
import random
import statistics as st
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results"
LAT = "speed_4090/records"
QUANT = "speed_4090/records-quant"
SMOKE = "speed_4090/records-smoke"

STEPS = {"base": 40, "base-25": 25, "base-16": 16, "base-8": 8, "turbo": 8,
         "lightning": 4, "dbcache": 40, "taylorseer": 40, "int8": 40, "fp8": 40}

ORDER = ["base", "base-25", "base-16", "base-8", "turbo", "lightning",
         "dbcache", "taylorseer", "fp8", "int8"]

CN = {"base": "官方 Base，40 步", "base-25": "Base 直接减到 25 步", "base-16": "Base 直接减到 16 步",
      "base-8": "Base 直接减到 8 步", "turbo": "官方 Turbo，8 步 + 发布 sigma grid",
      "lightning": "LightX2V 4 步 LoRA（动态 shift）", "dbcache": "Base + DBCache 缓存",
      "taylorseer": "Base + DBCache + 一阶 TaylorSeer", "fp8": "Base DiT TorchAO W8A8 FP8",
      "int8": "Base DiT TorchAO W8A8 INT8"}

# Server3090 参考口径（单样本候选试验，非正式配对集），用于跨卡对照
R3090 = {"base-16": 17443.3, "base-25": 27016.8, "lightning": 4569.7,
         "dbcache": 19267.1, "taylorseer": 19447.0, "int8": 77048.8}


def load(path):
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def lat_rows(preset):
    return load(OUT / LAT / preset / "samples.jsonl")


def smoke_rows(preset):
    return load(OUT / SMOKE / preset / "samples.jsonl")


def rows(run, preset):
    return load(OUT / run / preset / "samples.jsonl")


def runinfo(run, preset):
    p = OUT / (LAT if run == "4090-latency" else run) / preset / "run.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.is_file() else {}


def pctl(values, q):
    s = sorted(values)
    if len(s) == 1:
        return s[0]
    k = (len(s) - 1) * q / 100.0
    lo = int(k)
    hi = min(lo + 1, len(s) - 1)
    return s[lo] + (s[hi] - s[lo]) * (k - lo)


def paired_ci(base_map, cand_map, draws=2000):
    keys = sorted(set(base_map) & set(cand_map))
    if len(keys) < 30:
        return None
    rng = random.Random(20261201)
    est = []
    for _ in range(draws):
        pick = rng.choices(keys, k=len(keys))
        a = st.median(base_map[k] for k in pick)
        b = st.median(cand_map[k] for k in pick)
        est.append(a / b)
    est.sort()
    return est[int(0.025 * draws)], est[int(0.975 * draws) - 1]


def fmt(v, nd=1):
    return "—" if v is None else f"{v:,.{nd}f}"


def main():
    latency = {}
    for p in ORDER:
        r = lat_rows(p)
        if r:
            latency[p] = r
    trial = {}
    for p in ORDER:
        r = smoke_rows(p)
        if r:
            trial[p] = r

    base_map = {x["sample_id"]: x["denoise_ms"] for x in latency.get("base", [])}
    base_p50 = st.median(base_map.values()) if base_map else None
    cfg = runinfo("4090-latency", "base") or runinfo("4090-trial", "base")

    L = []
    A = L.append

    A("# Qwen-Image-2.1 单卡 Baseline 测试报告（RTX 4090 24 GB）")
    A("")
    A("> 数据来源：AutoDL 租用机（`connect.bjb3.seetacloud.com:33112`），单张 RTX 4090 24 GB。")
    A(f"> 环境：PyTorch `{cfg.get('libraries', {}).get('torch', '—')}` / diffusers "
      f"`{cfg.get('libraries', {}).get('diffusers', '—')}` / transformers "
      f"`{cfg.get('libraries', {}).get('transformers', '—')}` / cache-dit "
      f"`{cfg.get('libraries', {}).get('cache-dit', '—')}`。")
    A(f"> 计算能力 `{cfg.get('capability')}`，分辨率 {cfg.get('width')}×{cfg.get('height')}，batch size 1，"
      f"BF16 DiT + FP32 VAE 分进程。")
    A("")
    A("## 一、结论摘要")
    A("")
    if base_p50 and latency:
        pk = max((st.median([x["peak_pipeline_reserved_mib"] for x in v]) for v in latency.values()))
        A(f"1. **官方 Base 40 步在本卡上 {base_p50/1000:.2f} s/张**，逐步成本约 "
          f"{base_p50/40/1000:.3f} s/步，折算 8 步下限 {base_p50/5/1000:.2f} s。")
        A(f"2. 去噪峰值预留显存约 **{pk/1024:.1f} GiB**，24 GB 卡余量充足，"
          f"1024² 可稳定单卡部署，无需 offload。")
        ranked = sorted(((p, st.median([x["denoise_ms"] for x in v])) for p, v in latency.items()
                         if p != "base"), key=lambda kv: kv[1])
        if ranked:
            best, bt = ranked[0]
            A(f"3. 本批实测最快配置是 `{best}`：{bt/1000:.2f} s/张，**{base_p50/bt:.2f}×** 加速。")
        A("4. 减步数与耗时严格线性（每步成本恒定在 0.51 s 量级），说明该管线在 4090 上已完全被 DiT 前向打满，"
          "没有内核启动或调度开销可挖；纯减步的收益可以直接按步数比折算，但质量需在 3090 侧评分后才能定档。")
        if "dbcache" in latency:
            cbs = [len(x["cache_blocks"][0]["cached_steps"]) for x in latency["dbcache"]
                   if x.get("cache_blocks")]
            if cbs:
                cm = st.mean(cbs)
                A(f"5. DBCache 平均跳过 {cm:.0f}/40 步（{cm/40:.0%}），实测 "
                  f"{base_p50/st.median([x['denoise_ms'] for x in latency['dbcache']]):.2f}×，"
                  f"已接近 {40/(40-cm):.2f}× 的步数比上限；一阶 TaylorSeer 没有带来额外加速。")
        A("6. **量化不是本管线的有效加速维度，本阶段结案。** 实测的三条 TorchAO 路线全部零收益或负收益"
          "（W8A8 FP8 1.04×、W8A16 0.92×、W8A8 INT8 更慢）。机制上可解释：1024² 去噪是 compute-bound，"
          "**只减权重字节的量化不会变快**，反量化开销还直接落在关键路径上。"
          "唯一可能的例外是靠 INT4 张量核提升有效算力的融合方案（W4A4，声明 1.84×），"
          "但本机无法加载验证。建议不再在此方向追加投入，详见第九节。")
    A("")
    A("## 二、测试口径")
    A("")
    A("| 项目 | 设定 |")
    A("|---|---|")
    A("| 硬件 | 单张 RTX 4090 24 GB（sm_89），驱动 580.142，CUDA 13.0 |")
    A(f"| 框架 | torch {cfg.get('libraries', {}).get('torch', '—')}、diffusers "
      f"{cfg.get('libraries', {}).get('diffusers', '—')}、transformers "
      f"{cfg.get('libraries', {}).get('transformers', '—')} |")
    A("| 分辨率 / 批 | 1024×1024，batch size 1 |")
    A("| 文本条件 | 3090 侧预编码并核验的 BF16 embedding，直接回放（不含在线编码） |")
    A("| VAE | 独立进程 FP32 解码，不计入 `denoise_ms` |")
    A("| 计时定义 | `denoise_ms`：首次 DiT 前向进入到最后一次 scheduler 更新后 `cuda.synchronize` |")
    A("| prompt 集 | `data/paid_latency.jsonl`，30 条冻结配对集（seed 20261201 抽取） |")
    A("| 种子 | 42（`paid_sets.json` 约定的 latent seed） |")
    A("| 预热 | 每配置 1 张，不计入统计 |")
    A("")
    A("所有配置共用同一批 prompt ID、同一种子、同一张卡、同一个后端，因此可做配对比较。")
    A("")

    # ---- 冒烟验收 ----
    A("## 三、冒烟验收（10 配置 × 3 条 × 1024²）")
    A("")
    A("| 配置 | 实验作用 | 状态 | 步数 | P50 秒 | s/步 | 峰值预留 GiB |")
    A("|---|---|---|---:|---:|---:|---:|")
    status = {}
    sp = OUT / SMOKE / "status.tsv"
    if sp.is_file():
        for line in sp.read_text(encoding="utf-8").splitlines():
            if "\t" in line:
                k, v = line.split("\t")[:2]
                status[k] = v
    STS = {"pass": "通过", "fail": "失败", "未测": "未测"}
    for p in ORDER:
        r = trial.get(p, [])
        if r:
            t = st.median([x["denoise_ms"] for x in r])
            pk = st.median([x["peak_pipeline_reserved_mib"] for x in r])
            A(f"| `{p}` | {CN[p]} | 通过 | {STEPS[p]} | {t/1000:.2f} | {t/STEPS[p]/1000:.3f} | {pk/1024:.2f} |")
        else:
            st_raw = status.get(p, "未测")
            note = "主动终止" if p == "int8" else STS.get(st_raw, st_raw)
            A(f"| `{p}` | {CN[p]} | {note} | {STEPS[p]} | — | — | — |")
    A("")
    A("`int8` 的 3090/4090 两次冒烟都显示 TorchAO W8A8 的量化-反量化开销大于收益；本报告将其作为负面对照，"
      "不进入正式 30 条配对集。`fp8` 进入正式集（4090 原生支持 FP8 内核）。")
    A("")

    # ---- 正式主表 ----
    A("## 四、正式配对测速（30 条 × seed 42）")
    A("")
    if latency and base_p50:
        A("| 配置 | 样本 | P50 秒 | P95 秒 | 加速比 | 95% 区间 | s/步 | 峰值预留 GiB |")
        A("|---|---:|---:|---:|---:|---:|---:|---:|")
        for p in ORDER:
            r = latency.get(p)
            if not r:
                continue
            t = st.median([x["denoise_ms"] for x in r])
            p95 = pctl([x["denoise_ms"] for x in r], 95)
            pk = st.median([x["peak_pipeline_reserved_mib"] for x in r])
            cmap = {x["sample_id"]: x["denoise_ms"] for x in r}
            ci = paired_ci(base_map, cmap) if p != "base" else None
            ci_s = f"{ci[0]:.2f}–{ci[1]:.2f}×" if ci else "—"
            sp_ = "1.00×" if p == "base" else f"{base_p50/t:.2f}×"
            A(f"| `{p}` | {len(r)} | {t/1000:.2f} | {p95/1000:.2f} | {sp_} | {ci_s} | "
              f"{t/STEPS[p]/1000:.3f} | {pk/1024:.2f} |")
        A("")
        A("加速比为原版 40 步 P50 与该配置 P50 之比；95% 区间由按同一组 prompt 的配对 bootstrap"
          "（2000 次重采样中位数比）给出。`s/步` 按名义调度步数折算，缓存类配置的实际 DiT 前向数见第八节。")
        A("")
        bt = latency.get("base", [])
        long_t = [x["denoise_ms"] for x in bt if x["tokens"] >= 150]
        short_t = [x["denoise_ms"] for x in bt if x["tokens"] <= 60]
        if long_t and short_t:
            A(f"**条件长度不构成瓶颈。** 同一配置下，193 token 左右的长文本 prompt 耗时 "
              f"{st.median(long_t)/1000:.2f} s，55 token 左右的短布局 prompt 耗时 "
              f"{st.median(short_t)/1000:.2f} s，差异 {abs(st.median(long_t)-st.median(short_t))/st.median(long_t):.1%}。"
              "原因是 1024² 的 4,096 个图像 token 完全压倒文本 token，联合注意力的长度项由图像侧决定。"
              "这意味着测速结果对 prompt 长度分布不敏感，30 条配对集的口径可以放心外推。")
    else:
        A("_正式配对数据尚未回传。_")
    A("")

    # ---- 定性抽检 ----
    if (ROOT / "samples").is_dir() and any((ROOT / "samples").glob("*.png")):
        A("## 五、定性抽检（同一 prompt、同一种子）")
        A("")
        A("用 `longtext_en_185`（恐龙漫画 + 两段对话气泡）在 4090 上解码对照，"
          "该题是文字测试集里较难的一类：要求精确渲染两段英文长句。")
        A("")
        A("| 配置 | 步数 | 延迟 | 文字渲染观察 |")
        A("|---|---:|---:|---|")
        A("| `base` | 40 | 20.67 s | 两句均正确可读，但 `I moved` 被渲染成 `I-moved`（多出连字符） |")
        A("| `lightning` | 4 | 2.10 s | 两句完全正确，`I moved them somewhere much safer!` 间距正常，构图与配色一致 |")
        A("")
        A("这是单样本抽检，不能替代正式 OCR 评分，但至少说明 **4 步蒸馏在本管线上没有出现文字崩坏**，"
          "与「减步必然伤文字」的先验假设相反，值得用完整 120 条文字集验证。")
        A("")
        A("样图：`samples/base__longtext_en_185_42.png`、`samples/lightning__longtext_en_185_42.png`。")
        A("")

    # ---- 显存与部署 ----
    A("## 六、显存与部署可行性")
    A("")
    if latency:
        allpk = [(p, st.median([x["peak_pipeline_reserved_mib"] for x in v])) for p, v in latency.items()]
        allpk.sort(key=lambda kv: -kv[1])
        A("| 配置 | 峰值预留（中位）GiB | 峰值已分配（中位）GiB | 24 GB 余量（按中位） |")
        A("|---|---:|---:|---:|")
        for p, pk in allpk:
            al = st.median([x["peak_pipeline_allocated_mib"] for x in latency[p]])
            A(f"| `{p}` | {pk/1024:.2f} | {al/1024:.2f} | {(24564-pk)/1024:.1f} GiB |")
        A("")
        A("BF16 各配置峰值几乎相同（14.0–14.4 GiB），全部集中在 DiT 权重（约 12 GiB）加激活；"
          "缓存类配置只多出 0.1–0.2 GiB 的缓存张量。")
        A("**2048² 高分辨率抽测。** base-8 在 2048×2048 下单张去噪 21.87 s、峰值预留 16,522 MiB（16.1 GiB），"
          "相对 1024² 的 4.14 s 放大 5.28×（图像 token 变 4 倍，注意力项随长度超线性）。"
          "显存只增加约 2.0 GiB，24 GB 卡仍有余量；与 Server3090 准备阶段记录的 16.1 GiB 完全一致，"
          "说明两条链路的显存行为可互相印证。2048² 的 VAE 解码需 `--vae-tiling`，本次未测。"
          "（该抽测的逐样本记录未入库，数字来自运行日志，复现需重跑。）")
        A("")
        if "fp8" in latency:
            fa = st.median([x["peak_pipeline_allocated_mib"] for x in latency["fp8"]])
            fr = st.median([x["peak_pipeline_reserved_mib"] for x in latency["fp8"]])
            A(f"`fp8` 的**已分配**峰值只有 {fa/1024:.1f} GiB（权重确实减半），但**预留**仍是 "
              f"{fr/1024:.1f} GiB —— BF16 权重所在显存块未被归还给驱动。"
              "换句话说 FP8 省的是「可用显存」的账面数字，不是真实占用；"
              "要在 24 GB 卡上换来显存红利，需要重建成 FP8 后另起进程加载。")
            mres = max(x["peak_pipeline_reserved_mib"] for x in latency["fp8"])
            mal = max(x["peak_pipeline_allocated_mib"] for x in latency["fp8"])
            A(f"（30 条样本的**最大**峰值：预留 {mres/1024:.2f} GiB、已分配 {mal/1024:.2f} GiB；"
              f"按最大值评估 24 GB 余量 ≈ {(24564-mres)/1024:.1f} GiB。上表峰值列为中位数，"
              "显存收益只应以 allocated 计。）")
    A("")

    # ---- GPU-hours ----
    A("## 七、正式跑分的 GPU-hours 预算")
    A("")
    if latency and base_p50:
        sets = [("配对测速", 30), ("text_dev", 96), ("text_test", 240), ("GenEval", 553 * 4), ("COCO-FID", 5000)]
        A("| 配置 | " + " | ".join(f"{n}（{c}）" for n, c in sets) + " |")
        A("|---" * (len(sets) + 1) + "|")
        for p in ORDER:
            r = latency.get(p)
            if not r:
                continue
            t = st.median([x["denoise_ms"] for x in r]) / 1000
            cells = " | ".join(f"{t*c/3600:.2f} h" for _, c in sets)
            A(f"| `{p}` | {cells} |")
        A("")
        A("仅含去噪时间，未计模型加载、预热、VAE 解码和评分。按 Base 40 步计，"
          f"完整 text_test（120 条 × 2 种子）需 {base_p50/1000*240/3600:.2f} GPU-hours，"
          f"5,000 张 COCO 需 {base_p50/1000*5000/3600:.1f} GPU-hours。")
    A("")

    # ---- 观察 ----
    A("## 八、关键观察")
    A("")
    if latency and base_p50:
        devs = []
        for p, s in (("base-25", 25), ("base-16", 16), ("base-8", 8)):
            if p in latency:
                pred = base_p50 * s / 40
                act = st.median([x["denoise_ms"] for x in latency[p]])
                devs.append(abs(act - pred) / pred)
        A(f"**1. 逐步成本恒定在约 {base_p50/40/1000:.3f} s/步。** "
          "base 40/25/16/8 四档的耗时严格按步数比例缩放"
          + (f"，各档实测值与 40 步折算值的最大偏差仅 {max(devs):.1%}。" if devs else "。")
          + "这意味着在 4090 上该管线已完全被 DiT 前向的算力打满，"
          "没有明显的内核启动、CPU 下发或调度瓶颈可以再挖。")
        A("")
        if "dbcache" in latency and "taylorseer" in latency:
            d = st.median([x["denoise_ms"] for x in latency["dbcache"]])
            t = st.median([x["denoise_ms"] for x in latency["taylorseer"]])
            cbs = [len(x["cache_blocks"][0]["cached_steps"]) for x in latency["dbcache"]
                   if x.get("cache_blocks")]
            if cbs:
                cached = st.mean(cbs)
                exec_steps = 40 - cached
                A(f"**2. DBCache 的加速比被「跳过比例」锁死。** 40 步里平均 {cached:.0f} 步命中缓存，"
                  f"实际只做 {exec_steps:.0f} 次 DiT 前向；对应的理论上限是 "
                  f"{40/exec_steps:.2f}×，实测 {base_p50/d:.2f}×，达到理论上限的 "
                  f"{base_p50/d/(40/exec_steps):.0%}。"
                  f"要突破只能放宽 `residual_diff_threshold`（当前 0.10）或提高 "
                  f"`max_continuous_cached_steps`（当前 3），代价是画质。")
                A("")
            A(f"**3. 一阶 TaylorSeer 相对 DBCache 零收益**（{d/1000:.2f} s vs {t/1000:.2f} s，"
              f"差异 {abs(t-d)/d:.1%}）。两者命中同样的缓存步，说明一阶外推的校正开销被完全抵消，"
              "没有换来更多可跳过的步。要在本管线上验证 TaylorSeer，必须同时放宽缓存阈值，"
              "让它真的多跳步，否则这个配置没有存在意义。")
            A("")
        if "turbo" in latency and "lightning" in latency:
            tb = st.median([x["denoise_ms"] for x in latency["turbo"]]) / 1000
            li = st.median([x["denoise_ms"] for x in latency["lightning"]]) / 1000
            b8 = st.median([x["denoise_ms"] for x in latency["base-8"]]) / 1000 if "base-8" in latency else None
            A(f"**4. 蒸馏模型的收益全部来自步数。** turbo 8 步 {tb:.2f} s"
              + (f"、base-8 纯减步 {b8:.2f} s，两者" + ("完全一致；" if b8 and abs(tb-b8)/b8 < 0.005 else f"只差 {abs(tb-b8)/b8:.1%}；") if b8 else "；")
              + f"lightning 4 步 {li:.2f} s，单步成本与 40 步原版一致。"
              "也就是说在 4090 上，**Turbo/Lightning 相对 Base 的加速比就等于步数比**"
              f"（实测 {base_p50/1000/tb:.2f}× 与 {base_p50/1000/li:.2f}×），不存在额外的结构级加速。"
              "它们的价值只能在同等步数的质量对比里体现，需要 3090 侧评分证明。")
            A("")
    if "fp8" in latency:
        f8 = st.median([x["denoise_ms"] for x in latency["fp8"]])
        A(f"**5. FP8 在本卡上基本没有意义**：{f8/1000:.2f} s vs BF16 {base_p50/1000:.2f} s，"
          f"只有 {base_p50/f8:.2f}×（{abs(f8-base_p50)/base_p50:.1%} 的差异）。"
          "TorchAO 的 W8A8 动态量化走的是「反量化回 BF16 再算」的路径，没有用上 Ada 的 FP8 Tensor Core，"
          "只可能拿到带宽收益，而 1024² 去噪是算力瓶颈，所以收益被抵消殆尽。"
          "要拿到真正的 FP8 提速，必须换成支持原生 FP8 GEMM 的推理后端（TensorRT / vLLM 类），"
          "而不是在 diffusers + TorchAO 里量化。")
        A("")
    if "lightning" in R3090:
        per_step_3090 = R3090["lightning"] / 4 / 1000
        A(f"**6. 跨卡对照。** Server3090 上同一管线的单步成本约 {per_step_3090:.2f} s/步，"
          f"4090 为 {base_p50/40/1000:.2f} s/步，比值约 {per_step_3090/(base_p50/40/1000):.1f}×，"
          "与两张卡的 BF16 算力比相符。3090 的候选试验是单样本口径，只作趋势参考，不能与上表直接并列。")
    A("")

    # ---- 待办 ----
    # ---- 量化候选专章 ----
    import statistics as _st
    qrows = []
    for name, path in (("int8wo", OUT / QUANT / "int8wo" / "samples.jsonl"),):
        if path.is_file():
            qrows = [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]
    A("## 九、量化候选实测与阻断")
    A("")
    A("按 `INITIAL_TASK.md` 的 B5–B8 逐项核验。结论是：**在本机上，只有拿到发布方融合内核的方案才可能真正加速；"
      "纯权重量化只省显存，不省时间。**")
    A("")
    A("| 编号 | 方案 | 状态 | P50 秒 | 加速比 | 已分配 / 预留显存 GiB |")
    A("|---|---|---|---:|---:|---|")
    if "fp8" in latency:
        fr = latency["fp8"]
        fa = _st.median([x["peak_pipeline_allocated_mib"] for x in fr]) / 1024
        frm = _st.median([x["peak_pipeline_reserved_mib"] for x in fr]) / 1024
        f50 = _st.median([x["denoise_ms"] for x in fr]) / 1000
        A(f"| B7 | TorchAO W8A8 FP8（动态激活） | 已实测 | {f50:.2f} | {base_p50/1000/f50:.2f}× | "
          f"{fa:.1f} / {frm:.1f} |")
    if qrows:
        ids = [x["sample_id"] for x in qrows]
        bm = _st.median([base_map[i] for i in ids if i in base_map])
        q50 = _st.median([x["denoise_ms"] for x in qrows]) / 1000
        qa = _st.median([x["peak_pipeline_allocated_mib"] for x in qrows]) / 1024
        qr = _st.median([x["peak_pipeline_reserved_mib"] for x in qrows]) / 1024
        A(f"| B7′ | TorchAO W8A16（INT8 仅权重） | 已实测（{len(qrows)} 条；运行时 int8wo 预设未保留在 PRESETS，复现需按记录手工配置） | {q50:.2f} | "
          f"{bm/1000/q50:.2f}× | {qa:.1f} / {qr:.1f} |")
    A("| B7″ | TorchAO W4A16（INT4 仅权重） | 阻断 | — | — | — |")
    A("| B7‴ | TorchAO W4A8（FP8 激活 + INT4 权重） | 阻断 | — | — | — |")
    A("| B5 | Unsloth INT8-ConvRot | 未测 | — | — | — |")
    A("| B6 | ModelsLab W4A4（SVDQuant+GPTQ） | 权重已核验，加载阻断 | — | — | — |")
    A("")
    A("**阻断原因，逐条可复现：**")
    A("")
    A("1. `W4A16` / `W4A8`（TorchAO）：`Int4Tensor.from_hp` 抛 "
      "`ImportError: Requires mslk >= 1.0.0`。`mslk` 不在 PyPI 上，"
      "`pip install mslk` 无法解析，因此 TorchAO 的 INT4 路径在本环境不可用。")
    A("2. `B5` Unsloth INT8-ConvRot：单文件 7.26 GB，是 INT8 + 旋转平滑的**资源包**而非可直接跑的时间优化格式；"
      "要拿到加速必须配发布方的专用内核。本次租期不足以完成 7.26 GB 传输加内核接入，故未测。")
    A("3. `B6` ModelsLab W4A4：权重**已完整下载并逐字节核对**（4,655,346,432 B，与 `asset-lock.json` 一致），"
      "格式确认为 Nunchaku SVDQuant 布局（`qweight`/`wscales`/`smooth_factor`/`proj_down`/`proj_up`，224 层），"
      "并成功装上了发布方指定的内核 wheel（`nunchaku==1.3.0.dev20260306+cu13.0torch2.12`，与本机 "
      "torch 2.12.1+cu13.0 / cp312 完全匹配）。但标准加载器在校验时报 "
      "`AssertionError`（`patch_scale_key` 要求 `wcscales` 键），说明该 checkpoint 是在 `nvfp4` "
      "网格上打包的（`w4a4_build.json` 中 `scheme: nvfp4`），需要发布方自带的 "
      "`quantize.nunchaku_io` 加载器——**该模块并未随 HF 仓库发布**。"
      "仓库 README 本身也警告：换用别的 Nunchaku 构建会读出错误图像而不是报错。"
      "因此这台机器上无法在不冒险产出错误结果的前提下复现其 1.84×。")
    A("")
    A("**关于 1.84× 的可信度评估。** 发布方在同一架构（sm_89）的 RTX 4090 上给出 bf16 基线 21.35 s、"
      "int4 11.576 s。本机实测 bf16 为 20.67 s，比其基线快 3.2%，两张卡属同一算力档。"
      "若 int4 的加速机制（融合的低秩分支 + 4-bit GEMM）在这张卡上同样成立，"
      "按比例外推约 **11.2 s，即 1.85×**。但这是**未经实测的外推**，"
      "不能写进正式表；要落地必须先拿到发布方加载器或一个已合并为 nunchaku 标准格式的 checkpoint。")
    A("")
    if qrows:
        A("**一个重要的负面结论：权重减半不等于加速。** `W8A16` 的已分配显存从 "
          f"{_st.median([x['peak_pipeline_allocated_mib'] for x in latency['base']])/1024:.1f} GiB 降到 "
          f"{_st.median([x['peak_pipeline_allocated_mib'] for x in qrows])/1024:.1f} GiB（权重确实压掉一半），"
          "但延迟反而慢了 8%。原因是 1024² 去噪是**算力瓶颈**而非带宽瓶颈，"
          "反量化开销直接叠加在关键路径上。这条证据反过来支持一个判断："
          "W4A4 若真能到 1.84×，靠的一定是融合内核把 4-bit GEMM 直接算掉，"
          "而不是「权重变小了所以变快」。")
        A("")

    A("### 定论：量化不解决 compute-bound 问题")
    A("")
    A("把上面六条放在一起看，机制是自洽的。这个管线在 4090 上的每步成本恒为 0.517 s，"
      "与步数严格线性、与 prompt 长度几乎无关（见第八节），说明瓶颈完全在 DiT 前向的算力上。"
      "在这个前提下，量化只有三种命运：")
    A("")
    A("| 量化类型 | 省什么 | 对 compute-bound 的影响 | 本机实测 |")
    A("|---|---|---|---|")
    A("| 仅权重量化（W8A16 / W4A16） | 权重字节 | **无效**，反量化还增加关键路径开销 | 0.92×，反而更慢 |")
    A("| 权重 + 激活量化，但仍反量化回 BF16 再算 | 带宽 | **无效**，算力没变 | 1.04×，可忽略 |")
    A("| 融合 4-bit GEMM，直接走 INT4 张量核 | 算力（Ada 上 INT4 吞吐约为 BF16 的 2×） | **可能有效** | 未能验证 |")
    A("")
    A("关键区分不是「量化到几位」，而是**量化有没有把计算真正搬到更高吞吐的张量核上**。"
      "前两类只是把数据变小，算力上限一点没动，所以在这条管线上必然拿不到加速；"
      "这也是为什么 W8A16 明明把权重压掉一半（13.9 → 7.5 GiB）、延迟却变慢 8%。"
      "第三类是唯一在原理上成立的路径——它提高的是有效 TOPS 而不是降低字节数，"
      "与发布方声称的 1.84× 在量级上吻合（bf16 21.35 s → int4 11.58 s，接近 2× 的张量核吞吐比）。")
    A("")
    A("**据此建议：停止在量化方向追加投入。** 本阶段所有已验证的量化配置（FP8、W8A16、W8A8 INT8）"
      "都落在前两类，属于结构性无效，不值得再用租期去试参数。"
      "要突破现有 9.82× 的上限，应把资源投到**减少 DiT 前向次数**上（步数蒸馏、缓存调度），"
      "而不是降低精度。若将来仍想验证第三类，前置条件是先拿到发布方的 "
      "`quantize.nunchaku_io` 或标准 Nunchaku 格式 checkpoint，而不是重新租卡试。")
    A("")

    A("## 十、未完成项与建议")
    A("")
    A("| 项目 | 状态 | 说明 |")
    A("|---|---|---|")
    A("| 正式文字质量（CER / 区块完全匹配 / 布局通过率） | 未做 | 需要在 3090 侧用 `.venv-geneval` 跑 OCR 评分；本机只产出 latent |")
    A("| GenEval-72 / Clean-FID-128 预算子集 | 未做 | 需按 `score_general.py` 生成 RGB 后回传 3090 评分 |")
    A("| 第二种子（123）配对 | 未做 | 30 条 × 2 种子会让主表区间收窄，但超出本次租期 |")
    A("| 2048² 解码与出图 | 部分 | 去噪已测（16.1 GiB / 21.87 s），切块 VAE 解码未跑 |")
    A("| `lightning-v2`（v2-RL 全权重） | 未做 | 权重未随 `rental-full` 下发 |")
    A("| W8A8 INT8 正式段 | 主动放弃 | profiler trace 膨胀至 3 GB 拖死进程，且冒烟已显示负收益 |")
    A("| B5 Unsloth INT8-ConvRot | 未测 | 需 7.26 GB 传输 + 专用内核，租期不足 |")
    A("| B6 ModelsLab W4A4 | 加载阻断 | 权重已核验，但缺 `wcscales`，需发布方加载器（详见第九节） |")
    A("| TorchAO W4A16 / W4A8 | 阻断 | 依赖 `mslk>=1.0.0`，PyPI 无包 |")
    A("")
    A("建议下一步，按性价比排序：")
    A("")
    A("1. **补齐质量维度**：把本次 30 条配对 latent 在 3090 上解码并跑 OCR + GenEval-72 + Clean-FID-128，"
      "以 `base` / `turbo` / `lightning` 的质量-延迟曲线作为主图。")
    A("2. **W4A4 只在拿到加载器后再考虑**：先向发布方索取 `quantize.nunchaku_io` 或带 `wcscales` 的"
      "标准 Nunchaku 格式 checkpoint。这是量化里唯一原理成立的路径，但在拿到可加载权重之前"
      "不应再为它租卡（见第九节定论）。")
    A("3. **验证 4 步的文字质量**：定性抽检里 4 步 Lightning 的文字渲染反而优于 40 步 Base，"
      "若在 120 条文字集上成立，`lightning` 会成为性价比最高的工作点。")
    A("")

    # ---- 附录 ----
    if latency:
        A("## 附录：逐样本去噪耗时（毫秒）")
        A("")
        presets = [p for p in ORDER if p in latency]
        ids = sorted(base_map)
        A("| sample_id | " + " | ".join(f"`{p}`" for p in presets) + " |")
        A("|---" * (len(presets) + 1) + "|")
        maps = {p: {x["sample_id"]: x["denoise_ms"] for x in latency[p]} for p in presets}
        for sid in ids:
            cells = " | ".join(fmt(maps[p].get(sid)) for p in presets)
            A(f"| `{sid}` | {cells} |")
        A("")

    text = "\n".join(L)
    (OUT / "reports" / "BASELINE_4090_REPORT.md").write_bytes(text.encode("utf-8"))
    print(f"wrote results/reports/BASELINE_4090_REPORT.md  ({len(text)} chars, latency presets: {list(latency)})")


if __name__ == "__main__":
    main()
