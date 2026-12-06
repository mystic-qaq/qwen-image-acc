"""Regenerate the quality tables from the per-image records.

Everything under ``results/quality_3090/`` comes from raw scorer output:
``summary.json`` per preset (produced by ``evaluate_text.py``), ``geneval.jsonl``
(official GenEval scorer), ``hps.json`` and ``fid.json``. This script re-reads
those files and emits ``tables.md`` plus a machine-readable ``summary.json``
so that no number in the report is hand-copied.

Usage:
    python tools/quality_tables.py
"""

import collections
import json
import pathlib
import statistics as st

ROOT = pathlib.Path(__file__).resolve().parent.parent
Q = ROOT / "results" / "quality_3090"

TEXT30_ORDER = ["base", "base-25", "base-16", "base-8", "turbo", "lightning",
                "dbcache", "taylorseer", "fp8"]
TEXT90_ORDER = ["base", "turbo", "lightning"]
GENEVAL_BUCKETS = ["single_object", "two_object", "colors", "color_attr", "counting", "position"]


def jload(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def text_summary(path):
    data = jload(path)
    allr = data["all"]
    langs = data.get("languages", {})
    return {
        "images": allr["images"],
        "target_spans": allr["target_spans"],
        "characters": allr["characters"],
        "cer": allr["cer"],
        "exact_span_rate": allr["exact_span_rate"],
        "missing_span_rate": allr["missing_span_rate"],
        "layout_relation_pass_rate": allr["layout_relation_pass_rate"],
        "text_layout_joint_pass_rate": allr["text_layout_joint_pass_rate"],
        "cer_zh": langs.get("zh", {}).get("cer"),
        "cer_en": langs.get("en", {}).get("cer"),
        "spans_zh": langs.get("zh", {}).get("target_spans"),
        "spans_en": langs.get("en", {}).get("target_spans"),
    }


def geneval_summary(path):
    rows = [json.loads(l) for l in path.read_text(encoding="utf-8-sig").splitlines() if l.strip()]
    tags = collections.Counter(r["tag"] for r in rows)
    ok = collections.Counter(r["tag"] for r in rows if r["correct"])
    return {
        "images": len(rows),
        "correct": sum(1 for r in rows if r["correct"]),
        "accuracy": sum(1 for r in rows if r["correct"]) / len(rows),
        "per_bucket": {t: {"correct": ok.get(t, 0), "total": tags[t]} for t in GENEVAL_BUCKETS if t in tags},
    }


def gen_cost(path):
    if not path.is_file():
        return None
    rows = [json.loads(l) for l in path.read_text(encoding="utf-8-sig").splitlines() if l.strip()]
    denoise = [r["denoise_ms"] for r in rows if r.get("denoise_ms")]
    return {
        "images": len(rows),
        "scheduler_steps": rows[0].get("scheduler_steps"),
        "denoise_ms_median": st.median(denoise),
        "denoise_ms_min": min(denoise),
        "denoise_ms_max": max(denoise),
        "tokens_median": st.median([r.get("tokens", 0) for r in rows]),
    }


def fmt(x, nd=3):
    return "—" if x is None else f"{x:.{nd}f}"


def main():
    summary = {}

    # ---- text: 30-prompt latency set (generated on 4090) ----
    text30 = {}
    for p in TEXT30_ORDER:
        f = Q / "text30" / p / "summary.json"
        if f.is_file():
            text30[p] = text_summary(f)
    summary["text30"] = text30

    # ---- text: 90-prompt remaining set (generated on 3090) ----
    text90 = {}
    for p in TEXT90_ORDER:
        f = Q / "text90" / p / "summary.json"
        if f.is_file():
            text90[p] = text_summary(f)
    summary["text90"] = text90

    # ---- general quality ----
    general = {}
    for p in TEXT90_ORDER:
        entry = {}
        g = Q / "geneval" / p
        if (g / "geneval.jsonl").is_file():
            entry["geneval"] = geneval_summary(g / "geneval.jsonl")
        if (g / "hps.json").is_file():
            h = jload(g / "hps.json")
            entry["hps_v2_1"] = {"score": h["hpsv2.1"], "images": h["images"], "checkpoint": h.get("checkpoint")}
        c = Q / "coco" / p / "fid.json"
        if c.is_file():
            entry["clean_fid"] = jload(c)
        gen = {}
        for suite in ("text90", "geneval", "coco"):
            cost = gen_cost(Q / "generations" / suite / p / "samples.jsonl")
            if cost:
                gen[suite] = cost
        if gen:
            entry["generation_on_3090"] = gen
        general[p] = entry
    summary["general"] = general

    parity = Q / "parity" / "parity.json"
    if parity.is_file():
        summary["cross_card_parity"] = jload(parity)

    L = []
    A = L.append
    A("# 质量评测表格（由 `tools/quality_tables.py` 从原始记录生成）")
    A("")
    A("不要手工编辑本文件；改 `results/quality_3090/**` 下的记录后重跑脚本。")
    A("")
    A("> **〔口径勘误 2026-12-06〕** 本表 CER 为 v1 历史口径（阅读序拼接 + 保留标点），")
    A("> 审计证明约八成编辑数为匹配/标点假错（见 `../reports/TEXT_CER_AUDIT.md`）。**质量结论请以 v2 为准**：")
    A("> `../reports/TEXT_METRICS_V2.md`（span_accuracy 主表，314 条人工金标准回归全一致）。")
    A("> 本表保留用于复现历史数字与逐图核对，不再作为结论依据。GenEval/HPS/FID 不受影响。")
    A("")

    # text30
    A("## 1. 文字质量 · 30 条配对测速集（4090 生成，seed 42）")
    A("")
    if text30:
        n = text30[TEXT30_ORDER[0]]
        A(f"样本：{n['images']} 图 / {n['target_spans']} 个目标文字块 / {n['characters']} 字符。"
          "CER 按 NFC 归一化并去空白后计编辑距离；片段匹配要求 OCR 结果与目标整体一致。")
        A("")
        A("| 配置 | CER ↓ | 区块完全匹配 ↑ | 漏字率 ↓ | 布局通过 ↑ | 文字+布局联合 ↑ | zh CER | en CER |")
        A("|---|---:|---:|---:|---:|---:|---:|---:|")
        for p in TEXT30_ORDER:
            if p not in text30:
                continue
            s = text30[p]
            A(f"| `{p}` | {s['cer']:.3f} | {s['exact_span_rate']:.3f} | {s['missing_span_rate']:.3f} | "
              f"{s['layout_relation_pass_rate']:.3f} | {s['text_layout_joint_pass_rate']:.3f} | "
              f"{fmt(s['cer_zh'])} | {fmt(s['cer_en'])} |")
        A("")

    # text90
    A("## 2. 文字质量 · 90 条剩余集（3090 生成，seed 42）")
    A("")
    if text90:
        n = text90[TEXT90_ORDER[0]]
        A(f"样本：{n['images']} 图 / {n['target_spans']} 个目标文字块 / {n['characters']} 字符，"
          "以长文本为主、难度更高；与第 1 节的提示不重叠，两者合计覆盖 120 条文字集。"
          "本表与第 1 节**不可混卡比较绝对 CER**，只用于同表内配置间比较。")
        A("")
        A("| 配置 | CER ↓ | 区块完全匹配 ↑ | 漏字率 ↓ | 布局通过 ↑ | 联合通过 ↑ | zh CER | en CER |")
        A("|---|---:|---:|---:|---:|---:|---:|---:|")
        for p in TEXT90_ORDER:
            if p not in text90:
                continue
            s = text90[p]
            A(f"| `{p}` | {s['cer']:.3f} | {s['exact_span_rate']:.3f} | {s['missing_span_rate']:.3f} | "
              f"{s['layout_relation_pass_rate']:.3f} | {s['text_layout_joint_pass_rate']:.3f} | "
              f"{fmt(s['cer_zh'])} | {fmt(s['cer_en'])} |")
        A("")

    # general
    A("## 3. 通用质量 · GenEval-72 / HPSv2.1 / Clean-FID-128（3090 生成）")
    A("")
    if general:
        A("GenEval 为预算子集（72 条、单种子 42；官方协议为 553×4 种子取最优），"
          "单种子分数系统性偏低，只做配置间相对比较。Clean-FID 为 COCO val2017 的 128 张子集，"
          "绝对值受小样本上偏影响，同样只做相对比较。")
        A("")
        A("| 配置 | GenEval ↑ | 正确/总数 | HPSv2.1 ↑ | Clean-FID ↓ |")
        A("|---|---:|---:|---:|---:|")
        for p in TEXT90_ORDER:
            e = general.get(p, {})
            gv = e.get("geneval", {})
            hps = e.get("hps_v2_1", {})
            fid = e.get("clean_fid", {})
            A(f"| `{p}` | {fmt(gv.get('accuracy'))} | {gv.get('correct', '—')}/{gv.get('images', '—')} | "
              f"{fmt(hps.get('score'), 4)} | {fmt(fid.get('clean_fid'), 2)} |")
        A("")
        A("分项（每桶 12 条，括号内为该桶正确数/总数）：")
        A("")
        A("| 配置 | " + " | ".join(GENEVAL_BUCKETS) + " |")
        A("|---|" + "---:|" * len(GENEVAL_BUCKETS))
        for p in TEXT90_ORDER:
            gv = general.get(p, {}).get("geneval", {})
            buckets = gv.get("per_bucket", {})
            cells = [f"{buckets.get(b, {}).get('correct', '—')}/{buckets.get(b, {}).get('total', '—')}"
                     for b in GENEVAL_BUCKETS]
            A(f"| `{p}` | " + " | ".join(cells) + " |")
        A("")

    # generation cost
    A("## 4. 质量集的生成成本（3090，单图去噪）")
    A("")
    A("同一批质量图在 3090 上生成，下表是从每张图的记录取的中位数，用于估算质量评测的 GPU-hours。")
    A("")
    A("| 配置 | 集合 | 图数 | 步数 | 去噪中位数 | 去噪 min–max | token 中位数 |")
    A("|---|---|---:|---:|---:|---|---:|")
    for p in TEXT90_ORDER:
        gen = general.get(p, {}).get("generation_on_3090", {})
        for suite in ("text90", "geneval", "coco"):
            c = gen.get(suite)
            if not c:
                continue
            A(f"| `{p}` | {suite} | {c['images']} | {c['scheduler_steps']} | "
              f"{c['denoise_ms_median']/1000:.2f} s | {c['denoise_ms_min']/1000:.2f}–{c['denoise_ms_max']/1000:.2f} s | "
              f"{c['tokens_median']:.0f} |")
    A("")

    # parity
    A("## 5. 跨卡一致性（4090 vs 3090，base 40 步，seed 42）")
    A("")
    if "cross_card_parity" in summary:
        A("同一 prompt、同一预编码条件、同一 seed，分别在两张卡上跑完 40 步 base，"
          "比较 latent 与解码后的 RGB。用于说明“4090 测速 + 3090 生成质量”的分工是可接受的。")
        A("")
        A("| 样本 | latent cosine ↑ | latent 相对 L2 ↓ | latent MSE ↓ | RGB PSNR ↑ | RGB 相关 ↑ | 平均像素差 /255 ↓ |")
        A("|---|---:|---:|---:|---:|---:|---:|")
        for s in summary["cross_card_parity"]["samples"]:
            A(f"| `{s['sample_id']}` | {s['latent']['cosine']:.4f} | {s['latent']['rel_l2']*100:.1f}% | "
              f"{s['latent']['mse']:.4f} | {s['rgb']['psnr_db']:.2f} dB | {s['rgb']['pearson']:.3f} | "
              f"{s['rgb']['mean_abs_diff_255']:.2f} |")
        A("")
        A("结构高度一致、细节有差异（长文本样本差异更大，符合“文字细节对浮点扰动更敏感”的预期）。"
          "**结论：跨卡不能逐位复现，因此所有质量比较都在同一张卡内完成。**")
        A("")

    (Q / "tables.md").write_text("\n".join(L) + "\n", encoding="utf-8", newline="\n")
    (Q / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n",
                                    encoding="utf-8", newline="\n")
    print(f"wrote {Q/'tables.md'} and {Q/'summary.json'}")
    for p, s in text30.items():
        print(f"  text30 {p:10s} cer={s['cer']:.4f} n={s['images']}")


if __name__ == "__main__":
    main()
