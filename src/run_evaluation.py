"""
KulaçBİLGE — 12 Yüzme Senaryosu (6 Kişisel Yüzme Programı + 6 Stil Gelişim Analizi) Testi ve
3 Yüksek Çözünürlüklü Matplotlib Grafik Üreticisi.
"""

from __future__ import annotations

import json
import os
from typing import Any, Dict, List, Tuple

import matplotlib.pyplot as plt
import pandas as pd

from .swim_ai import SwimAssistantAI


def load_swim_scenarios(path: str) -> List[Dict[str, Any]]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def run_swim_evaluation(
    swim_ai: SwimAssistantAI,
    scenarios: List[Dict[str, Any]],
    output_dir: str = "outputs",
) -> Tuple[pd.DataFrame, List[str], Dict[str, Any]]:
    os.makedirs(output_dir, exist_ok=True)
    rows: List[Dict[str, Any]] = []
    plan_breakdowns: List[Dict[str, Any]] = []

    for idx, sc in enumerate(scenarios, start=1):
        print(f"[{idx}/{len(scenarios)}] Yüzme testi çalışıyor: {sc['id']} - {sc['title']}...")
        if sc["mode"] == "plan":
            res = swim_ai.generate_swim_program(
                age_group=sc["age_group"],
                level=sc["level"],
                stroke=sc["stroke"],
                pool_length_m=sc["pool_length_m"],
                target_distance_m=sc["target_distance_m"],
                goal=sc["goal"],
                swimmer_note=sc.get("swimmer_note", ""),
                temperature=0.0,
            )
            sm = res.swim_metrics
            format_ok = all(
                len(t) >= 20
                for t in [res.warmup_text, res.drill_text, res.main_set_text, res.cooldown_text, res.safety_tip_text]
            )
            rows.append(
                {
                    "Test ID": sc["id"],
                    "Mod": "Yüzme Programı",
                    "Senaryo": sc["title"],
                    "Stil": sc["stroke"],
                    "Seviye": sc["level"],
                    "Toplam Mesafe (m)": sm.total_distance_m,
                    "Format Uyumu": "Başarılı" if format_ok else "Kısmi",
                    "Süre (sn)": res.model_metrics["elapsed_sec"],
                    "Çıktı Token": res.model_metrics["output_tokens"],
                    "Hız (tok/sn)": res.model_metrics["tokens_per_sec"],
                    "VRAM (GB)": res.model_metrics["vram_gb"],
                    "Özet Çıktı": res.main_set_text[:130],
                }
            )
            plan_breakdowns.append(
                {
                    "label": f"{sc['id']} ({sc['stroke']})",
                    "Isınma": sm.warmup_m,
                    "Teknik Dril": sm.drill_m,
                    "Ana Set": sm.main_set_m,
                    "Soğuma": sm.cooldown_m,
                }
            )
        else:
            res = swim_ai.analyze_stroke_technique(
                stroke=sc["stroke"],
                level=sc["level"],
                observed_issue=sc["observed_issue"],
                temperature=0.0,
            )
            format_ok = all(len(t) >= 20 for t in [res.root_cause, res.drill_1, res.drill_2, res.water_cue])
            rows.append(
                {
                    "Test ID": sc["id"],
                    "Mod": "Stil Analizi",
                    "Senaryo": sc["title"],
                    "Stil": sc["stroke"],
                    "Seviye": sc["level"],
                    "Toplam Mesafe (m)": 0,
                    "Format Uyumu": "Başarılı" if format_ok else "Kısmi",
                    "Süre (sn)": res.model_metrics["elapsed_sec"],
                    "Çıktı Token": res.model_metrics["output_tokens"],
                    "Hız (tok/sn)": res.model_metrics["tokens_per_sec"],
                    "VRAM (GB)": res.model_metrics["vram_gb"],
                    "Özet Çıktı": res.root_cause[:130],
                }
            )

        if hasattr(swim_ai.client, "release_cache"):
            swim_ai.client.release_cache()

    df = pd.DataFrame(rows)
    csv_path = os.path.join(output_dir, "kulac_test_sonuclari.csv")
    json_path = os.path.join(output_dir, "kulac_test_sonuclari.json")
    df.to_csv(csv_path, index=False, encoding="utf-8-sig")
    df.to_json(json_path, orient="records", force_ascii=False, indent=2)

    charts = create_swim_charts(df, plan_breakdowns, output_dir)
    summary = {
        "total": len(df),
        "format_success_pct": round(100.0 * (df["Format Uyumu"] == "Başarılı").mean(), 1),
        "avg_latency": round(float(df["Süre (sn)"].mean()), 2),
        "avg_tps": round(float(df["Hız (tok/sn)"].mean()), 2),
        "max_vram": round(float(df["VRAM (GB)"].max()), 2),
        "csv_path": csv_path,
    }
    return df, charts, summary


def create_swim_charts(
    df: pd.DataFrame,
    plan_breakdowns: List[Dict[str, Any]],
    output_dir: str,
) -> List[str]:
    plt.rcParams["figure.dpi"] = 140
    paths: List[str] = []

    # Grafik 1: 6 Yüzme Programının Bölüm Bazlı Mesafe Dağılımı (Stacked Bar)
    fig, ax = plt.subplots(figsize=(10.5, 5.2))
    pb_df = pd.DataFrame(plan_breakdowns)
    labels = pb_df["label"].tolist()
    b1 = pb_df["Isınma"]
    b2 = pb_df["Teknik Dril"]
    b3 = pb_df["Ana Set"]
    b4 = pb_df["Soğuma"]

    ax.bar(labels, b1, label="Isınma (m)", color="#38BDF8")
    ax.bar(labels, b2, bottom=b1, label="Teknik Dril (m)", color="#0284C7")
    ax.bar(labels, b3, bottom=b1 + b2, label="Ana Set (m)", color="#0C4A6E")
    ax.bar(labels, b4, bottom=b1 + b2 + b3, label="Soğuma (m)", color="#7DD3FC")
    ax.set_ylabel("Mesafe (metre)", fontweight="bold")
    ax.set_title("KulaçBİLGE — 6 Yüzme Programı Senaryosu Mesafe Dağılımı", fontsize=13, fontweight="bold", color="#0C4A6E", pad=12)
    ax.tick_params(axis="x", rotation=18)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.legend(loc="upper left")
    for idx_i, total in enumerate(b1 + b2 + b3 + b4):
        ax.text(idx_i, total + 45, f"{int(total)} m", ha="center", fontweight="bold", fontsize=9.5, color="#0C4A6E")
    plt.tight_layout()
    p1 = os.path.join(output_dir, "grafik_1_mesafe_dagilimi.png")
    plt.savefig(p1, bbox_inches="tight")
    plt.close(fig)
    paths.append(p1)

    # Grafik 2: 12 Senaryo BİLGE Yanıt Süresi ve Üretim Hızı
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.6, 4.8))
    x = df["Test ID"].tolist()
    bar_cols = ["#0284C7" if m == "Yüzme Programı" else "#0D9488" for m in df["Mod"]]
    ax1.bar(x, df["Süre (sn)"], color=bar_cols, width=0.62)
    ax1.axhline(df["Süre (sn)"].mean(), color="#EF4444", linestyle="--", label=f"Ort: {df['Süre (sn)'].mean():.2f} sn")
    ax1.set_title("12 Senaryoda BİLGE Yanıt Süresi (Mavi=Program, Turkuaz=Stil)", fontsize=10.5, fontweight="bold", color="#0C4A6E")
    ax1.set_ylabel("Süre (sn)")
    ax1.tick_params(axis="x", rotation=45)
    ax1.grid(axis="y", linestyle="--", alpha=0.4)
    ax1.legend()

    ax2.plot(x, df["Hız (tok/sn)"], marker="o", linewidth=2.3, color="#0C4A6E")
    ax2.fill_between(range(len(x)), df["Hız (tok/sn)"], alpha=0.14, color="#0284C7")
    ax2.set_title("BİLGE-9B (4-bit NF4) Token Üretim Hızı", fontsize=11, fontweight="bold", color="#0C4A6E")
    ax2.set_ylabel("Token / Saniye")
    ax2.tick_params(axis="x", rotation=45)
    ax2.grid(True, linestyle="--", alpha=0.4)
    plt.tight_layout()
    p2 = os.path.join(output_dir, "grafik_2_hiz_performans.png")
    plt.savefig(p2, bbox_inches="tight")
    plt.close(fig)
    paths.append(p2)

    # Grafik 3: Mod Bazlı Ortalama Token ve VRAM Profili
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.0, 4.5))
    mod_avg = df.groupby("Mod")["Çıktı Token"].mean()
    b_tok = ax1.bar(mod_avg.index, mod_avg.values, color=["#0284C7", "#0D9488"], width=0.45)
    ax1.set_ylabel("Ortalama Üretilen Token")
    ax1.set_title("Modlara Göre Ortalama Çıktı Uzunluğu", fontsize=11.5, fontweight="bold", color="#0C4A6E")
    ax1.grid(axis="y", linestyle="--", alpha=0.4)
    for b in b_tok:
        ax1.text(b.get_x() + b.get_width() / 2, b.get_height() + 3, f"{b.get_height():.0f}", ha="center", fontweight="bold")

    ax2.plot(x, df["VRAM (GB)"], marker="^", color="#0284C7", linewidth=2.2)
    ax2.axhline(15.0, color="#DC2626", linestyle=":", linewidth=1.6, label="Colab T4 Sınırı (15 GB)")
    ax2.set_ylim(0, 16.5)
    ax2.set_ylabel("VRAM (GB)")
    ax2.set_title("12 Senaryo Boyunca GPU VRAM Kararlılığı", fontsize=11.5, fontweight="bold", color="#0C4A6E")
    ax2.tick_params(axis="x", rotation=45)
    ax2.grid(True, linestyle="--", alpha=0.4)
    ax2.legend()
    plt.tight_layout()
    p3 = os.path.join(output_dir, "grafik_3_token_vram_profili.png")
    plt.savefig(p3, bbox_inches="tight")
    plt.close(fig)
    paths.append(p3)

    return paths
