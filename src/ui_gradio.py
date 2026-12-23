"""
KulaçBİLGE — Yüzücüler İçin Gradio 5 & 6 Uyumlu Kişisel Yüzme Programı ve Stil Gelişim Arayüzü.
"""

from __future__ import annotations

from typing import List

import gradio as gr

from .run_evaluation import run_swim_evaluation
from .swim_ai import (
    SwimAssistantAI,
    export_plan_txt,
    format_plan_markdown,
    format_technique_markdown,
)

TECHNIQUE_EXAMPLES = {
    "Serbest — Nefeste Baş Kaldırma": (
        "Serbest stilde nefes alırken başımı çok yukarı kaldırıyorum ve her nefeste kalçam ile bacaklarım suya batıyor."
    ),
    "Serbest — Kolun Orta Hattı Geçmesi": (
        "Elimi suya sokarken başımın önünden orta hattı geçip çapraz giriyorum ve gövdem havuzda sağa sola savruluyor."
    ),
    "Kurbağalama — Kayma Eksikliği": (
        "Kurbağalama yüzerken ayak vuruşunu kapatmadan hemen tekrar kol çekişine başlıyorum, kayma süresini hiç kullanmıyorum."
    ),
    "Sırtüstü — Dizlerin Sudan Çıkması": (
        "Sırtüstü ayak vuruşunda dizlerimi çok bükerek bisiklet çevirir gibi vuruyorum ve dizlerim sürekli su yüzeyinin üstüne çıkıyor."
    ),
}

OCEAN_CSS = """
.kulac-banner {
    background: linear-gradient(135deg, #0C4A6E 0%, #0284C7 100%);
    color: white;
    padding: 20px 24px;
    border-radius: 14px;
    margin-bottom: 14px;
}
.kulac-banner h1 { margin: 0 0 6px 0; font-size: 1.65rem; color: #FFFFFF !important; }
.kulac-banner p { margin: 0; font-size: 0.95rem; color: #E0F2FE !important; }
"""


def build_kulac_ui(
    swim_ai: SwimAssistantAI,
    scenarios: List[dict],
    output_dir: str = "outputs",
) -> gr.Blocks:
    def on_generate_plan(age, level, stroke, pool_len, dist, goal, note, temp):
        plan = swim_ai.generate_swim_program(
            age_group=age,
            level=level,
            stroke=stroke,
            pool_length_m=int(pool_len),
            target_distance_m=int(dist),
            goal=goal,
            swimmer_note=note,
            temperature=temp,
        )
        return format_plan_markdown(plan), export_plan_txt(plan)

    def on_technique_example(name):
        return TECHNIQUE_EXAMPLES.get(name, "")

    def on_analyze_technique(stroke, level, issue_text, temp):
        if not issue_text or len(issue_text.strip()) < 12:
            return "Lütfen yaşadığınız yüzme tekniği sorununu en az 12 karakterle açıklayın."
        res = swim_ai.analyze_stroke_technique(stroke, level, issue_text, temperature=temp)
        return format_technique_markdown(res)

    def on_run_eval():
        df, charts, s = run_swim_evaluation(swim_ai, scenarios, output_dir=output_dir)
        md = (
            f"### 12 Yüzme Senaryosu Değerlendirmesi Tamamlandı\n"
            f"- **Toplam Senaryo:** {s['total']} (6 Kişisel Yüzme Programı + 6 Stil Gelişim Analizi)\n"
            f"- **Yapısal Format Başarısı:** %{s['format_success_pct']}\n"
            f"- **Ortalama BİLGE Yanıt Süresi:** {s['avg_latency']} sn\n"
            f"- **Ortalama Üretim Hızı:** {s['avg_tps']} token/sn\n"
            f"- **Maksimum GPU VRAM:** {s['max_vram']} GB\n"
        )
        return md, df, charts[0], charts[1], charts[2]

    with gr.Blocks(title="KulaçBİLGE — Kişisel Yüzme Programı ve Stil Gelişim Asistanı") as demo:
        gr.HTML(
            """
            <meta name="google" content="notranslate">
            <div class="kulac-banner notranslate" translate="no">
                <h1>KulaçBİLGE — Yüzücüler İçin BİLGE-9B Program ve Stil Gelişim Asistanı</h1>
                <p>Havuz uzunluğuna tam uyumlu mesafe dağılımı + TÜBİTAK BİLGEM <b>BILGEM-AI/Bilge-9B-base</b> ile kişiselleştirilmiş yüzme programı kartı ve stil tekniği analizi. | <i>Built with Bilge</i></p>
            </div>
            """
        )

        with gr.Tabs():
            with gr.Tab("Yüzme Programı Oluştur"):
                with gr.Row():
                    age_dd = gr.Dropdown(
                        ["8-11 Yaş", "12-15 Yaş", "15-18 Yaş", "18-25 Yaş", "25+ Yaş (Yetişkin)"],
                        value="18-25 Yaş",
                        label="Yaş Grubu",
                    )
                    level_dd = gr.Dropdown(
                        ["Başlangıç", "Orta Seviye", "İleri / Yarışmacı", "Master / Yetişkin"],
                        value="Orta Seviye",
                        label="Yüzücü Seviyesi",
                    )
                    stroke_dd = gr.Dropdown(
                        ["Serbest", "Sırtüstü", "Kurbağalama", "Kelebek", "Karışık (IM)"],
                        value="Serbest",
                        label="Ana Yüzme Stili",
                    )
                with gr.Row():
                    pool_rb = gr.Radio([25, 50], value=25, label="Havuz Uzunluğu (metre)")
                    dist_sl = gr.Slider(600, 3500, value=1400, step=100, label="Hedef Toplam Mesafe (m)")
                    goal_dd = gr.Dropdown(
                        ["Teknik Gelişim", "Aerobik Dayanıklılık", "Sürat ve Tempo", "Yarış Hazırlık", "Aktif Toparlanma"],
                        value="Teknik Gelişim",
                        label="Yüzme Hedefi",
                    )
                with gr.Row():
                    note_tb = gr.Textbox(
                        lines=2,
                        label="Kişisel Not / Ekipman (Palet, şnorkel, hassasiyet veya odak)",
                        placeholder="Örn: Kısa palet ve şnorkel var, serbest stilde nefes zamanlamasına odaklanmak istiyorum...",
                    )
                    plan_temp = gr.Slider(0.0, 0.5, value=0.0, step=0.05, label="Temperature (0.0 = En Tutarlı / Deterministik)")
                plan_btn = gr.Button("BİLGE-9B ile Yüzme Programı Üret", variant="primary")
                plan_md = gr.Markdown()
                plan_file = gr.File(label="Yüzme Programı Kartını İndir (.txt)")

                plan_btn.click(
                    fn=on_generate_plan,
                    inputs=[age_dd, level_dd, stroke_dd, pool_rb, dist_sl, goal_dd, note_tb, plan_temp],
                    outputs=[plan_md, plan_file],
                )

            with gr.Tab("Stil ve Teknik Gelişim Analizi"):
                with gr.Row():
                    f_stroke = gr.Dropdown(["Serbest", "Sırtüstü", "Kurbağalama", "Kelebek"], value="Serbest", label="Yüzme Stili")
                    f_level = gr.Dropdown(["Başlangıç", "Orta Seviye", "İleri / Yarışmacı", "Master / Yetişkin"], value="Başlangıç", label="Seviye")
                    f_ex = gr.Dropdown(choices=list(TECHNIQUE_EXAMPLES.keys()), value=None, label="Hazır Stil Sorunu Örneği Seç")
                f_box = gr.Textbox(
                    lines=3,
                    label="Yüzerken Yaşanan Teknik Sorun",
                    placeholder="Örn: Serbest stilde nefes alırken başımı çok kaldırıyorum ve bacaklarım batıyor...",
                )
                f_temp = gr.Slider(0.0, 0.5, value=0.0, step=0.05, label="Temperature (0.0 = En Tutarlı)")
                f_btn = gr.Button("BİLGE-9B ile Kök Neden ve Dril Öner", variant="primary")
                f_md = gr.Markdown()

                f_ex.change(fn=on_technique_example, inputs=f_ex, outputs=f_box)
                f_btn.click(fn=on_analyze_technique, inputs=[f_stroke, f_level, f_box, f_temp], outputs=f_md)

            with gr.Tab("12 Yüzme Testi ve Grafikler"):
                gr.Markdown(
                    "6 farklı kişisel yüzme programı + 6 farklı stil gelişim senaryosunu tek tıkla BİLGE-9B üzerinde test edin ve 3 grafiği üretin."
                )
                eval_btn = gr.Button("12 Yüzme Test Senaryosunu Başlat", variant="primary")
                eval_md = gr.Markdown()
                eval_df = gr.Dataframe(label="12 Yüzme Testi Sonuç Tablosu", wrap=True)
                with gr.Row():
                    c1 = gr.Image(label="Grafik 1: Bölüm Bazlı Mesafe Dağılımı", type="filepath")
                    c2 = gr.Image(label="Grafik 2: Yanıt Süresi ve Token Hızı", type="filepath")
                c3 = gr.Image(label="Grafik 3: Token Uzunluğu ve GPU VRAM Profili", type="filepath")

                eval_btn.click(fn=on_run_eval, inputs=[], outputs=[eval_md, eval_df, c1, c2, c3])

    return demo


def launch_kulac_ui(demo: gr.Blocks, share: bool = True) -> None:
    try:
        theme = gr.themes.Ocean(primary_hue="sky", secondary_hue="blue")
    except Exception:
        theme = gr.themes.Soft()
    notranslate_head = '<meta name="google" content="notranslate"><script>document.documentElement.lang="tr";document.documentElement.setAttribute("translate","no");</script>'
    try:
        demo.launch(share=share, debug=False, theme=theme, css=OCEAN_CSS, head=notranslate_head)
    except TypeError:
        try:
            demo.launch(share=share, debug=False, theme=theme, css=OCEAN_CSS)
        except TypeError:
            demo.launch(share=share, debug=False)
