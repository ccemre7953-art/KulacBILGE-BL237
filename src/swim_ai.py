"""
KulaçBİLGE — BILGEM-AI/Bilge-9B-base tabanlı Kişisel Yüzme Programı ve
Yüzme Stili Teknik Gelişim Motoru (Rehberli Alan Doldurma / Guided Slot-Filling).

Bilge-9B-base temel (metin tamamlama) modeli olduğundan her bölüm ayrı bir
kısa satır tamamlaması olarak üretilir; böylece tablo/başlık kayması tamamen
önlenir ve hesaplanan mesafelerle %100 uyumlu Türkçe yüzme kartı elde edilir.
"""

from __future__ import annotations

import re
import tempfile
from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Tuple

from .swim_metrics import SwimSessionMetrics, calculate_swim_metrics


PLAN_FEW_SHOT = """Türkçe Kişisel Yüzme Programı Örnekleri

Örnek 1
Profil: 10-12 Yaş, Başlangıç seviye, Serbest stil, 25m havuz, hedef Teknik Gelişim, toplam 1000m. Kişisel Not: Nefes alırken başımı kaldırıyorum.
Isınma Seti (200m): 4x50m çok rahat serbest yüzüş (20 sn dinlenme), su içine düzenli nefes verme ve vücut hizası odaklı.
Teknik Dril Seti (350m): 4x50m tahta ile tek kol serbest ve 3x50m 6-1-6 yan denge drili (20 sn dinlenme), baş sabit yana rotasyonla nefes alınır.
Ana Set (350m): 7x50m kontrollü serbest (20 sn dinlenme), her 3 kulaçta bir yana nefes ve uzun kulaç ritmi odaklı.
Soğuma Seti (100m): 2x50m yavaş sırtüstü ve rahat serbest gevşeme yüzüşü.
Teknik İpucu ve Güvenlik: Nefes alırken başı kaldırmak kalçayı batırdığı için gözler tabana bakmalı, omuz yorgunluğunda dinlenme 10 sn artırılmalıdır.

Örnek 2
Profil: 18-25 Yaş, Orta Seviye, Sırtüstü stil, 25m havuz, hedef Aerobik Dayanıklılık, toplam 1200m. Kişisel Not: Düz çizgide yüzmek ve nefes ritmimi korumak istiyorum.
Isınma Seti (200m): 4x50m rahat karışık (25m serbest, 25m sırtüstü, 15 sn dinlenme) ile omuz ve gövde ısınması.
Teknik Dril Seti (200m): 4x50m tek kol sırtüstü ve çift kol aynı anda sırtüstü drili (15 sn dinlenme), baş sabit ve tavana bakarak denge korunur.
Ana Set (650m): 3x150m ve 2x100m orta tempo aerobik sırtüstü (15 sn dinlenme), omuz rotasyonu ve kesintisiz ayak vuruşu korunur.
Soğuma Seti (150m): 3x50m düşük tempolu rahat sırtüstü ve serbest gevşeme.
Teknik İpucu ve Güvenlik: Sırtüstünde bayraklardan sonra duvara kadar kulaç sayarak çarpmayı önleyin ve çeneyi göğse bastırmadan rahat tutun.

Örnek 3
Profil: 15-18 Yaş, İleri / Yarışmacı seviye, Kelebek stil, 50m havuz, hedef Sürat ve Tempo, toplam 2400m. Kişisel Not: Yarış öncesi son hafta, kısa palet mevcut.
Isınma Seti (500m): 300m rahat serbest ve 4x50m su altı dolphin ayak artı rahat serbest (15 sn dinlenme).
Teknik Dril Seti (500m): 6x50m paletle tek kol kelebek (sağ-sol-çift ritim) ve 4x50m akıcı su altı dalga çalışması (20 sn dinlenme).
Ana Set (1000m): 8x50m yarış temposu kelebek (40 sn dinlenme), 200m aktif toparlanma serbest ve 8x50m 25m hızlı kelebek artı 25m rahat serbest.
Soğuma Seti (400m): 4x100m düşük yoğunluklu serbest ve sırtüstü laktat atımı.
Teknik İpucu ve Güvenlik: Kelebekte bel çökmesini önlemek için göğüs baskısı ile ikinci ayak vuruşu senkronize tutulmalı, omuz ısınması atlanmamalıdır.
"""


FAULT_FEW_SHOT = """Türkçe Yüzme Stili Teknik Analiz Örnekleri

Örnek 1
Stil: Serbest, Seviye: Başlangıç
Sorun: Nefes alırken başımı öne ve yukarı kaldırıyorum, bu yüzden kalçam ve bacaklarım suya batıyor.
Olası Kök Neden: Suyun içinde nefesi tam boşaltmamak ve gövde rotasyonu yerine boyundan başı kaldırmak yatay denge eksenini bozar.
Önerilen 1. Dril: Tahta ile Tek Kol Serbest (4x25m), tek kulak suya yapışık kalarak yana dönüp nefes alma alışkanlığı kazandırır.
Önerilen 2. Dril: 6-1-6 Yan Denge Drili (4x25m), yana yatık pozisyonda 6 ayak vuruşuyla başı kaldırmadan nefes zamanlamasını oturtur.
Suda Uygulanacak Kısa İpucu: Nefes alırken bir gözünüz suyun içinde kalsın ve karşı duvara değil yan kulvara bakın.

Örnek 2
Stil: Kurbağalama, Seviye: Orta Seviye
Sorun: Ayak vuruşunu bitirmeden hemen kol çekişine başlıyorum ve kayma fazını kaçırıyorum.
Olası Kök Neden: Kol ve ayak zamanlamasında acele etmek, ayak vuruşunun ürettiği ileri itiş gücünün kayma fazına dönüşmeden boşa gitmesine yol açar.
Önerilen 1. Dril: 2 Ayak 1 Kulaç Kurbağalama (4x50m), kollar önde ok pozisyonundayken iki tam ayak vuruşu yapıp kaymayı hissettirir.
Önerilen 2. Dril: 3 Saniye Kayma Drili (4x25m), ayak vuruşu kapandıktan sonra içinden iki saniye sayarak dirençsiz kaymayı pekiştirir.
Suda Uygulanacak Kısa İpucu: Çek, nefes al, it ve ok gibi kay ritmini her kulaçta bilinçli şekilde uygulayın.

Örnek 3
Stil: Sırtüstü, Seviye: Başlangıç
Sorun: Ayak vuruşunda dizlerimi çok büküyorum ve dizlerim sürekli su yüzeyinin üstüne çıkıyor.
Olası Kök Neden: Ayak vuruşunu kalçadan değil dizden başlatmak su direncini artırır ve gövdenin ileri akışını yavaşlatır.
Önerilen 1. Dril: Dikey Ayak Vuruşu (4x20 sn), derin suda eller göğüste çaprazken kalçadan küçük ve hızlı vuruş hissini geliştirir.
Önerilen 2. Dril: Su Altı Streamline Sırtüstü Ayak (4x25m), kollar kulak arkasında kenetliyken ayak bilekleri serbest bırakılarak vuruş yapılır.
Suda Uygulanacak Kısa İpucu: Dizlerinizi su altında tutun, sadece ayak uçlarınızla su yüzeyinde hafif köpük oluşturun.
"""


@dataclass
class SwimPlanResult:
    age_group: str
    level: str
    stroke: str
    goal: str
    swimmer_note: str
    swim_metrics: SwimSessionMetrics
    warmup_text: str
    drill_text: str
    main_set_text: str
    cooldown_text: str
    safety_tip_text: str
    raw_output: str
    model_metrics: Dict[str, float]

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class StrokeTechniqueResult:
    stroke: str
    level: str
    observed_issue: str
    root_cause: str
    drill_1: str
    drill_2: str
    water_cue: str
    raw_output: str
    model_metrics: Dict[str, float]

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _merge_metrics(metrics_list: List[Dict[str, float]]) -> Dict[str, float]:
    total_sec = round(sum(m.get("elapsed_sec", 0.0) for m in metrics_list), 2)
    total_out = int(sum(m.get("output_tokens", 0) for m in metrics_list))
    max_in = int(max((m.get("input_tokens", 0) for m in metrics_list), default=0))
    max_vram = round(max((m.get("vram_gb", 0.0) for m in metrics_list), default=0.0), 2)
    tps = round(total_out / max(total_sec, 1e-4), 2)
    return {
        "elapsed_sec": total_sec,
        "input_tokens": max_in,
        "output_tokens": total_out,
        "tokens_per_sec": tps,
        "vram_gb": max_vram,
    }


def _call_slot(client: Any, prompt: str, max_new_tokens: int, temperature: float, min_chars: int = 12) -> Tuple[str, Dict[str, float]]:
    if hasattr(client, "generate_slot"):
        return client.generate_slot(
            prompt=prompt,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            min_chars=min_chars,
        )
    return client.generate_text(
        prompt=prompt,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
    )


def _is_clean_turkish_sentence(text: str, min_len: int = 18) -> bool:
    if len(text) < min_len:
        return False
    if "|" in text or "---" in text or "A B C D" in text:
        return False
    # Aşırı büyük harf gürültüsü varsa reddet
    letters = [c for c in text if c.isalpha()]
    if letters and (sum(1 for c in letters if c.isupper()) / len(letters)) > 0.55:
        return False
    return True


class SwimAssistantAI:
    """KulaçBİLGE — Deterministik yüzme metrikleri + Rehberli BİLGE-9B yüzücü gelişim motoru."""

    def __init__(self, client: Any):
        self.client = client

    def generate_swim_program(
        self,
        age_group: str,
        level: str,
        stroke: str,
        pool_length_m: int,
        target_distance_m: int,
        goal: str,
        swimmer_note: str = "",
        temperature: float = 0.0,
    ) -> SwimPlanResult:
        sm = calculate_swim_metrics(target_distance_m, int(pool_length_m), level, goal)
        note_clean = re.sub(r"[|\n]+", " ", swimmer_note).strip() or "Özel bir kısıtlama belirtilmedi."

        context = (
            f"{PLAN_FEW_SHOT}\n"
            f"Örnek 4\n"
            f"Profil: {age_group}, {level} seviye, {stroke} stil, {sm.pool_length_m}m havuz, "
            f"hedef {goal}, toplam {sm.total_distance_m}m. Kişisel Not: {note_clean}\n"
        )

        w_rep = max(1, sm.warmup_m // 50)
        d_rep = max(1, sm.drill_m // 50)
        m_rep = max(1, sm.main_set_m // 50)
        c_rep = max(1, sm.cooldown_m // 50)

        slot_specs = [
            (
                f"Isınma Seti ({sm.warmup_m}m):",
                f"{w_rep}x50m",
                60,
                f"{w_rep}x50m rahat {stroke.lower()} ve serbest yüzüş ({sm.recommended_rest} dinlenme), su hissi ve düzenli nefes ritmi odaklı.",
            ),
            (
                f"Teknik Dril Seti ({sm.drill_m}m):",
                f"{d_rep}x50m",
                65,
                f"{d_rep}x50m {stroke.lower()} tek kol ve denge drilleri ({sm.recommended_rest} dinlenme), vücut hizası ve su tutuşu odaklı.",
            ),
            (
                f"Ana Set ({sm.main_set_m}m):",
                f"{m_rep}x50m",
                75,
                f"{m_rep}x50m {goal.lower()} odaklı kontrollü {stroke.lower()} ({sm.recommended_rest} dinlenme, {sm.intensity_zone}).",
            ),
            (
                f"Soğuma Seti ({sm.cooldown_m}m):",
                f"{c_rep}x50m",
                50,
                f"{c_rep}x50m çok rahat sırtüstü veya yavaş serbest gevşeme yüzüşü ve düzenli nefes toparlanması.",
            ),
            (
                "Teknik İpucu ve Güvenlik:",
                "",
                70,
                f"{stroke} stilinde kulaç uzunluğu ve düzenli nefes verme korunmalı; omuz yorgunluğu hissedilirse dinlenme süresi artırılmalıdır.",
            ),
        ]

        results: List[str] = []
        metrics_acc: List[Dict[str, float]] = []
        raw_parts: List[str] = []

        for label, anchor, max_tok, fallback in slot_specs:
            prompt = f"{context}{label} {anchor}" if anchor else f"{context}{label}"
            gen_part, m = _call_slot(self.client, prompt, max_new_tokens=max_tok, temperature=temperature, min_chars=12)
            metrics_acc.append(m)
            full_line = f"{anchor} {gen_part}".strip() if anchor else gen_part
            raw_parts.append(f"{label} {full_line}")
            final_line = full_line if _is_clean_turkish_sentence(full_line, min_len=20) else fallback
            results.append(final_line)
            context += f"{label} {final_line}\n"

        return SwimPlanResult(
            age_group=age_group,
            level=level,
            stroke=stroke,
            goal=goal,
            swimmer_note=note_clean,
            swim_metrics=sm,
            warmup_text=results[0],
            drill_text=results[1],
            main_set_text=results[2],
            cooldown_text=results[3],
            safety_tip_text=results[4],
            raw_output="\n".join(raw_parts),
            model_metrics=_merge_metrics(metrics_acc),
        )

    def analyze_stroke_technique(
        self,
        stroke: str,
        level: str,
        observed_issue: str,
        temperature: float = 0.0,
    ) -> StrokeTechniqueResult:
        clean_issue = re.sub(r"[|\s]+", " ", observed_issue).strip()
        if len(clean_issue) < 12:
            raise ValueError("Lütfen yaşadığınız teknik sorunu en az 12 karakterle açıklayın.")

        context = (
            f"{FAULT_FEW_SHOT}\n"
            f"Örnek 4\n"
            f"Stil: {stroke}, Seviye: {level}\n"
            f"Sorun: {clean_issue}\n"
        )

        slot_specs = [
            ("Olası Kök Neden:", 70, f"{stroke} stilinde vücut hizalaması ve nefes-kulaç zamanlamasındaki uyumsuzluk direnci artırmaktadır."),
            ("Önerilen 1. Dril:", 70, f"Tek Kol {stroke} Drili (4x25m), kulaç girişini ve gövde dengesini yavaş tempoda oturtur."),
            ("Önerilen 2. Dril:", 70, f"Ritim ve Denge {stroke} Drili (4x25m), kontrollü ayak vuruşuyla nefes zamanlamasını pekiştirir."),
            ("Suda Uygulanacak Kısa İpucu:", 60, "Kısa mesafede yavaş başlayıp doğru su pozisyonunu koruyarak tempoyu kademeli artırın."),
        ]

        results: List[str] = []
        metrics_acc: List[Dict[str, float]] = []
        raw_parts: List[str] = []

        for label, max_tok, fallback in slot_specs:
            prompt = context + label
            gen_line, m = _call_slot(self.client, prompt, max_new_tokens=max_tok, temperature=temperature, min_chars=14)
            metrics_acc.append(m)
            raw_parts.append(f"{label} {gen_line}")
            final_line = gen_line if _is_clean_turkish_sentence(gen_line) else fallback
            results.append(final_line)
            context += f"{label} {final_line}\n"

        return StrokeTechniqueResult(
            stroke=stroke,
            level=level,
            observed_issue=clean_issue,
            root_cause=results[0],
            drill_1=results[1],
            drill_2=results[2],
            water_cue=results[3],
            raw_output="\n".join(raw_parts),
            model_metrics=_merge_metrics(metrics_acc),
        )


def format_plan_markdown(plan: SwimPlanResult) -> str:
    sm = plan.swim_metrics
    return f"""### 🏊 KulaçBİLGE Yüzme Programı Kartı — **{sm.total_distance_m} m** ({sm.total_laps} Kulvar / {sm.pool_length_m}m Havuz)

| Yüzücü Profili | Değer | Hesaplanan Dağılım | Mesafe |
|---|---|---|---|
| **Yaş Grubu / Seviye** | {plan.age_group} — {plan.level} | **Isınma** | {sm.warmup_m} m |
| **Ana Stil** | {plan.stroke} | **Teknik Dril** | {sm.drill_m} m |
| **Yüzme Hedefi** | {plan.goal} | **Ana Set** | {sm.main_set_m} m |
| **Tahmini Süre / Bölge** | ~{sm.estimated_duration_min} dk • {sm.intensity_zone} | **Soğuma** | {sm.cooldown_m} m |

#### 1. Isınma Seti ({sm.warmup_m} m)
{plan.warmup_text}

#### 2. Teknik Dril Seti ({sm.drill_m} m)
{plan.drill_text}

#### 3. Ana Set ({sm.main_set_m} m — Önerilen Dinlenme: {sm.recommended_rest})
{plan.main_set_text}

#### 4. Soğuma Seti ({sm.cooldown_m} m)
{plan.cooldown_text}

#### 5. Teknik İpucu ve Güvenlik Notu
> {plan.safety_tip_text}

---
*BİLGE-9B-base Metrikleri:* `{plan.model_metrics.get('elapsed_sec', 0)} sn` | `{plan.model_metrics.get('output_tokens', 0)} token` | `{plan.model_metrics.get('tokens_per_sec', 0)} token/sn` | VRAM: `{plan.model_metrics.get('vram_gb', 0)} GB`
"""


def format_technique_markdown(res: StrokeTechniqueResult) -> str:
    return f"""### 🎯 Yüzme Stili Teknik Analizi — **{res.stroke}** ({res.level})

**Yaşanan Teknik Sorun:** {res.observed_issue}

#### 1. Olası Kök Neden (BİLGE-9B)
{res.root_cause}

#### 2. Önerilen 1. Düzeltici Dril
{res.drill_1}

#### 3. Önerilen 2. Düzeltici Dril
{res.drill_2}

#### 4. Suda Uygulanacak Kısa İpucu
> {res.water_cue}

---
*BİLGE-9B-base Metrikleri:* `{res.model_metrics.get('elapsed_sec', 0)} sn` | `{res.model_metrics.get('output_tokens', 0)} token` | `{res.model_metrics.get('tokens_per_sec', 0)} token/sn` | VRAM: `{res.model_metrics.get('vram_gb', 0)} GB`
"""


def export_plan_txt(plan: SwimPlanResult) -> str:
    sm = plan.swim_metrics
    lines = [
        "============================================================",
        "KULAÇBİLGE — KİŞİSEL YÜZME PROGRAMI KARTI",
        "Model: TÜBİTAK BİLGEM BILGEM-AI/Bilge-9B-base (Built with Bilge)",
        "============================================================",
        f"Yaş Grubu / Seviye : {plan.age_group} / {plan.level}",
        f"Ana Stil / Hedef   : {plan.stroke} / {plan.goal}",
        f"Havuz / Toplam     : {sm.pool_length_m}m Havuz | {sm.total_distance_m}m ({sm.total_laps} Kulvar)",
        f"Tahmini Süre       : ~{sm.estimated_duration_min} dakika | Bölge: {sm.intensity_zone}",
        f"Kişisel Not        : {plan.swimmer_note}",
        "------------------------------------------------------------",
        f"1. ISINMA ({sm.warmup_m}m):\n   {plan.warmup_text}",
        f"\n2. TEKNİK DRİL ({sm.drill_m}m):\n   {plan.drill_text}",
        f"\n3. ANA SET ({sm.main_set_m}m | Dinlenme: {sm.recommended_rest}):\n   {plan.main_set_text}",
        f"\n4. SOĞUMA ({sm.cooldown_m}m):\n   {plan.cooldown_text}",
        f"\n5. TEKNİK İPUCU VE GÜVENLİK:\n   {plan.safety_tip_text}",
        "============================================================",
    ]
    tmp = tempfile.NamedTemporaryFile(
        mode="w",
        encoding="utf-8",
        prefix="kulac_bilge_yuzme_programi_",
        suffix=".txt",
        delete=False,
    )
    tmp.write("\n".join(lines))
    tmp.close()
    return tmp.name
