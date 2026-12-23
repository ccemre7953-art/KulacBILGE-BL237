"""
KulaçBİLGE — Yüzme bilimleri deterministik metrik ve havuz hesaplama modülü.

Büyük dil modelleri toplam metre hesabında aritmetik hata yapabildiği için
ısınma, teknik dril, ana set ve soğuma mesafeleri havuz uzunluğuna (25m / 50m)
tam kat olacak şekilde kesin olarak bu modülde hesaplanır.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Dict


GOAL_RATIOS: Dict[str, Dict[str, float]] = {
    "Teknik Gelişim": {"warmup": 0.20, "drill": 0.35, "main": 0.33, "cooldown": 0.12},
    "Aerobik Dayanıklılık": {"warmup": 0.18, "drill": 0.18, "main": 0.52, "cooldown": 0.12},
    "Sürat ve Tempo": {"warmup": 0.22, "drill": 0.20, "main": 0.42, "cooldown": 0.16},
    "Yarış Hazırlık": {"warmup": 0.22, "drill": 0.18, "main": 0.46, "cooldown": 0.14},
    "Aktif Toparlanma": {"warmup": 0.25, "drill": 0.30, "main": 0.30, "cooldown": 0.15},
}

GOAL_ZONE_INFO: Dict[str, Dict[str, str]] = {
    "Teknik Gelişim": {"zone": "EN1 (Rahat Aerobik — %60-70)", "rest": "15–20 sn"},
    "Aerobik Dayanıklılık": {"zone": "EN1–EN2 (Orta Aerobik — %70-80)", "rest": "10–15 sn"},
    "Sürat ve Tempo": {"zone": "EN3 / SP1 (Yüksek Yoğunluk — %85-95)", "rest": "30–45 sn"},
    "Yarış Hazırlık": {"zone": "EN2–SP1 (Yarış Temposu — %80-90)", "rest": "20–35 sn"},
    "Aktif Toparlanma": {"zone": "REC / EN1 (Düşük Yoğunluk — %55-65)", "rest": "20–30 sn"},
}

LEVEL_PACE_SEC_PER_100M: Dict[str, int] = {
    "Başlangıç": 155,
    "Orta Seviye": 120,
    "İleri / Yarışmacı": 92,
    "Master / Yetişkin": 130,
}


@dataclass
class SwimSessionMetrics:
    """Havuz uzunluğuna tam uyumlu yüzme programı mesafe ve süre dağılımı."""

    pool_length_m: int
    total_distance_m: int
    total_laps: int
    warmup_m: int
    drill_m: int
    main_set_m: int
    cooldown_m: int
    estimated_duration_min: int
    intensity_zone: str
    recommended_rest: str

    def to_dict(self) -> Dict[str, object]:
        return asdict(self)


def _round_to_step(val: float, step: int) -> int:
    return max(step, int(round(val / step)) * step)


def calculate_swim_metrics(
    target_distance_m: int,
    pool_length_m: int,
    level: str,
    goal: str,
) -> SwimSessionMetrics:
    """Hedef mesafeyi 25m veya 50m havuz katlarına göre 4 yüzme bölümüne dağıtır."""
    step = 50
    total = max(400, _round_to_step(float(target_distance_m), step))
    ratios = GOAL_RATIOS.get(goal, GOAL_RATIOS["Teknik Gelişim"])

    warmup = _round_to_step(total * ratios["warmup"], step)
    drill = _round_to_step(total * ratios["drill"], step)
    cooldown = _round_to_step(total * ratios["cooldown"], step)
    main_set = total - (warmup + drill + cooldown)

    if main_set < step * 2:
        main_set = step * 2
        total = warmup + drill + main_set + cooldown

    laps = total // pool_length_m
    pace_100m = LEVEL_PACE_SEC_PER_100M.get(level, 125)
    est_min = max(25, round(((total / 100.0) * pace_100m * 1.32) / 60.0))
    zone_info = GOAL_ZONE_INFO.get(goal, GOAL_ZONE_INFO["Teknik Gelişim"])

    return SwimSessionMetrics(
        pool_length_m=pool_length_m,
        total_distance_m=total,
        total_laps=laps,
        warmup_m=warmup,
        drill_m=drill,
        main_set_m=main_set,
        cooldown_m=cooldown,
        estimated_duration_min=est_min,
        intensity_zone=zone_info["zone"],
        recommended_rest=zone_info["rest"],
    )
