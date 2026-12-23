# KulaçBİLGE — Yüzücüler İçin BİLGE Tabanlı Kişisel Yüzme Programı ve Stil Gelişim Asistanı

> **Çukurova Üniversitesi – Kozan Meslek Yüksekokulu**  
> Bilgisayar Teknolojileri Bölümü – Bilgisayar Programcılığı Programı  
> **BL237 – Yapay Zeka Uygulamaları Dersi Final Projesi**  
> **Öğrenci:** Cemre Burç (`2025688603`)  
> **Model:** TÜBİTAK BİLGEM `BILGEM-AI/Bilge-9B-base` *(4-bit NF4 — Built with Bilge)*

---

## 1. Proje Özeti

**KulaçBİLGE**, başlangıç seviyesinden yarışmacı ve yetişkin (master) yüzücülere kadar her seviyedeki yüzücünün kendi havuz uzunluğuna (25m / 50m), stiline (*Serbest, Sırtüstü, Kurbağalama, Kelebek, Karışık*) ve hedefine uygun kişiselleştirilmiş yüzme programları oluşturmasını; ayrıca yüzerken karşılaştığı stil/teknik sorunlar için kök neden ve düzeltici dril önerileri almasını sağlayan **TÜBİTAK BİLGEM `BILGEM-AI/Bilge-9B-base`** tabanlı bir yapay zekâ uygulamasıdır.

---

## 2. Özgün Değer ve Hibrit Mimari

Büyük dil modelleri tek başına toplam mesafe aritmetiğinde ve 25m/50m kulvar katlarında hata yapabilir. Ayrıca `BILGEM-AI/Bilge-9B-base` sohbet değil temel (metin tamamlama) bir modeldir. **KulaçBİLGE** bu iki teknik zorluğu üç katmanlı özgün mimariyle çözer:

1. **Deterministik Yüzme Metrik Motoru (`swim_metrics.py`):** Hedef toplam mesafeyi yüzme hedefine (*Teknik Gelişim, Aerobik Dayanıklılık, Sürat ve Tempo, Yarış Hazırlık, Aktif Toparlanma*) ve havuz uzunluğuna göre kesin 50m katları halinde **Isınma / Teknik Dril / Ana Set / Soğuma** olarak paylaştırır; tahmini süre ve EN1–SP1 yoğunluk bölgesini hesaplar.
2. **4-bit NF4 Kuantizasyon (`bilge_client.py`):** 9 milyar parametreli `BILGEM-AI/Bilge-9B-base` modeli `bitsandbytes` 4-bit NF4 çift kuantizasyon ile Tesla T4 GPU'da yalnızca **5.98 GB VRAM** kullanarak kararlı biçimde çalışır.
3. **Rehberli Alan Doldurma (Guided Slot-Filling — `swim_ai.py`):** Her bölüm için kesin `Nx50m` önek çıpası, özel Türkçe Few-Shot yüzme şablonları ve özel `StoppingCriteria` kullanılarak tablo/başlık kayması olmadan yapılandırılmış yüzme kartı ve stil analizi üretilir.

![KulaçBİLGE Sistem Mimarisi](docs/mimari.png)

---

## 3. Klasör Yapısı

```text
.
├── KulacBILGE_Colab.ipynb      # Google Colab'de tek tıkla çalışan eksiksiz defter
├── src/
│   ├── __init__.py
│   ├── bilge_client.py         # 4-bit NF4 BILGEM-AI/Bilge-9B-base istemcisi ve StoppingCriteria
│   ├── swim_metrics.py         # Havuz uzunluğu, mesafe dağılımı ve tempo bölgesi hesaplayıcı
│   ├── swim_ai.py              # Kişisel yüzme programı ve stil analizi Guided Slot-Filling motoru
│   ├── run_evaluation.py       # 12 yüzme senaryosu testi ve 3 Matplotlib grafik üreticisi
│   └── ui_gradio.py            # 3 sekmeli Gradio yüzücü arayüzü
├── data/
│   └── test_scenarios.json     # 6 kişisel yüzme programı + 6 stil gelişim test senaryosu
├── docs/
│   └── mimari.png              # Sistem mimarisi diyagramı
├── screenshots/                # Gerçek Colab & Gradio ekran görüntüleri ve test grafikleri
├── requirements.txt
└── README.md
```

---

## 4. Kurulum ve Google Colab'de Çalıştırma

1. [BILGEM-AI/Bilge-9B-base](https://huggingface.co/BILGEM-AI/Bilge-9B-base) model sayfasında TÜBİTAK Bilge Community License 1.0 koşullarını onaylayın ve Hugging Face `Read` token oluşturun.
2. `KulacBILGE_Colab.ipynb` dosyasını [Google Colab](https://colab.research.google.com/) üzerinde açın ve **Çalışma zamanı -> T4 GPU** seçin.
3. `HF_TOKEN` anahtarınızı Colab **Secrets (Anahtar)** bölümüne ekleyin (kodda kesinlikle gizli anahtar tutulmaz).
4. Hücreleri sırasıyla çalıştırarak 12 yüzme senaryosunu test edin, 3 grafiği kaydedin ve Gradio web arayüzünü başlatın.

---

## 5. Kullanılan Kütüphaneler

| Bileşen | Kütüphane / Model | Amaç |
|---|---|---|
| Büyük Dil Modeli | `BILGEM-AI/Bilge-9B-base` | Türkçe yüzme seti, dril ve stil analizi üretimi |
| Derin Öğrenme & 4-bit | `torch`, `transformers>=5.5,<5.25`, `bitsandbytes>=0.46.1`, `accelerate` | Tesla T4 üzerinde 5.98 GB VRAM ile 4-bit NF4 çıkarım |
| Web Arayüzü | `gradio>=5.0` | 3 sekmeli etkileşimli yüzücü arayüzü |
| Veri & Grafik | `pandas`, `matplotlib`, `huggingface-hub` | 12 senaryo değerlendirmesi ve 3 analiz grafiği |

---

## 6. 12 Test Senaryosu Gerçek Değerlendirme Özeti (Tesla T4 GPU)

- **Toplam Senaryo:** `12` *(6 Kişisel Yüzme Programı + 6 Stil Tekniği Analizi)*
- **Yapısal Format Başarısı:** **`12 / 12 (%100.0)`**
- **Ortalama BİLGE Yanıt Süresi:** `39.10 sn` | **Ortalama Üretim Hızı:** `3.57 token/sn`
- **Maksimum GPU VRAM Kullanımı:** **`5.98 GB`** *(15 GB T4 sınırı içinde sabit)*

| ID | Mod | Senaryo | Stil | Mesafe | Uyum | Süre (sn) | Hız (tok/sn) |
|---|---|---|---|---:|---|---:|---:|
| Y01 | Yüzme Programı | Başlangıç Yüzücü - Serbest Stil Teknik (25m) | Serbest | 800 m | Başarılı | 44.02 | 3.16 |
| Y02 | Yüzme Programı | Orta Seviye Yüzücü - Sırtüstü Dayanıklılık (25m) | Sırtüstü | 1600 m | Başarılı | 44.87 | 3.08 |
| Y03 | Yüzme Programı | Yarışmacı Yüzücü - Kelebek Sürat ve Tempo (50m) | Kelebek | 2400 m | Başarılı | 41.34 | 2.73 |
| Y04 | Yüzme Programı | Yetişkin Master Yüzücü - Serbest Aerobik (25m) | Serbest | 1500 m | Başarılı | 40.63 | 2.58 |
| Y05 | Yüzme Programı | Yarışmacı Yüzücü - Karışık (IM) Yarış Hazırlık (50m) | Karışık (IM) | 3000 m | Başarılı | 66.87 | 4.52 |
| Y06 | Yüzme Programı | Yorgunluk Sonrası Aktif Toparlanma Yüzüşü (25m) | Kurbağalama | 1200 m | Başarılı | 49.72 | 3.44 |
| Y07 | Stil Analizi | Serbestte Baş Kaldırma ve Kalça Batması | Serbest | — | Başarılı | 29.87 | 3.85 |
| Y08 | Stil Analizi | Serbestte Kolun Orta Hattı Geçmesi | Serbest | — | Başarılı | 30.06 | 3.89 |
| Y09 | Stil Analizi | Kurbağalamada Kayma Fazı Eksikliği | Kurbağalama | — | Başarılı | 30.76 | 3.97 |
| Y10 | Stil Analizi | Sırtüstünde Dizlerin Sudan Çıkması | Sırtüstü | — | Başarılı | 31.75 | 4.13 |
| Y11 | Stil Analizi | Kelebekte Geç Nefes ve Bel Çökmesi | Kelebek | — | Başarılı | 28.97 | 3.69 |
| Y12 | Stil Analizi | Takla Dönüşte Duvara Yakın Kalma | Serbest | — | Başarılı | 30.32 | 3.79 |

---

## 7. Uygulama Ekran Görüntüleri ve Performans Grafikleri

### Kişisel Yüzme Programı Oluşturucu (Gradio Sekme 1)
![Yüzme Programı Oluşturucu](screenshots/01_yuzme_programi.png)

### Stil ve Teknik Gelişim Analizi (Gradio Sekme 2)
![Stil ve Teknik Gelişim Analizi](screenshots/02_stil_analizi.png)

### 12 Senaryo Değerlendirme Tablosu ve Grafikler
![12 Test Senaryosu Tablosu](screenshots/03_test_tablosu.png)

![Grafik 1: Bölüm Bazlı Mesafe Dağılımı](screenshots/grafik_1_mesafe_dagilimi.png)

![Grafik 2: Yanıt Süresi ve Token Üretim Hızı](screenshots/grafik_2_hiz_performans.png)

![Grafik 3: Çıktı Uzunluğu ve GPU VRAM Kararlılığı](screenshots/grafik_3_token_vram_profili.png)

---

## 8. Lisans ve Atıf

Bu proje **TÜBİTAK BİLGEM** tarafından geliştirilen **`BILGEM-AI/Bilge-9B-base`** modelini kullanmaktadır (**Built with Bilge** — *TÜBİTAK Bilge Community License 1.0*).
