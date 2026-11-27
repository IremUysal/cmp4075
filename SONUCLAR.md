# Eğitim sonuçları

## α = 0.1, seed 42 — ResNet-56, CIFAR-100

- Hesap: İlgın Mutluer (mutluerilgin@gmail.com), Colab Pro, T4 GPU
- Kod: `claude-duzeltmeler` dalındaki `CMP4509_LabelSmoothing.ipynb`, `RUNS = [(0.1, 42)]`
- Süre: 27 Kasım 2026, ~15:15 – 16:50 (64.000 adım, 11,1 it/s)
- Son model: İlgın'ın Drive'ı → `CMP4509_LabelSmoothing/checkpoints/resnet56_alpha0.1_seed42_step64000.pth`
- Eğitim günlüğü: `CMP4509_LabelSmoothing/results/history_alpha0.1_seed42.json`

Doğrulama seti (eğitim setinden ayrılan 10.000 resim). Kayıp, düz cross-entropy (×3 çarpansız, yumuşatılmamış etiketlerle).

| Adım | Doğruluk (%) | Kayıp | Öğrenme oranı |
|---:|---:|---:|---:|
| 4.000 | 51,16 | 1,8287 | 0,1 |
| 8.000 | 55,67 | 1,6714 | 0,1 |
| 12.000 | 59,41 | 1,5719 | 0,1 |
| 16.000 | 59,14 | 1,5872 | 0,1 |
| 20.000 | 58,00 | 1,6410 | 0,1 |
| 24.000 | 61,06 | 1,5464 | 0,1 |
| 28.000 | 61,58 | 1,5390 | 0,1 |
| 32.000 | 62,13 | 1,5146 | 0,1 → 0,01 |
| 36.000 | 68,79 | 1,2857 | 0,01 |
| 40.000 | **68,84** | **1,3080** | 0,01 |
| 44.000 | 67,88 | 1,3430 | 0,01 |
| 48.000 | 67,98 | 1,3615 | 0,01 → 0,001 |
| 52.000 | 68,62 | 1,3449 | 0,001 |
| 56.000 | 68,71 | 1,3476 | 0,001 |
| 60.000 | 68,34 | 1,3555 | 0,001 |
| **64.000 (son)** | **68,62** | **1,3580** | 0,001 |

Son eğitim kaybı (×3 çarpanlı, yumuşatılmış hedeflerle): 2,6830.

Not: En düşük doğrulama kaybı 36.000. adımda (1,2857). Sonrasında kayıp hafifçe artarken doğruluk ~%68,5 civarında sabit kalıyor.

## α = 0.1, seed 123 — aynı model, veri ve ayarlar; yalnızca seed farklı

- Hesap: İlgın Mutluer, Colab Pro, T4 (aynı oturum)
- Süre: 27 Kasım 2026, ~16:59 – 18:35 (64.000 adım, 11,1–11,2 it/s)
- Son model: `checkpoints/resnet56_alpha0.1_seed123_step64000.pth`; günlük: `results/history_alpha0.1_seed123.json`

| Adım | seed 42 doğruluk / kayıp | seed 123 doğruluk / kayıp |
|---:|---|---|
| 4.000 | 51,16 / 1,8287 | 49,29 / 1,8808 |
| 8.000 | 55,67 / 1,6714 | 55,42 / 1,7128 |
| 12.000 | 59,41 / 1,5719 | 59,02 / 1,5663 |
| 16.000 | 59,14 / 1,5872 | 57,77 / 1,6526 |
| 20.000 | 58,00 / 1,6410 | 60,24 / 1,5216 |
| 24.000 | 61,06 / 1,5464 | 59,19 / 1,6117 |
| 28.000 | 61,58 / 1,5390 | 60,14 / 1,5767 |
| 32.000 | 62,13 / 1,5146 | 58,54 / 1,6908 |
| 36.000 | 68,79 / 1,2857 | 68,31 / 1,2841 |
| 40.000 | 68,84 / 1,3080 | 68,24 / 1,3114 |
| 44.000 | 67,88 / 1,3430 | 67,64 / 1,3511 |
| 48.000 | 67,98 / 1,3615 | 67,70 / 1,3672 |
| 52.000 | 68,62 / 1,3449 | 68,00 / 1,3525 |
| 56.000 | 68,71 / 1,3476 | 68,14 / 1,3527 |
| 60.000 | 68,34 / 1,3555 | 68,11 / 1,3522 |
| **64.000 (son)** | **68,62 / 1,3580** | **68,39 / 1,3524** |

Son eğitim kaybı (×3, yumuşatılmış hedefler): seed 42 = 2,6830, seed 123 = 2,6899.

### α = 0.1 özeti (2 seed, ortalama ± standart sapma)
- Son doğrulama doğruluğu: **%68,51 ± 0,16**
- Son doğrulama kaybı: **1,3552 ± 0,0040**
- En yüksek doğrulama doğruluğu: %68,84 (seed 42, 40k) ve %68,31 (seed 123, 36k)
- İki seed'de de aynı desen: 32.000. adımdaki öğrenme oranı düşüşünde ~6–10 puanlık sıçrama, en düşük doğrulama kaybı 36.000. adımda (1,286 / 1,284), sonra hafif artış.

## α = 0.1, seed 2026 — aynı model, veri ve ayarlar; yalnızca seed farklı

- Hesap: İlgın Mutluer, Colab Pro, T4 (aynı oturum)
- Süre: 27 Kasım 2026, ~18:51 – 20:27 (64.000 adım, ~11,0 it/s)
- Son model: `checkpoints/resnet56_alpha0.1_seed2026_step64000.pth`; günlük: `results/history_alpha0.1_seed2026.json`
- Son eğitim kaybı (×3, yumuşatılmış hedefler): 2,6862

| Adım | seed 42 | seed 123 | seed 2026 |
|---:|---|---|---|
| 4.000 | 51,16 / 1,8287 | 49,29 / 1,8808 | 52,57 / 1,7627 |
| 8.000 | 55,67 / 1,6714 | 55,42 / 1,7128 | 57,54 / 1,5840 |
| 12.000 | 59,41 / 1,5719 | 59,02 / 1,5663 | 59,25 / 1,5250 |
| 16.000 | 59,14 / 1,5872 | 57,77 / 1,6526 | 61,61 / 1,4535 |
| 20.000 | 58,00 / 1,6410 | 60,24 / 1,5216 | 60,27 / 1,5330 |
| 24.000 | 61,06 / 1,5464 | 59,19 / 1,6117 | 60,98 / 1,5282 |
| 28.000 | 61,58 / 1,5390 | 60,14 / 1,5767 | 62,17 / 1,4895 |
| 32.000 | 62,13 / 1,5146 | 58,54 / 1,6908 | 60,16 / 1,5714 |
| 36.000 | 68,79 / 1,2857 | 68,31 / 1,2841 | 69,01 / 1,2355 |
| 40.000 | 68,84 / 1,3080 | 68,24 / 1,3114 | 68,90 / 1,2726 |
| 44.000 | 67,88 / 1,3430 | 67,64 / 1,3511 | 68,87 / 1,3051 |
| 48.000 | 67,98 / 1,3615 | 67,70 / 1,3672 | 68,20 / 1,3216 |
| 52.000 | 68,62 / 1,3449 | 68,00 / 1,3525 | 68,72 / 1,3097 |
| 56.000 | 68,71 / 1,3476 | 68,14 / 1,3527 | 68,78 / 1,3233 |
| 60.000 | 68,34 / 1,3555 | 68,11 / 1,3522 | 68,75 / 1,3209 |
| **64.000 (son)** | **68,62 / 1,3580** | **68,39 / 1,3524** | **68,95 / 1,3193** |

(Her hücre: doğrulama doğruluğu % / doğrulama kaybı)

### α = 0.1 özeti — 3 seed (42, 123, 2026), ortalama ± standart sapma (n−1)
- Son doğrulama doğruluğu: **%68,65 ± 0,28**
- Son doğrulama kaybı: **1,3433 ± 0,0209**
- Son eğitim kaybı (×3): 2,6864 ± 0,0035 (2,6830 / 2,6899 / 2,6862)
- En yüksek doğrulama doğruluğu: %68,84 (s42, 40k), %68,31 (s123, 36k), %69,01 (s2026, 36k)
- En düşük doğrulama kaybı üç seed'de de 36.000. adımda: 1,2857 / 1,2841 / 1,2355

## Ön karşılaştırma: α = 0 (ekip arkadaşının koşusu, aynı seed 42, aynı kod ve ayarlar)
`main` dalındaki notebook çıktısından, aynı adımlar:

| Adım | α = 0 doğruluk / kayıp | α = 0.1 doğruluk / kayıp |
|---:|---|---|
| 4.000 | 48,61 / 1,9576 | 51,16 / 1,8287 |
| 8.000 | 55,90 / 1,7042 | 55,67 / 1,6714 |
| 12.000 | 57,77 / 1,6409 | 59,41 / 1,5719 |
| 16.000 | 58,39 / 1,6843 | 59,14 / 1,5872 |

Yalnızca eğitimin ilk çeyreği ve tek seed; kesin sonuç için α = 0'ın tamamı ve analiz notebook'u gerekiyor.
