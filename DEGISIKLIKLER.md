# Değişiklikler — `claude-duzeltmeler` dalı

Bu dal `main`'deki `6e1ba86` commit'inden ("Update notebook with training setup and experiment 1") açıldı.
`main`'e dokunulmadı. Buradaki değişiklikler grup onaylarsa pull request ile birleştirilebilir.

## `CMP4509_LabelSmoothing.ipynb` (eğitim notebook'u)

Eğitim mantığı **değişmedi**: model (ResNet-56), kayıp fonksiyonu (label smoothing + ×3 çarpan),
optimizer (Nesterov SGD), öğrenme oranı takvimi, gradient clipping, veri ayrımı ve tüm hiperparametreler aynı.
Değişiklikler yalnızca notebook'un çalışma şeklini ilgilendiriyor.

| # | Değişiklik | Neden |
|---|---|---|
| 1 | 40k/10k eğitim/doğrulama ayrımını yapan hücre DataLoader hücresinin **önüne** taşındı. | DataLoader hücresi `val_dataset`'i kullanıyordu ama bu değişken daha sonraki bir hücrede tanımlanıyordu. Proje notebook'un yukarıdan aşağı hatasız çalışmasını şart koşuyor. |
| 2 | `train_model` artık aynı (α, seed) koşusunun **en son checkpoint'inden otomatik devam ediyor**. | Colab bağlantısı koparsa 64.000 adımlık koşu baştan başlıyordu. Checkpoint'ler kaydediliyordu ama hiç geri yüklenmiyordu. |
| 3 | Bitmiş bir koşunun son checkpoint'i (step 64000) varsa model **yeniden eğitilmeden yükleniyor**. | Notebook baştan sona tekrar çalıştırılınca saatler süren eğitimler tekrarlanmasın. |
| 4 | Eğitim geçmişi `results/history_alpha{α}_seed{seed}.json` olarak da kaydediliyor; doğrulama adımları `val_step` olarak tutuluyor. | Grafikler ve analiz için geçmiş, checkpoint açmadan okunabilsin. |
| 5 | Log satırına hız (it/s) ve kalan süre tahmini eklendi. | Koşuların ne kadar süreceğini planlayabilmek için. |
| 6 | `train_model`'e `total_steps`, `resume`, `save` parametreleri eklendi; 1 adımlık test `resume=False, save=False` ile çalışıyor. | Eski test `..._step1.pth` diye gerçek checkpoint klasörüne dosya yazıyordu ve global `TOTAL_STEPS` değişkenini değiştiriyordu. |
| 7 | Sondaki "BASELINE TRAINING" hücresi tek bir **koşu listesi** (`RUNS`) hücresiyle değiştirildi. Varsayılan: tüm α × seed kombinasyonları. | Koşuları farklı Colab hesaplarına bölebilmek için: her oturumda sadece `RUNS = [(0.1, 42)]` gibi o oturumun koşusu yazılır. |

### Uyumluluk
- Checkpoint dosya adları ve içeriği aynı formatta: `main`'de başlatılmış koşuların (ör. α = 0, seed 42) checkpoint'leri bu sürümle devam ettirilebilir ve yüklenebilir.
- Devam eden bir koşuda veri sırası, kesintisiz bir koşudakiyle birebir aynı olmaz (veri yükleyicinin rastgele durumu checkpoint'te yok). Raporda "kesintiden sonra devam edildi" diye belirtilmesi yeterli.
- Devam noktası olarak yalnızca 5.000'in katı olan adımlar ya da son adım kabul ediliyor; eski 1 adımlık test dosyası (`..._step1.pth`) yok sayılıyor.

### Test
Notebook, gerçek veri yerine aynı boyutlarda sahte CIFAR-100 verisiyle CPU üzerinde yukarıdan aşağı çalıştırıldı.
Ayrıca şunlar denendi: 10 adımlık koşu → son checkpoint silinip devam → bitmiş koşunun yüklenmesi → `RUNS` hücresi. Hepsi beklendiği gibi çalıştı.
Gerçek GPU eğitimi bu testin parçası değildi.

## `CMP4509_Analysis.ipynb` (yeni analiz notebook'u)
Eğitim yapmaz; Drive'daki bitmiş koşuların son checkpoint'lerini (`..._step64000.pth`) okur. Hangi koşular hazırsa onlarla çalışır, eksikleri "missing" diye listeler.

| Bölüm | Ne üretir | Dosya |
|---|---|---|
| Metrikler | Her koşu için test doğruluğu, NLL, ECE (15 bin); doğrulama setinde temperature scaling ile T, ölçeklenmiş NLL/ECE (ikisi de özet tabloda). α başına ortalama ± std | `results/metrics_per_run.csv`, `results/metrics_summary.csv` |
| Deney 2 | Reliability diagram: α = 0, α = 0 + temperature scaling, α = 0.05 | `plots/exp2_reliability_diagrams.png` |
| Deney 1 | Makaledeki yöntem (Sec. 2): beaver / dolphin / otter şablonlarından geçen düzleme ortonormal taban, sondan bir önceki katman aktivasyonlarının izdüşümü; α = 0 ve 0.1, eğitim ve test görüntüleri | `plots/exp1_penultimate_projection.png` |
| Deney 1 (sayısal) | Sınıf içi uzaklık / sınıf merkezleri arası uzaklık oranı (64 boyutta ve 2B izdüşümde; 3 sınıf ve 100 sınıf). Düşük = daha sıkı kümeler | `results/exp1_tightness_*.csv` |
| Eğitim eğrileri | Doğrulama doğruluğu – adım | `plots/training_curves.png` |

- Başka bir Google hesabında eğitilmiş koşular için o hesabın `checkpoints` klasörü paylaşılıp yolu `CHECKPOINT_DIRS` listesine eklenir.
- Eğitim notebook'undaki model tanımı ve veri ayrımı (generator seed 42, 40k/10k) birebir kopyalandı; notebook tek başına çalışır.
- Test: sahte CIFAR-100 verisi ve 10 adımlık iki test checkpoint'i (α = 0 ve 0.1) ile CPU'da baştan sona çalıştırıldı; tüm tablolar ve grafikler üretildi.

## Diğer eklenenler
- `SONUCLAR.md`: α = 0.1 koşularının (seed 42, 123, 2026) doğrulama sonuçları, her 4.000 adımda; ortalama ± std.
- `report/`: raporun LaTeX kaynağı (ders şablonu), `references.bib` ve eğitim eğrisi grafiği (`figures/make_training_curves.py` ile üretiliyor). Taslak: turuncu `\todo{...}` alanları α = 0 ve α = 0.05 sonuçları gelince doldurulacak.
- `requirements.txt`: analiz notebook'u için `pandas` eklendi.
- `README.md`: iki notebook, koşuların hesaplara bölünmesi, checkpoint'ten devam ve sonuç dosyaları anlatıldı.
