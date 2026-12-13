# Derin Öğrenme Mimarileri ve Yapay Arı Kolonisi Optimizasyonu ile Meme Mamografilerinde Lezyon Tespiti

TÜBİTAK 2209-A Üniversite Öğrencileri Araştırma Projeleri Destek Programı kapsamında yürütülen projenin kaynak kodu.

Sistem, mamografilerde **kitle** ve **kalsifikasyon** tespitini tek bir model yerine, meme dokusu yoğunluğuna (ACR A–D) göre uzmanlaşmış modellerle yapar:

```
DICOM ─► ROI çıkarımı ─► CLAHE ─► Yoğunluk sınıflandırma ─► Yoğunluğa özel tespit modeli ─► Kitle / Kalsifikasyon
         (Faster R-CNN)            (YOLO11L-cls, A/B/C/D)    (YOLO11L, tiling, ABC ile ayarlı)
```

1. **ROI çıkarımı:** Faster R-CNN, siyah arka planı ve gereksiz alanları atıp yalnızca memeyi kırpar.
2. **Ön işleme:** Kontrast için CLAHE, veri çoğaltımı için yatay çevirme + 90°'lik rotasyonlar, küçük kalsifikasyonlar kaybolmasın diye %20 örtüşmeli 1024×1024 **tiling**.
3. **Yoğunluk sınıflandırma:** YOLO11L-cls ile ACR A/B/C/D.
4. **Tespit:** Her yoğunluk için ayrı bir YOLO11L dedektörü (yoğun memelerdeki “maskeleme etkisi”ne karşı).
5. **Hiper parametre optimizasyonu:** Yapay Arı Kolonisi (ABC) algoritması, doğrulama F1 skorunu en büyükleyecek şekilde 7 boyutlu uzayda arama yapar.

> ⚠️ Bu yazılım bir araştırma prototipidir. Klinik tanı amacıyla kullanılamaz.

---

## Kurulum

```bash
git clone https://github.com/Fatihcagdas100/Lesion-Detection-w-YOLOv11L.git
cd Lesion-Detection-w-YOLOv11L
python -m venv .venv && .venv\Scripts\activate        # Linux/macOS: source .venv/bin/activate

# GPU için önce CUDA'lı PyTorch (sürümü https://pytorch.org adresinden seçin):
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt
```

`python -c "import torch; print(torch.cuda.is_available())"` komutu `True` döndürmelidir.

## Veri seti

[INbreast](https://doi.org/10.1016/j.acra.2011.09.014) veri seti yeniden dağıtılamadığı için repoda yer almaz. Veri setini edindikten sonra şu şekilde yerleştirin:

```
data/raw/INbreast/
├── AllDICOMs/      20586908_6c613a14b80a8591_MG_R_CC_ANON.dcm ...
├── AllXML/         20586908.xml ...
└── INbreast.csv    (veya INbreast.xls / .xlsx)
```

Farklı bir konum için `configs/config.yaml` içindeki `paths.inbreast_root` değerini değiştirin. XML'deki ROI adlarının sınıflara eşlenmesi `inbreast.classes` altında yapılır (varsayılan: `Mass` → kitle, `Calcification`/`Cluster` → kalsifikasyon).

## Kullanım

Tüm adımlar `main.py` üzerinden, sırasıyla çalıştırılır. Her komut `--set anahtar=değer` ile yapılandırmayı ezebilir.

| # | Komut | Açıklama | Rapor |
|---|---|---|---|
| 1 | `python main.py prepare` | DICOM → 8-bit PNG, XML → lezyon kutuları, CSV → ACR yoğunluğu | 2.1 |
| 2 | `python main.py split` | Hasta bazında, yoğunluğa göre tabakalı %70/15/15 bölme | 2.1 |
| 3 | `python main.py roi-label` | 100 görüntüde memeyi elle kutulama (OpenCV aracı) | 2.1.2 |
| 4 | `python main.py roi-train` | Faster R-CNN ROI modelini eğitme | 2.1.2 |
| 5 | `python main.py roi-crop` | Tüm görüntüleri meme bölgesine kırpma | 2.1.2 |
| 6 | `python main.py density-build` | CLAHE + çevirme/rotasyonlarla yoğunluk veri seti | 2.2 |
| 7 | `python main.py density-train` | YOLO11L-cls eğitimi (Tablo 1) | 2.2 |
| 8 | `python main.py density-eval` | Test seti: doğruluk, makro F1, karışıklık matrisi | 3.1 |
| 9 | `python main.py det-build` | Yoğunluk başına CLAHE + çevirme/rotasyon + tiling veri setleri | 2.1.3, 2.3 |
| 10 | `python main.py det-train` | Yoğunluğa özel YOLO11L eğitimi (Tablo 2) | 2.3 |
| 11 | `python main.py abc` | ABC hiper parametre araması + en iyi parametrelerle nihai eğitim | 2.4 |
| 12 | `python main.py evaluate` | ABC öncesi/sonrası test metrikleri (Tablo 5–8 formatında) | 3.1 |
| – | `python main.py predict --source <dosya/klasör>` | Uçtan uca çıkarım (DICOM veya PNG) | – |

Örnekler:

```bash
# ROI etiketleme: fare ile kutu çiz, ENTER=onayla, c=atla. İlerleme her görüntüde kaydedilir.
python main.py roi-label --mode interactive --n 100
# Alternatif: Otsu ile otomatik öneri üret, data/roi_labels/previews altından kontrol et,
# hatalı olanları elle düzelt
python main.py roi-label --mode auto --n 100
python main.py roi-label --relabel 20586908 20586934

# Sadece D yoğunluğu, 8 GB GPU için daha küçük batch
python main.py det-train --density D --set detection.train.batch=4

# ABC: yoğunluk başına en fazla 60 eğitim, her biri 30 epok
python main.py abc --density A B --set abc.max_evaluations=60 --set abc.eval_train.epochs=30

python main.py evaluate --stages base abc
python main.py predict --source data/raw/INbreast/AllDICOMs/20586908_6c613a14b80a8591_MG_R_CC_ANON.dcm
```

Çıktılar:

- `models/roi/roi_fasterrcnn.pt`, `models/density/best.pt`, `models/detection/{base,abc}/density_{A..D}.pt`
- `models/abc/density_X_best_params.json`: ABC'nin bulduğu parametreler ve yakınsama geçmişi
- `runs/abc/density_X/abc_evaluations.json`: her değerlendirmenin parametreleri ve F1 skoru
- `results/*.md|json`: metrik tabloları, `results/predictions/`: işaretlenmiş görüntüler ve JSON

ABC araması kesintiye uğrarsa aynı komutu tekrar çalıştırın. Değerlendirmeler diskte önbelleğe alınır ve rastgelelik tohumlu olduğu için arama kaldığı yerden devam eder.

### Bütün meme modeli, kalsifikasyon kümeleri ve dış veriyle ön eğitim

Rapordaki karo tabanlı akışın yanında, daha iyi sonuç için şu akış eklendi:

- **Kalsifikasyon kümeleri** (`calcification.mode: cluster`): INbreast her kalsifikasyonu tek tek işaretler. Yakın kalsifikasyonlar (kutular arası boşluk ≤ 5 mm, en az 3 tane ya da radyoloğun "Cluster" ROI'si) tek küme kutusuna birleştirilir. İzole kalsifikasyonlar hedef değildir; değerlendirmede bu bölgelerdeki tahminler yanlış pozitif sayılmaz. CBIS-DDSM ve VinDr-Mammo da kümeyi tek bölge olarak işaretlediği için üç veri seti aynı hedefi kullanır.
- **Bütün meme modeli** (`whole`): ROI kırpımı 1024 px'e küçültülür ve kitle ile kalsifikasyon kümesi bu ölçekte tespit edilir. Karolar 640 px'te kitleleri bölüyordu. `whole.classes` tüm sınıfları kapsıyorsa karo modeli kullanılmaz.
- **Dış veriyle ön eğitim:** CBIS-DDSM (Kaggle JPEG sürümü) ve VinDr-Mammo (PhysioNet, credentialed erişim) INbreast formatına çevrilir. Model önce bu verilerle, ardından INbreast ile ince ayar yapılarak eğitilir. Seçim ve değerlendirme her zaman INbreast val/test ile yapılır.
- **Görüntü düzeyinde FROC** (`froc`): her görüntü bütünüyle taranır. Sınıf başına, görüntü başına yanlış pozitif sayısına karşı duyarlılık raporlanır.

```bash
python main.py prepare && python main.py roi-crop        # kümeler prepare sırasında oluşturulur
python main.py whole-build                               # INbreast, 8 görünüm
python main.py external-cbis --zip data/download/cbis_ddsm/cbis_ddsm.zip
python tools/fetch_vindr.py --user <physionet-kullanıcı-adı>   # yalnızca kutulu görüntüler + 400 normal
python main.py external-vindr
python main.py whole-build --pretrain                    # train: CBIS + VinDr, val/test: INbreast
python main.py whole-train --pretrain                    # -> models/detection/base/whole_pretrain.pt
python main.py whole-train --init models/detection/base/whole_pretrain.pt   # INbreast ince ayar
python main.py froc --split val
```

## ABC (Yapay Arı Kolonisi) optimizasyonu

| Ayar | Değer |
|---|---|
| Koloni | 10 işçi arı (besin kaynağı) + 10 gözcü arı |
| Maksimum çevrim | 100 |
| Limit | 5 (gelişmeyen kaynak terk edilir, kâşif arı rastgele yeni kaynak üretir) |
| Uygunluk | Doğrulama seti F1 = 2PR/(P+R) |
| Arama uzayı | `lr0` 1e-5–1e-2, `lrf` 1e-3–1e-1, `momentum` 0.70–0.95, `weight_decay` 1e-5–1e-2, `dropout` 0–0.5, `box` 0.02–0.5, `cls` 0.2–4.0 |

Komşu çözüm, Karaboga & Basturk (2007)'deki gibi $v_{ij} = x_{ij} + \phi_{ij}(x_{ij} - x_{kj})$, $\phi \in [-1, 1]$ ile üretilir. Arama birim küpte yapılır; `lr0`, `lrf` ve `weight_decay` birkaç büyüklük mertebesine yayıldığı için logaritmik ölçekte taranır.

**Hesaplama bütçesi:** 20 arı × 100 çevrim, her biri bir YOLO11L eğitimi demektir; bu da yoğunluk başına 2000'den fazla eğitim eder. Pratikte `abc.max_evaluations` ile toplam bütçeyi, `abc.eval_train.epochs` / `abc.eval_train.fraction` ile her değerlendirmenin maliyetini sınırlayın. En iyi parametreler bulunduktan sonra nihai model tam epok sayısıyla eğitilir.

## Uygulama notları

- **Hasta bazlı bölme:** Bölme, rotasyon ve tiling'den **önce** ve hasta düzeyinde yapılır. Böylece aynı görüntünün döndürülmüş kopyaları, karoları veya aynı hastanın diğer görüntüsü farklı bölümlere düşmez (veri sızıntısı olmaz). Bölme tüm aşamalarda ortaktır.
- **Veri çoğaltımı:** Diske yazılan çoğaltma (yatay çevirme × 4 rotasyon = 8 görünüm) varsayılan olarak yalnızca train bölümüne uygulanır (`augment.splits`). Val/test orijinal görüntülerle ölçülür; rapordaki veri hacmini birebir üretmek için `augment.splits: [train, val, test]` verin. Eğitim sırasındaki ultralytics çoğaltması mamografiye göre ayarlıdır (`detection.train` altında `hsv_*`, `degrees`, `scale`, `flip*`): gri görüntüde anlamsız renk çoğaltması kapalı, `scale` küçük kalsifikasyonlar kaybolmasın diye 0.25'e düşürüldü.
- **Dış veri ve disk:** `tools/fetch_vindr.py` her DICOM'u indirdikten hemen sonra 2048 px PNG'ye çevirip siler; tüm veri seti (338 GB) yerine yaklaşık 1800 görüntü (~2,6 GB) diske yazılır. `external-cbis` görüntüleri zip içinden okur, zip'i açmaz.
- **Eksik anotasyonlar:** `AllXML` eksikse kök dizine `annotated_ids.txt` (tam sürümde XML'i olan dosya id'leri) koyun. XML'i eksik görüntüler tespit veri setine "lezyonsuz" diye girmez, yoğunluk sınıflandırmasında kullanılmaya devam eder.
- **`dropout`:** Ultralytics'te `dropout` yalnızca sınıflandırma başlığında kullanılır, tespit modellerinde etkisi yoktur. Rapordaki arama uzayına sadık kalmak için listede tutuldu; çıkarmak için `abc.search_space` altından silebilirsiniz.
- **`box` / `cls` aralıkları:** Rapordaki aralıklar (box 0.02–0.5, cls 0.2–4.0) YOLOv5 ölçeğindedir. YOLO11'in varsayılanları `box=7.5`, `cls=0.5`'tir; `box` < 0.5 kutu kaybını DFL ve sınıf kaybına göre çok zayıflatır. Aralıklar `abc.search_space` altından değiştirilebilir.
- **Yoğunluk görüntülerinde kare dolgu:** Ultralytics sınıflandırma ön işlemesi merkezden kare kırptığı için uzun mamografiler kesilir. Bu nedenle görüntüler kareye tamamlanır (`density.pad_to_square`).
- **ROI kırpmada lezyon koruma:** Veri seti oluşturulurken ROI kutusu, etiketli lezyonları dışarıda bırakıyorsa genişletilir (`roi.include_lesions`). Çıkarımda yalnızca model kutusu kullanılır. Model kutu bulamazsa Otsu tabanlı meme maskesine geçilir.
- **Negatif karolar:** Lezyonsuz karolar pozitif karo sayısının `detection.tile.negative_ratio` katı kadar örneklenir, gerisi atılır.
- **Metrikler:** `evaluate` metrikleri rapordaki gibi karo düzeyinde hesaplar. `predict`, karolardaki tahminleri sınıf bazlı NMS ile birleştirip orijinal görüntü koordinatlarına taşır.

## Raporda bildirilen sonuçlar

INbreast test seti, ABC optimizasyonu sonrası (sonuç raporu, Tablo 5–8). Bu değerler raporda bildirilen değerlerdir; aynı sayıları üretmek için yukarıdaki adımlar ve donanım/bütçe ayarları gerekir.

| Yoğunluk | Kesinlik | Duyarlılık | F1 | mAP@50 | mAP@50-95 |
|---|---|---|---|---|---|
| A | 0.910 | 0.879 | 0.894 | 0.929 | 0.712 |
| B | 0.885 | 0.791 | 0.835 | 0.867 | 0.621 |
| C | 0.989 | 0.940 | 0.964 | 0.972 | 0.911 |
| D | 0.750 | 0.728 | 0.738 | 0.724 | 0.499 |

Yoğunluk sınıflandırıcı (YOLO11L-cls): %92 F1.

## Proje yapısı

```
configs/config.yaml        tüm yollar ve hiper parametreler
main.py                    komut satırı arayüzü
src/mammo/
  inbreast.py              DICOM/XML/CSV okuma, PNG + metadata.json
  splits.py                hasta bazlı tabakalı bölme
  roi.py                   etiketleme aracı, Faster R-CNN eğitim/çıkarım, kırpma
  preprocess.py            CLAHE, rotasyon (görüntü + kutu), kırpma geometrisi
  tiling.py                örtüşmeli karolama, YOLO etiketleri
  density.py               yoğunluk veri seti, YOLO11L-cls eğitim/değerlendirme
  detection.py             tespit veri setleri, YOLO11L eğitim/değerlendirme
  abc_optimizer.py         genel ABC algoritması (önbellekli, devam ettirilebilir)
  hpo.py                   ABC + YOLO11L uygunluk fonksiyonu
  pipeline.py              uçtan uca çıkarım ve görselleştirme
tests/                     birim testler + sentetik INbreast üreticisi
```

Testler ve kurulum kontrolü:

```bash
python -m pytest
# Gerçek veri olmadan tüm pipeline'ı denemek için sahte bir INbreast klasörü üretilebilir:
python tests/make_synthetic_inbreast.py data/raw/INbreast_synthetic
```

## Kaynakça

- Moreira, I. C. ve ark. (2012). INbreast: toward a full-field digital mammographic database. *Academic Radiology*, 19(2), 236–248.
- Karaboga, D., & Basturk, B. (2007). A powerful and efficient algorithm for numerical function optimization: artificial bee colony (ABC) algorithm. *Journal of Global Optimization*, 39(3), 459–471.
- Ren, S. ve ark. (2015). Faster R-CNN: Towards real-time object detection with region proposal networks. *NeurIPS*.
- Jocher, G., Qiu, J., & Chaurasia, A. (2024). Ultralytics YOLO11.
- Ribli, D. ve ark. (2018). Detecting and classifying lesions in mammograms with deep learning. *Scientific Reports*, 8, 4165.
- Zuiderveld, K. (1994). Contrast limited adaptive histogram equalization. *Graphics Gems IV*, 474–485.

## Lisans

Kod [MIT lisansı](LICENSE) ile dağıtılır. INbreast veri seti bu lisansa dahil değildir; kendi kullanım koşullarına tabidir. Ultralytics YOLO11 AGPL-3.0 lisanslıdır; eğitilmiş modelleri ticari amaçla dağıtmadan önce Ultralytics lisans koşullarını kontrol edin.
