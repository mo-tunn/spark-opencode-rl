# Kaggle görev kalibrasyonu ve L40S verimi

3 Aralık 2026. Kaggle CLI’da haftalık GPU kotasının **26,03 saati** kullanılabilir görünüyordu; bu tarihsel bir ölçümdür. Eski GPU preflight notebook’u `COMPLETE` durumunda, fakat ürettiği receipt BF16 GPU ve izolasyon kapılarını geçmedi. Üç replay notebook sürümü `ERROR` ile bitti. Kullanıcı mevcut Kaggle donanımının **2×T4** olduğunu düzeltti. NVIDIA tablosunda T4 compute capability 7.5, L4/L40S ise 8.9; T4 hedef BF16 Tensor Core yolunu sağlamıyor. Eski Kaggle metadata’sında `enable_gpu=false`, receipt’te `gpu=null` olduğundan bu artifacts gerçek T4 runtime’ını da kanıtlamıyor. WSL’deki sentetik probe aynı OpenCode sürümüyle ayrı agent ve verifier izolasyonunu doğruladı; Kaggle bağlantısını doğrulamadı. Bu incelemede GPU işi başlatılmadı.

## Modal ölçümleri

| Ölçüm | `train-20261203i` | `train-20261203j` |
|---|---:|---:|
| Worker süresi | 55 dk 29 sn | 7 dk 48 sn |
| Ortalama NVML GPU kullanımı | %31,2 | %46,8 |
| Sıfır GPU kullanımı bildiren örnekler | %14,9 | %11,4 |
| Tepe GPU kullanımı | %100 | %100 |
| Ortalama / tepe VRAM | 11,69 / 12,23 GiB | 11,66 / 13,65 GiB |
| Ortalama / tepe GPU gücü | 146,9 / 351,2 W | 135,4 / 326,2 W |
| Puanlanan deneme | 30/38 | 2/4 |
| Etkin loss tokenı | 6.653 | 0 |
| Güncelleme | 2 | 0 |
| CLI’da yayımlanan worker + sandbox harcaması | $2,34789 | $0,36106 |

`03j` için 44 NVML örneği yaklaşık 3–430. saniyeleri kapsıyor. İlk 30 saniye çıkarıldığında GPU kullanım ortalaması %50,2. Tepe VRAM, yaklaşık 45 GiB görünür belleğin %30,3’ü. NVML GPU kullanımı kernel çalıştırma süresini örnekler ve tek başına Tensor Core veya bellek bant genişliği doygunluğunu ölçmez.

Son koşunun dört dış rollout slotu vardı. Son artefaktlarda 31 model çağrısının 26’sı fiziksel batch 2, beşi batch 1 kullandı ve batch 4 görülmedi. İki geçerli rollout’taki 3.267 çıktı tokenı üzerinden hesaplanan üretim servis hızı 44,35 tok/s; önceki koşunun puanlanan çıktılarında aynı hesap 14,27 tok/s. Kuyruk süresi de dahil edildiğinde hızlar 24,25 ve 8,42 tok/s. Bu karşılaştırma farklı görevleri, farklı koşu uzunluklarını ve puanlanmış rollout alt kümelerini kapsıyor. Ayrı eşli model profili 22,06 → 45,46 tok/s ölçtü. Hiçbiri uçtan uca optimizer hızını ölçmez.

Son koşu ilk grubunu tamamlamadan durduruldu. İki geçerli ödül 0 ve 1’di; bir deneme replay’den, biri eksik capture’dan elendi. Başarısız girişimlerin ikisinde de ham kayıtta ajan timeout’u var. Dört denemede model çağrısı kuyruğu toplamları episode başına 18–191 saniye aralığında; bu süreler eşzamanlı olabilir. İki puanlanan episode için OpenEnv’in bildirdiği süreler 91 ve 188 saniye, tüm rollout süreleri 342 ve 348 saniye. Son kayıtta aradaki farkı bileşenlerine ayıracak faz telemetrisi yok. Önceki koşu yaklaşık 7.196 etkin loss tokenı/GPU saati ve 2.834 token/posted USD verdi. Son koşudan sürdürülebilir bir loss tokenı/GPU saati veya dolar hızlanması çıkarılamaz.

## Modal kredisini koruyan kalibrasyon

Görev zorluğu kalibrasyonu optimizer çalıştırmadan yapılabilir. Laptop, log birleştirme ve train-only aday havuzu hazırlığı için uygundur; tam model taraması için 4 GiB VRAM’i yetersizdir. Pinned 1,724,405,248 parametreli modelin FP16 ağırlıkları yaklaşık 3.45 GB (3.21 GiB) tutar; 16 GB T4 üzerinde batch-one inference makul görünür, fakat Spark model yüklemesi, uzun context/KV cache ve peak VRAM kısa smoke ile doğrulanmalıdır. Kaggle’da tek T4 üzerinde FP16 keşif taraması yapılabilir; bu projenin tek-GPU kuralı nedeniyle ikinci kart aynı koşuda kullanılmaz ve iki kartın belleği birleşik değildir. Tamamlanmış/verifier-puanlı sonuçlar görev zorluğu tahminine girer; replay paritesi ayrı kaydedilir. Bu FP16 sonuçlar BF16 hedef rejimi için kesin etiket veya parity kanıtı değildir, fakat mixed görevleri bulup eğitimde yeniden kontrol etmek için yararlı önceliklendirme sağlar. Timeout ve altyapı hataları ödül tahmininden ayrı tutulur. Güvenilir OpenCode→inference→verifier→trace turu da Kaggle-Jupyter ile WSL arasında henüz doğrulanmadı. [Kaggle Notebooks](https://www.kaggle.com/docs/notebooks) · [NVIDIA CUDA compute capability](https://developer.nvidia.com/cuda/gpus)

Kalibrasyonda verifier sonucu, capture bütünlüğü ve optimizer replay paritesi ayrı alanlar olarak tutulur. Hedef çalışma için donmuş policy ve OpenCode ayarları aynı tutulur, yalnızca train split kullanılır. Doğrulanmış verifier sonucu görev zorluğunu tahmin etmeye yarar. Sonuçta oluşan kayıtlar L40S eğitimde tüketilecek rollout olarak kullanılmaz. Kaggle üzerinde önceden yakalanmış trace’lerle replay tanısı ayrıca çalıştırılabilir; L40S gerçek loss forward ve batch profili için son kabul ölçümü Modal’da yapılır.

### Önceki L4 süre varsayımları — T4×2 için geçersiz

Modal’da episode başına ortalama süre önceki koşuda 2,63 dk, son kısa koşuda 5,77 dk idi. Önceki 3–7 dk/rollout, %10–25 teknik ret ve 20–45 dk smoke tahminleri L4 varsayımına dayanıyordu; T4 için geçerli değildir. T4 FP16 tarama süresi, model/context belleği ve Kaggle-WSL bağlantısı henüz ölçülmedi. Önce tek T4’te bir görev/dört seed smoke yapıp süreyi ve peak VRAM’i ölçelim; bu smoke FP16 keşif yolunu doğrular, BF16 uygunluğunu değil.

| Aşama | Eski L4 varsayımı | T4×2 durumu |
|---|---|---:|
| İlk uçtan uca smoke | 1 görevde 4 seed, yükleme ve doğrulama: 20–45 dk | Ölçülmedi; önce FP16 smoke gerekir |
| İlk kalibrasyon | 12 görevde dörder geçerli sonuç: 3–8 saat | FP16 tarama süresi ölçülmedi; BF16 sonucu değildir |
| Daha geniş ilk tarama | 20 görevde dörder geçerli sonuç: 5–13 saat | Tahmin yok; eski tahmin geçersiz |
| Seçici ikinci geçiş | Önceki taramadaki 4–8 göreve dörder ek geçerli sonuç: 1–5 saat ek | Tahmin yok; eski tahmin geçersiz |

T4 FP16 smoke’unda ayrı ayrı GPU servis süresi, Jupyter bağlantısı, OpenCode, verifier ve tam deneme süresi ölçülürse yalnızca keşif taraması için yeni bir tahmin yapılabilir. Bu süreler BF16 kalibrasyon tahmini yerine geçmez. Sonraki Modal eğitiminde ana karar ölçütü tam grup ve karma ödül oranıyla birlikte **dolar başına etkin loss tokenı** olur. Böylece GPU kullanımındaki yükselişin gerçek update’e dönüşüp dönüşmediği izlenir.
