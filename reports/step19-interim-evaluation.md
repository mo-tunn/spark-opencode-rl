# Step 19 ara değerlendirmesi

**Karar: INCONCLUSIVE.** Checkpoint bütünlüğü doğrulandı. Eşli BF16 performans ölçümü bekliyor.

## Checkpoint durumu

`train-20261204-mixed5/checkpoints/00019-00066` ayrı bir CPU prosesinde orijinal Spark revizyonuna yüklendi. Arşiv checksum’ları, optimizer lineage, AdamW durumu, tokenizer ve chat template hash’leri doğrulandı. 336 LoRA tensörünün tamamı sonlu ve Step 16’dan farklı. LoRA B ağırlıklarında sıfırdan farklı değerler var. Rank 16, alpha 32, dropout 0 ve altı hedef modül beklenen değerlerle eşleşiyor. Sabit CPU probunda taban ve adaptörlü logprob değerleri sonlu ve farklı.

Mevcut Step 19 FP16 OpenCode taramasından 78 puanlanmış denemenin hash doğrulanmış çıkarım kayıtları incelendi. 724 araç çağrısının argümanları JSON nesnesi olarak ayrıştırılabildi. Bu kayıtlar kullanılan checkpoint’in araç çağrısı üretebildiğini gösteriyor. Tekrarlama, bozulma ve adaptasyon hakkında eşli BF16 trajektori analizi henüz yapılmadı.

[Yükleme kanıtı](../artifacts/step19-interim-eval/independent-reload.json) · [Tensör kontrolleri](../artifacts/step19-interim-eval/adapter-health.json) · [Araç çağrıları](../artifacts/step19-interim-eval/native-tool-health.json)

## Validation ve baseline

On görev ve görev başına dört seed sabitlendi. Görevlerin hepsi veri setinin `train` veya `new_train` splitinden geliyor. Dokuz proje validation görevi korundu. Eğitim kayıtlarında `py-air-quality` codebase’i bulunduğu için bu aileden gelen validation görevi aynı zorluk ve türdeki `py-shipping-boxes--padding` ile değiştirildi. Yeni görevin WSL puanlayıcı kontrolleri `[0,1,0]` verdi. Nihai test görevlerine dokunulmadı. Eşleşen baseline bulunmadığı için görev türü ve zorluk dengesi kullanıldı. Bu listedeki beş görev zorluk 1 ve beş görev zorluk 2.

Mevcut Step 19 Kaggle taraması FP16 ve adaptör etkin. Önceki dört BF16 değerlendirme arşivindeki 74 denemenin hiçbiri yeni validation görevleriyle eşleşmiyor. Yeniden kullanılabilir baseline denemesi **0/40**. Yeni koşudaki geçerli sonuçlar, aynı görev ve seed ile birlikte harness, prompt, araçlar, örnekleme, süre ve token limitleri, model revizyonu, precision ve puanlayıcı kimlikleri eşleştiğinde yeniden kullanılabilir.

[Görev, seed ve girdi hash manifesti](../artifacts/step19-interim-eval/validation-manifest.json) · [Yeni görev puanlayıcı kontrolü](../artifacts/step19-interim-eval/verifier-controls/result.json)

## Ortam ve çalışma durumu

BF16 için ilk tercih mevcut Modal L40S ve bağımsız Harbor verifier. BF16 destekli başka bir Ampere veya daha yeni GPU da aynı harness ve ayarlarla kullanılabilir. Mevcut Kaggle T4 FP16 sağlık taraması için kullanılabilir. Ücretli değerlendirme için yeni bir bütçe teyidi gerekiyor. Çalışan Kaggle taraması ayrı sürüyor.

Mevcut eşli runner, donmuş nihai test listesini ve görev başına tek seed’i kullanıyor. Ara karşılaştırma, donmuş validation manifestini ve dört eşli seed’i kullanan ayrı bir değerlendirme girişine ihtiyaç duyuyor. İki kol için 40’ar deneme planlandı. Ham A/B sonuçları, paired pass@1/pass@4, güvenilirlik ve maliyet metrikleri henüz ölçülmedi. Bu ara değerlendirme için Modal koşusu başlatılmadı ve maliyet oluşmadı.

Colab seçeneği için resmi Google Colab CLI 0.8.0 WSL’de ayrı bir ortama kuruldu. `colab new --help`, L4 ve A100 isteklerini desteklediğini doğruladı. Hesabın GPU erişimi henüz ölçülmedi. L4 veya A100 verilirse iki kolu BF16’da çalıştırabiliriz. Yalnız T4 verilirse iki kolda da FP16 ile ayrı bir keşif karşılaştırması yapılabilir. [Google Colab CLI](https://github.com/googlecolab/google-colab-cli) · [NVIDIA precision tablosu](https://docs.nvidia.com/cuda/cuda-programming-guide/05-appendices/compute-capabilities.html)

4 Aralık Colab kontrolünde ADC doğrulaması ve kullanım sorgusu başarılı oldu. Hesap 0.00 compute unit gösterirken bir Tesla T4 ayrıldı. Preflight gerçek FP16 matris çarpımını ve yerel BF16 desteğinin yokluğunu doğruladı. İlk `colab run` bağlantısı koptu ve oturumu kapattı. Ayrı `new`/`exec` preflight başarılı oldu. İki validation başlatması, CLI dosya aktarımı başarılı bildirmesine rağmen kernel dosyaları açamadığı için deneme üretmeden kapandı. Controller bunu parça parça kernel aktarımı ve tam SHA-256 doğrulamasıyla değiştiriyor. İlk yeniden ayırma çağrısı 75 saniye sonra zaman aşımına uğradı. Sonrasında aktif oturum sayısı 0 olarak doğrulandı ve yerel controller sınırlı yeniden denemeyle başlatıldı.

FP16 çalışma kodu `scripts/run_colab_step19_validation.py` altında. Colab yalnızca model çıkarımı yapar. Ayrı WSL OpenCode ve puanlayıcı süreçleri frozen validation görevlerini ve gizli testleri yerelde kullanır. İki kol aynı checkpoint yüklemesini paylaşır. Taban kolunda LoRA kapatılır ve her seed için kol sırası dönüşümlüdür. Sonuçlar `artifacts/step19-interim-eval/colab-fp16` altında ayrı saklanır. [Başlatıcı logu](../artifacts/step19-interim-eval/colab-fp16/resume.stdout.log)

Saat 18:55 İstanbul itibarıyla FP16 değerlendirmesi çalışıyor. Tek notebook bağlantısını açık tutan controller dosya aktarımını tamamladı ve mühürlü adaptörü T4’e yükledi. İlk eşli cache-control denemesinde iki kol da `1` aldı ve başlangıç prompt token kimlikleri aynıydı. İkinci seed başladı. [Canlı log](../artifacts/step19-interim-eval/colab-fp16/bridge.stdout.log) · [İlk eşli kontrol](../artifacts/step19-interim-eval/colab-fp16/first-pair-audit.json)

## Tamamlanan FP16 karşılaştırması

4 Aralık 22:40 İstanbul kontrolünde 80 planlı görev/seed/kol birleşiminin tamamı denenmişti. Üç yedek denemeyle toplam 83 deneme kaydedildi. Geçerli 65 puan vardı. 13 deneme zaman aşımı ve beş deneme GPU bellek hatası nedeniyle puansız kaldı. Artık tekrar hakkı bulunan slot yok. Colab oturumu kapandı ve CLI aktif oturum bulamadı.

| Ölçüm | Taban | Step 19 |
| --- | ---: | ---: |
| 28 ortak puanlanan seed’de başarı | 15/28 (53,6%) | 14/28 (50,0%) |
| Dörder ortak puanı olan beş görevde pass@4 | 3/5 | 3/5 |
| Zaman aşımı 0 sayıldığında, 38 karşılaştırılabilir seed’de başarı | 17/38 | 15/38 |
| Her ikisinin de çözdüğü 12 eşleşmede ortalama üretilen token | 947 | 698 |
| Aynı 12 eşleşmede ortalama süre | 97,3 sn | 98,6 sn |

Beş farklı sonuçtan üçü taban, ikisi Step 19 lehineydi. Step 19 cache precedence ve hediye listesi sınır testlerinde kaybetti. Kutulama görevinde ödül vektörü `[1,0,0,0]` → `[0,1,0,1]` oldu. Üç farklı seed’deki kayıplar, ilgili kolda korunması gereken dosyaların değiştirilmesiyle doğrulandı. Bu bir görevde olumlu davranış örneği veriyor. Ham loglar ve görev bazında tüm vektörler eşli özette bulunuyor.

Karar **HEALTHY + NO CLEAR SIGNAL** (keşif amaçlı FP16). Ortak puanlanan çiftlerde fark −3,6 yüzde puan. On görev, eksik sonuçlar ve donanım kaynaklı puan kaybı yorum gücünü sınırlıyor. Düşük token sayısı yalnızca her iki kolun da çözdüğü eşleşmelerde gözlendi ve süre kazanımıyla birlikte gelmedi. Ayrı BF16 değerlendirmesi henüz ölçülmedi. Kesin Colab GPU maliyeti ölçülmedi.

[Nihai eşli özet](../artifacts/step19-interim-eval/colab-fp16/paired-summary.json) · [Ham deneme kayıtları](../artifacts/step19-interim-eval/colab-fp16/episodes.jsonl) · [Kapanış logu](../artifacts/step19-interim-eval/colab-fp16/recovery-20261204-211701.stdout.log)

## OpenCode davranışı ve verimlilik

OpenCode olayları ve model çağrıları aynı görev ve seed üzerinden eşlendi. Tüm 83 deneme, yeniden denemeler dahil, tabanda 442 ve Step 19’da 395 yerel araç olayı içeriyor. Ham sayılarda kol başına deneme sayısı 43 ve 40. Karşılaştırmada aşağıdaki eşli sayılar kullanıldı.

| Ölçüm | 28 ortak puanlı: Taban → Step 19 | 12 ortak başarılı: Taban → Step 19 |
| --- | ---: | ---: |
| Çıktı tokenı | 24.406 → 21.076 | 11.360 → 8.373 |
| Prompt tokenı | 1.682.476 → 1.601.066 | 629.962 → 607.743 |
| Model çağrısı | 243 → 234 | 91 → 89 |
| OpenCode araç çağrısı | 260 → 240 | 92 → 89 |
| OpenCode araç hata olayı | 17 → 9 | 11 → 5 |
| Sıfırdan farklı çıkış kodlu Bash çağrısı | 15 → 18 | 1 → 6 |
| Aynı araç ve girdiyle tekrar | 13 → 13 | 2 → 4 |
| Ortalama uçtan uca süre | 99,8 → 108,6 sn | 97,3 → 98,6 sn |

Araç hata olayı, OpenCode `tool_use` durumunun `error` olmasıdır. Bash çıkış kodu ayrı izlenir ve normal hata teşhisi sırasında da sıfırdan farklı olabilir. Tekrar, aynı rollout içinde aynı araç ve girdiyle yapılan ek çağrıdır. Açıklama argümanı eşleştirmeye dahil edilmez. Bazı tekrarlar testin yeniden koşulması gibi yararlı işlemlerdir.

Ortak başarılı denemelerde Step 19 12 çiftin dokuzunda daha az çıktı tokenı kullandı, ikisinde aynı ve birinde daha fazla kullandı. Çıktı tokenı tasarrufu %26,3, prompt ve çıktı toplamında %3,9. Tasarrufun yaklaşık %93’ü üç seed’den geldi. Marina görevinin bir seed’inde araç çağrısı 16’dan 11’e, çıktı 2.328’den 1.138 tokene, süre 225’ten 141 saniyeye indi. Diğer bir örnekte cache-control görevi 1.827’den 1.018 çıktı tokenına indi ve araç çağrısı 10’dan 11’e çıktı. İki örnekte de azaltım ağırlıklı olarak araç çağrısı içeren model yanıtlarında görüldü.

Karar: **Çıktı verimliliğinde olumlu OpenCode adaptasyon sinyali.** Eşli başarılı koşullarda çözüm korunurken çıktı kısaldı ve OpenCode hata olayları azaldı. Süre, tekrarlar ve zaman aşımı aynı yönde iyileşmedi. Sonuç dört görevden gelen 12 ortak başarı ve tek FP16 düzeniyle sınırlı. [Ölçüm kanıtı](../artifacts/step19-interim-eval/colab-fp16/opencode-adaptation.json) · [Yeniden hesaplama kodu](../scripts/analyze_step19_opencode.py)
