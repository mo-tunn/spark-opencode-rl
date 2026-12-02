# Spark X2.6 1.7B ile OpenCode içinde çevrimiçi GRPO için ön fizibilite

## Özet

Bu çalışma, Spark X2.6 1.7B modelinin resmi OpenCode araç döngüsünde çevrimiçi GRPO ve LoRA ile eğitilmesini inceliyor. Tek L40S üzerindeki ana BF16 eğitiminde üç karma ödül grubu, üç optimizer adımı üretti. Bu adımlar üç görevden 12 bölüm ve 6.426 aksiyon tokenı kullandı. Ayrı süreçte yüklenen son adaptörle yapılan eşli değerlendirmede taban ve LoRA, 30 görevin sekizerini geçti. Eşli fark 0 yüzde puandı ve %95 bootstrap aralığı −13,3 ile +13,3 arasındaydı. Eğitim hattı çalıştı, politika iyileşmesi hakkında sonuç belirsiz kaldı. [Ana sonuçlar](main_results.md)

**Anahtar kelimeler** OpenCode, Spark X2.6, GRPO, LoRA, doğrulanabilir ödül, araç kullanımı.

## Abstract

We study online grouped reinforcement learning for the post-trained Spark X2.6 1.7B policy in the official OpenCode CLI. Main BF16 training ran on one L40S and produced three GRPO LoRA updates from 12 episodes across three tasks. Replay parity failures excluded 19 of 58 attempts. A separate process verified the final checkpoint. The original paired evaluation covered all 30 frozen tasks. Base and LoRA each passed eight, for a difference of zero percentage points and a 95% paired bootstrap interval of −13.3 to +13.3. This experiment demonstrates feasibility and leaves the effect on task completion unresolved. [Main results](main_results.md)

## 1. Araştırma sorusu

Hipotez, güncellenmiş politikanın aynı geliştirme ortamında daha çok görevi ilk denemede tamamlamasıdır. Bir görevin tamamlanması için araca verilmiş bir komut veya modelin kendi beyanı yeterli değildir. Ödül, aday değişikliğin bağımsız test sonucuna bağlanır. Birincil ölçüm iki politikanın eşlenmiş görevlerdeki başarı oranı farkıdır.

## 2. İlgili çalışmalar

Spark X2.6’nın model kartı mimariyi, araç biçimini ve farklı çıkarım seçeneklerini açıklar. Hugging Face’in Harness Adapters çalışması farklı bir 1.7B modelin OpenCode uyarlaması için referans verir. TRL ve OpenEnv kaynakları harici bir aracın kendi döngüsünü yürütürken oluşan token ve log olasılıklarının yakalanmasını gösterir. Lego-RL yazılım görevlerinde doğrulanabilir ödül kullanımına başka bir örnektir. [Spark model kartı](https://huggingface.co/XHToken/Spark-X2.6-1.7B) · [Harness Adapters](https://huggingface.co/blog/harness-adapters-at-scale) · [OpenEnv Harbor](https://huggingface.co/docs/openenv/main/tutorials/harbor-harness) · [Lego-RL](https://arxiv.org/abs/2608.17393)

## 3. Yöntem

Yerel deneyde araç adımlarını resmi OpenCode v1.19.6 yürüttü. llama.cpp b12902, resmi Spark Q4_K_M dosyasını CPU’da yükledi. Linux ağ ad alanında sadece loopback etkinleştirildi. Bubblewrap her ajan ve doğrulayıcı çalışması için ayrı dosya sistemi ve süreç görünümü oluşturdu. Modal pilotunda OpenEnv ve Harbor, Spark ve PEFT politikasından ayrı bir Python ortamında çalıştı. OpenCode sandbox’ı kısa ömürlü TLS adresi ve bölüme özgü anahtarla bağlandı. Gizli testler ağ erişimi kapalı başka bir sandbox’ta yürütüldü. [Mimari](../docs/architecture.md)

Kullanılan GRPO ayarı aynı görev, başlangıç durumu ve politika sürümünden dört bölüm üretir. Her bölümün tohumu sabit koşu tohumu, grup ve görev kimliğinden türetilir. rᵢ doğrulayıcı ödülü, r̄ grup ortalaması ve s örneklem standart sapması olmak üzere, avantaj Aᵢ = (rᵢ − r̄) / (s + 0,0001) olarak hesaplandı. Aksiyon tokenı için olasılık oranı ρ = exp(log πθ − log πold) olarak tanımlandı. Kullanılan TRL kaybı min(ρA, clip(ρ, 1−εₗ, 1+εₕ)A) teriminin bölümdeki maskeli ortalamasının negatifidir. KL katsayısı 0’dır. Eşit ödüllü bir grup sıfır avantaj taşır ve optimizer adımı üretmez. LoRA, seçilmiş doğrusal katmanlara (α/r)BA ekledi; taban ağırlıklar donmuş kaldı. r = 16, α = 32 ve dropout 0 olarak sabitlendi. [TRL GRPO](https://huggingface.co/docs/trl/grpo_trainer) · [LoRA](https://arxiv.org/abs/2106.09685)

Ardışık model çağrılarının geçmişi bire bir aynı token ön ekine sahipse tek nedensel dizi kullanılabilir. Araç yanıtları ve maske dışı tokenlar bağlam olarak kalır. Ön ek yeniden yazıldığında iki çağrıyı yapay bir nedensel diziye birleştirmek davranış olasılığını değiştirir. Senkron uyarlama bu durumda her eylemin gerçek token yolunu TRL kaybına ayrı satır olarak verir. Satırın ağırlığı, etkin token sayısının bölümün toplam etkin token sayısına oranının dörtte biridir. Böylece daha çok tur içeren bir bölüm sırf tur sayısı nedeniyle daha fazla ağırlık almaz. TRL’nin asenkron örneği iki GPU gerektirir. Uyarlamanın kayıp ve ağırlık hesabı, yapay iz girdileriyle gerçek TRL geri yayılımı kullanılarak yerelde sınandı.

## 4. Veri ve doğrulama

Apache 2.0 lisanslı smol-software-harbor veri setinde 1.002 görev vardır. Belirlenen İngilizce Python alt kümesinden 50 eğitim adayı, 10 doğrulama adayı ve 30 test görevi sabitlendi. Repo ayrımı ve dosya parmak izleri kontrol edildi. Görev metni benzerliği beş kelimelik kümeler üzerinden ölçüldü. Ön eğitim verisi bilinmediği için veri sızıntısı riski bu kontrollerden sonra da bulunur. Yerel smoke görevi hava kalitesi bölme noktasıyla ilgili bir Python hata düzeltmesiydi. Test bölümünde hiçbir politika sonucu üretilmedi. [Veri kartı](../docs/data_card.md)

Verifier başlangıç koduna 0.0, oracle değişikliğine 1.0 ve sınırda hatalı değişikliğe 0.0 verdi. Yanlış değişiklik görünür kontrolü geçti, gizli sınır testinde başarısız oldu. Ajan sırasında oracle ve verifier dizinleri bağlı değildi. Ajan sonlandıktan sonra aday dizin ayrı doğrulayıcı işlemine salt okunur sunuldu.

## 5. Yerel sonuçlar ve belirsizlik

İlk gerçek testte OpenCode 11 adım bitirdi. Dört okuma, bir düzenleme ve dört bash çağrısı tamamlandı. İki glob çağrısı hata verdi. Kodda PM2.5 bandının üst sınırı 200’den 150’ye düzeltildi ve doğrulayıcı 1.0 verdi. Ana çağrının ilk ön dolumu 5.812 token işledi. Son çağrıda 8K bağlam sınırında kırpma görüldü. İki sonraki koşuda 12K kullanıldı ve otomatik bağlam kaydırma kapatıldı. Sırasıyla 9 ve 12 agent adımı görüldü. Her iki koşunun doğrulayıcı ödülü 0.0 oldu ve sunucu kırpma kaydetmedi. Bu gözlemler bağlam artışının nedensel etkisini tahmin etmek için yetersizdir. [Sayısal özet](summary.json) · [Ön dolum tablosu](prefill.csv)

![Yerel Spark GGUF isteklerinin ön dolum süreleri](figures/local-prefill.png)

Şekil 1. Sunucunun her istekte önbellekten gelmeyen tokenlar için bildirdiği ön dolum süresi. Başlangıç ayarları ve koşular değiştiği için çizgiler karşılaştırmalı performans tahmini olarak yorumlanmamalı.

Ayrı CPU kontrolünde gerçek BF16 ağırlıklar ve tokenizer kullanıldı. İki örneklenen token için davranış log olasılığı ile öğretmen zorlamalı yeniden hesaplama aynıydı. 16.748.032 LoRA parametresi eğitilebilir durumdaydı. Kısa, ödülsüz AdamW sayısal kontrolü adaptör hash’ini değiştirdi ve diskten yeniden yüklenen adaptör aynı log olasılıklarını üretti. Bu ölçüm uzun bağlamı veya OpenCode araç çağrılarını kapsamıyordu. [Sayısal kontrol kaydı](../artifacts/local-bf16-probe-neutral/probe.json)

| Ölçüm | Durum |
|---|---|
| Orijinal BF16 pass@1 | 8/30 (%26,7) |
| RL LoRA BF16 pass@1 | 8/30 (%26,7) |
| Eşli fark, %95 güven aralığı ve McNemar | 0 pp, [−13,3, +13,3] pp, p=1,0 |
| Pilot optimizer adımı ve karma ödül grubu | 1 adım, 1 karma grup |
| Pilot GPU tepe belleği | 42.515 MiB, örneklenen NVML |

İki kolda aynı görev kimlikleri ve tohum türetimi kullanıldı. Eşli değerlendirme, ilk koşudaki 18 çift ve aynı ayarlarla tamamlanan kalan 12 çifti kapsıyor. Bir tohum ve küçük görev kümesi genel kodlama kapasitesiyle ilgili geniş bir sonuç vermez. [Eşli değerlendirme](evaluation_report.md) · [Ön analiz protokolü](../docs/experiment_protocol.md)

## 6. Uyum ve maliyet

Spark’ın resmi Transformers 4.57.1 sürümü ile seçilen OpenEnv sürümü aynı Hugging Face Hub bağımlılığıyla çözülemedi. Bu nedenle politika ile capture ortamları ayrı kilitlendi. Spark uzak model kodu SDPA isteğini reddetti ve eager attention kullandı. Transformers’ın Spark model varsayılanlarından top-p değerini 0.95 alması, tam dağılım örneklemesi için açıkça kapatıldı. L40S üzerinde uzun bağlamın geriye yayılım maliyeti ölçülmedi. [Uyumluluk matrisi](../docs/compatibility_matrix.md)

Modal CLI kimliği ve çalışma alanı erişimi doğrulandı. Kullanıcı 30 USD kullanılabilir kredi bildirdi. CLI kullanım kayıtlarını sunuyor. Güncel bakiye CLI’da ölçülemedi. Kullanıcının onayladığı güncel sınırlar pilot için 3 USD, eğitim için 9 USD, değerlendirme ve dışa aktarma için 15 USD. 3 USD rezerv ayrıldı. Pilotlar tek L40S ile sırayla yürütüldü. [Maliyet modeli](../docs/cost_model.md) · [CLI deneme günlüğü](modal/operations.json)

İlk doğrulanmış BF16 bölüm altı eylem turu ve 1.527 etkin aksiyon tokenı taşıdı, doğrulayıcı ödülü 0.0 oldu. Başka bir örnekte 768 tokenlık eylem turunun en büyük log olasılığı farkı yaklaşık 0.2290 çıktı ve bölüm önceden belirlenmiş 0.22 eşiği nedeniyle reddedildi. Aynı tohumla yeniden deneme aynı sayı verdi. Sonraki pilot CUDA’nın indirgenmiş hassasiyetli BF16 ara toplamasını kapattı ve tur sınırını 512 token yaptı. Eşikler sabit tutuldu. Bu ayarla bir eğitim görevinde testleri geçen gerçek BF16 bölümleri kaydedildi. [Pilot verileri](modal/summary.json)

## 7. L40S pilotunun bulguları

Son pilot 666,27 işlev saniyesinde sekiz grup bölümü ve bir sonraki politika bölümünü doğruladı. Wordle örneğinde ödüller `[0,0,0,0]` olduğundan göreli avantajlar sıfırdı. Sensör kalibrasyonunda `[0,1,1,1]` ödülleri yaklaşık `[-1,4997; 0,4999; 0,4999; 0,4999]` avantajlarını verdi. Yirmi dokuz eylem satırının işlendiği geri yayılım ve güncelleme 89,30 s sürdü. Gradyan normu 0,73314; kayıp 0,00092656 oldu. Kayıp tek grubun ölçümüdür. Bu sayıdan yakınsama eğrisi çıkarılamaz.

Adaptör parametrelerinin hash’i değişti ve sabit GPU probunun log olasılığı −17,27332’den −17,23982’ye geçti. Yeni sürüm bir sonraki gerçek bölümde kayda girdi; bölümün ödülü 0,0’dı. Ayrı işlemde adaptör ve AdamW durumu tekrar yüklendi; hash ve mühürlü iz eşleşti. Son pilotta doğrulanmış 58 eylem turunda 5.678 eylem tokenı vardı. Tur başına en yüksek ortalama mutlak log olasılığı hatası 0,02070, token düzeyinde gözlenen en büyük fark 0,20990 oldu. İkisi de önceden belirlenen sınırlar içindeydi. [Kayıt denetimi](modal/trace_audit.json) · [Checkpoint doğrulaması](modal/pilot-f-reload.json)

![Tek L40S pilotlarında ölçülen GPU kullanımı ve bellek](figures/modal-hardware.png)

Şekil 2. Göreli çalışma süresine göre örneklenen GPU kullanımı, NVML VRAM ve güç. En yüksek VRAM değeri 42.515 MiB. PyTorch’un aynı koşuda bildirdiği tepe tahsis yaklaşık 11,61 GiB; iki ölçüm farklı bellek kapsamlarını içeriyor.

![Pilot denemelerinde bölüm ödülleri ve süreleri](figures/modal-pilot-episodes.png)

Şekil 3. Puanlanmış bölümlerde ödül, birikimli başarı ve süre. Gruptan elenen izler grafiğin dışında ve denetim tablosunda yer alıyor. Görevler farklı olduğu için eğilimler bir tedavi etkisi olarak yorumlanamaz.

## 8. Tartışma ve sonuç

Pilot, bağımsız doğrulayıcı ödülleriyle tek L40S üzerinde politika güncellenebildiğini gösterdi. Ana eğitimde 58 denemenin 19’u log olasılığı uyumsuzluğu nedeniyle reddedildi. Reddedilen izler medyanda daha uzun sürdü ve daha fazla model çağrısı içerdi. Yedi tam grubun dördünde tüm ödüller eşitti. Üç karma grup gerçek güncellemeye dönüştü. Eşli testte taban ve LoRA 8/30 düzeyinde kaldı. Üç güncelleme ve tek eğitim koşusu, öğrenmenin ne zaman genelleştiğini veya aşırı uyum oluşup oluşmadığını belirlemek için yetersiz. Bilimsel sonuç **INCONCLUSIVE**. [Eğitim raporu](training_report.md) · [Ana sonuçlar](main_results.md)

Orijinal ölçüm 30 çiftin tamamını kapsadı. Daha önce incelenmiş görevlerde yüksek reasoning ile yapılan iki tekrar ayrı tanısal koşulardı ve üçer tam çiftte durdu. Son tekrarda kullanıcı koşuyu durdurduğunda iki kol da birer görev geçmişti. Aynı tohum ve ilk istem, politikaların farklı araç seçimlerinden sonra oluşan bağlamları eşitlemez. Tek eğitim koşusu, tohumlar arası kararlılığı veya SWE-bench başarısını ölçmez. [Eşli değerlendirme](evaluation_report.md)

Etik ve güvenlik açısından çalışma, yalıtılmış İngilizce Python görevlerinde kod onarımını ölçer. Ajanın yazdığı komut ve yamalar güvenilmeyen veri olarak ele alınır. Model ağırlıkları, hesap bilgileri ve doğrulayıcı dosyaları ajan çalışma alanının dışında tutulur. Yama bağımsız çalışma alanında sınanır; başarı koşusu tek başına gerçek bir depoya uygulanacak yama önerisi değildir. Proje ağırlıkları ve izleri yerelde tutulur.

## Kaynakça

1. Shao ve diğerleri, *DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models*. [arXiv:2402.03300](https://arxiv.org/abs/2402.03300). GRPO’nun özgün tarifi.
2. Hu ve diğerleri, *LoRA: Low-Rank Adaptation of Large Language Models*. [arXiv:2106.09685](https://arxiv.org/abs/2106.09685). Düşük rank uyarlamasının tanımı.
3. XHToken, *Spark X2.6 1.7B model kartı ve ağırlıkları*, Apache 2.0, [sabit revizyon 0e60633b](https://huggingface.co/XHToken/Spark-X2.6-1.7B/tree/0e60633b345b19ba9f56ed1fda197acd271e8546).
4. efederici, *smol-software-harbor*, Apache 2.0, [sabit revizyon 3f3cfaf6](https://huggingface.co/datasets/efederici/smol-software-harbor/tree/3f3cfaf6c8ebcc43335296a50f164f7ade6612ad).
5. Hugging Face, [TRL GRPO uygulaması](https://github.com/huggingface/trl/blob/442a5131c84f7c09824619de7bf7e6d42877262c/trl/trainer/grpo_trainer.py) ve [Harness Adapters at Scale](https://huggingface.co/blog/harness-adapters-at-scale). İkinci kaynak farklı bir model ve deney bildirir.
6. OpenEnv, [Harbor capture tasarımı](https://github.com/openenv/OpenEnv/blob/82faba6a2a75a67d38a5fe3ee01c664848ad339c/rfcs/012-harbor-capture-providers.md); Anomaly, [resmi OpenCode v1.19.6](https://github.com/anomalyco/opencode/releases/tag/v1.19.6).

## Yeniden üretim eki

Yerel kilitli ortam, WSL OpenCode kontrolü, Modal CLI üzerinden çalışma ve kapatma komutları, bağımsız checkpoint doğrulaması ve eşli istatistiklerin oluşturulması [yeniden üretim kılavuzunda](reproduction.md). Sürüm, lisans ve API kanıtları [kaynak denetiminde](../docs/upstream_audit.md). Tam sonuç raporu, eğitim ve test koşularının mühürlü dosyaları ile kesinleşen CLI kullanım kayıtlarını ayrı girdiler olarak kullanır.
