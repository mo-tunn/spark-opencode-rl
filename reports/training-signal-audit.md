# Spark OpenCode eğitim sinyali denetimi

3 Aralık 2026. Son koşu `train-20261203j` kullanıcı tarafından durduruldu. Eğitim ve sandbox app’leri CLI’da durmuş görünüyor. İndirilen son koşunun checksum’ları doğrulandı. Koşu yeni optimizer adımı kaydetmedi. Kullanılabilir son checkpoint, ayrı süreçte doğrulanmış `train-20261203i/checkpoints/00015-00059`.

Bu belge `train-20261203j` itibarıyla dondurulmuş tarihsel denetimdir. `train-20261203k` ve step-16 checkpoint’ini içeren güncel toplamlar için [`reward-data-analysis-step16.md`](reward-data-analysis-step16.md) kullan.

## Veri nerede kayboldu?

Her satır tarihsel koşunun kapanış artefaktlarından hesaplandı. Aynı koşunun kopyaları, ayrı ön koşular ve paid profiller tabloya girmedi. Skor, geçerli trace ve doğrulanmış binary reward gerektiriyor. Başlayan grup, en az bir denemesi kayda geçen grup. Son koşuda group 62 başladı ve kapanıştan önce grup sonucu yazılmadı.

| Eğitim çalışması | Deneme | Puanlanan | Ödül 1 | Ödül 0 | Parite reddi | Diğer ret | Grup başladı | Tam grup | Karma grup / update |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `train-20261202a` | 58 | 39 | 20 | 19 | 19 | 0 | 16 | 7 | 3 |
| `train-20261202b` | 47 | 40 | 13 | 27 | 7 | 0 | 10 | 10 | 4 |
| `train-20261202e` | 53 | 33 | 25 | 8 | 20 | 0 | 11 | 6 | 2 |
| `train-20261202g` | 63 | 48 | 27 | 21 | 15 | 0 | 14 | 11 | 3 |
| `train-20261203b` | 8 | 6 | 1 | 5 | 2 | 0 | 2 | 1 | 0 |
| `train-20261203h` | 33 | 20 | 10 | 10 | 10 | 3 | 6 | 3 | 1 |
| `train-20261203i` | 38 | 30 | 16 | 14 | 8 | 0 | 8 | 6 | 2 |
| `train-20261203j` | 4 | 2 | 1 | 1 | 1 | 1 | 1 | 0 | 0 |
| **Toplam** | **304** | **218** | **113** | **105** | **82** | **4** | **68** | **44** | **15** |

- 86 ret içinde 82 parite reddi, üç capture hatası ve bir timeout var. Reddedilen 28 denemenin ham kayıtlarında verifier ödülü 1 görünüyor. Bunlar eğitim başarısına dahil edilmedi. Bu ayrım, ret sayısının modelin görev başarısızlığı olarak okunmasını önler.
- 68 grubun 24’ü tamamlanmadı. Tamamlanan 44 grubun 14’ünde dört ödül 0, 15’inde dört ödül 1 vardı. Kalan 15 karma grubun tamamı optimizer güncellemesi üretti. Toplam 43.377 etkin action tokenı güncellemeye girdi. Farklı eğitim ayarları bir arada olduğundan bu sayılar modelin benchmark skoru olarak kullanılamaz.
- 2048 token rejimindeki devam koşularında da 42 başlayan gruptan yalnızca sekizi güncelleme üretti. 27 tam gruptan 12’si tamamen başarılı, yedisi tamamen başarısızdı. Dolayısıyla eski 512 token rejimi dışarıda bırakıldığında da sinyal sorunu sürüyor.

## Ödül, model, GRPO ve parite

60 yerel görev kontrolünde oracle 1, dokunulmamış ve yanlış çözüm 0 aldı. Ana koşulardan puanlanan 218 episode’un verifier kayıtları, eğitimde kaydedilen binary ödülle eşleşti. 105 puanlanmış başarısızlığın 83’ü yalnız test adımları alanında, 22’si korunan dosya kontrolünde ve test adımları alanında sıfır taşıdı. Verifier, korunan dosya kontrolü kalırsa test adımlarını atlayabildiği için ikinci kümenin her birinde testler de bağımsız olarak başarısız oldu denemez.

Son koşuda `py-plant-nursery--cheapest-free` için bir seed dosyayı düzeltti ve reward 1 aldı. Başka bir seed kaynakları okudu, çıktı sınırına değdi ve dosyada değişiklik bırakmadan reward 0 aldı. İki diğer seed parite veya eksik trace yüzünden elendi. İlk iki geçerli sonuç yön verebilecek durumdaydı, ancak dört geçerli episode oluşmadan optimizer çalışmadı. Bu örnek, aynı anda model davranışı, çalışma bütçesi ve kayıt doğruluğunun etkisini gösteriyor.

GRPO’nun binary ödülleri grup içinde karşılaştırması beklenen şekilde çalıştı. Dört eşit ödül advantage’ı sıfırlar. Karışık ödüllü 15 grubun tamamı gerçek update üretti. Bu bulgu, daha iyi optimizasyon ayarlarının sonuçları iyileştiremeyeceği anlamına gelmez. Mevcut ölçümler asıl kaybın optimizer’dan önce olduğunu gösteriyor.

Tekli üretimde de parite hatası ölçüldü. Step 15 profilinde 8.402 giriş tokenlı aynı örnek, standart tekli HF ve cached motorla aynı `max_error=0.26786` değerini verdi. Önceki kontrollü izlerde cached token-token replay, yakalanmış davranış skorlarını birebir üretirken full-sequence BF16 loss forward farklılaşmıştı. Kabul edilen şimdiki hipotez sayısal yürütme yolu farkı. Hatanın bir CUDA işlemiyle sınırlı olduğu veya her ret için aynı kök nedene sahip olduğu doğrulanmadı. Eşikler `MAE ≤ 0.03` ve `max_error ≤ 0.22` olarak korunuyor.

## Görev seçimi neden yetersiz kaldı?

Verifier kalifikasyonu görevin doğru çözülüp yanlış çözümden ayrılabildiğini sınadı. Ana eğitimdeki 50 görev için güncel Spark policy’sinin görevi hangi sıklıkta çözdüğünü önceden ölçen bir zorluk kalibrasyonu yoktu. Adaptif seçici vardı. Son üç koşu aynı iki eski eğitim dosyasından 12 tam grup yükledi. Bunlar 12 farklı göreve aitti. Dokuzu yalnız eşit ödül, üçü en az bir karma sonuç görmüştü. Geri kalan 38 görev başlangıçta tam ağırlık aldı ve toplam ilk seçim olasılığının **%89,7**’sini oluşturdu. Karma geçmişi olan üç göreve **%7,1** ayrıldı. Yeni sonuçlar koşu içinde işlendi. Sonraki devamlar en güncel sonuçları otomatik olarak devralmadı.

2048 token rejiminde ilk kalibrasyona aday örnekler `py-sensor-calibration--decimal-comma` ve `py-race-pace--implement-riegel`. İkisinde de dört geçerli denemenin ikisi başarılıydı. `py-csv-join--keep-unmatched` dört geçerli denemede 2/4 aldı, ayrıca iki trace reddedildi; bu görevi zor diye etiketlemek yerine önce kayıt kararlılığı incelenmeli. `py-timesheet-pay--raise-overtime-threshold` dokuz geçerli denemenin tamamını geçti. `py-sitemap--lastmod` yedi geçerli denemenin hiçbirini geçmedi ve ayrıca beş ret aldı. Bunlar farklı checkpoint’lerden toplanmış tarihsel gözlemler, sabit bir policy’nin başarı tahminleri değil.

Hugging Face örneğinde zorluk filtresi ayrı bir adım. Qwen3.8-27B örneğinde 442 skorlanabilir görev birkaç kez denenmiş; 151’i hep başarılı, 120’si hep başarısız, 171’i karma sonuçlu. Eğitime giden zorluk kalifikasyonu bu 171 göreve dayanıyor. Yazı ayrıca kontrollü kısa koşularda verifier’ın pass/fail ödülünü kullanıyor. Yakın boyuttaki LFM3 OpenCode model kartı 400. adımda kendi 150 görevlik testinde +15,3 puan, daha zor 40 görevlik testinde +2,5 ± 4,9 puan bildiriyor. Bu sonuçlar Spark için etki tahmini vermez. [Hugging Face yazısı](https://huggingface.co/blog/harness-adapters-at-scale) · [LFM3 model kartı](https://huggingface.co/harness-hub/LFM3-1.7B-opencode)

## Büyük eğitimden önce önerilen geçiş

1. **Önce kabul edilebilir veri oranını ölç.** Aynı step-15 policy, gerçek OpenCode ve hedeflenen token, süre ve thinking ayarlarıyla kısa bir train-only koşu yap. Prompt uzunluğu, batch boyutu, timeout, eksik capture ve replay retlerini ayrı takip et. Aynı captured tokenları generation ve gerçek TRL loss yolunda karşılaştır. Önce cache/shape kaynaklı sayısal farkı ve timeout kapanışında kaybolan trace alanlarını ele al. Ham ödülü alınmış ama reddedilmiş izler eğitime girmez.
2. **Zorluk kalibrasyonunu eğitimden ayır.** 12–20 çeşitli train göreviyle başla. Dondurulmuş başlangıç policy’siyle görev başına dört bağımsız seed dene. Karışık sonuçlu ve sınıra yakın adaylarda sekiz geçerli denemeye tamamla. Örneğin 2/8–6/8 aralığı sinyal havuzu için başlangıç kuralı olabilir. Ret oranını ayrı bir filtre yap. Bu çıktılar yalnız görev seçimine girer; gerçek update’ler güncel policy’den alınan yeni on-policy rollout’larla yapılır.
3. **Havuzu yenile, bütçeyi sinyale bağla.** Başlangıçta örneğin grupların %80’ini kalibre edilmiş havuza, %20’sini keşif ve yeniden ölçüme ayır. Yeni ve geçmiş tam grupları checkpoint’ler arasında taşı; tek gözlemi kalıcı etiket olarak kullanma. Görev ailesi kotası koy. Yerel doğrulama sonrası kısa gerçek eğitimde örnek ilerleme kapıları olarak denemelerin yaklaşık %90’ının puanlanması ve tam grupların en az yarısının karma olması kullanılabilir. Başlayan grup başına update, efektif loss tokenı başına dolar ve GPU saati de birlikte ölçülmeli. Bunlar başlangıç hedefleri, doğrulanmış performans değildir.
4. **Başarı ölçümünü önceden dondur.** Eski 512 tokenlık kıyas hedef etkiyi tahmin etmek için kullanılmaz. Yeni holdout’ta aynı görev ve OpenCode ayarlarıyla taban Spark ve seçilen checkpoint’i eşli ölç. 30 görevde iki net ek başarı +6,67 puan eder. +5–7 puanı güvenilir ölçmek için önce küçük bir pilotta iki modelin ayrışma oranını tahmin et, sonra örneklemi hesapla. Örneğin %20 ayrışma, %80 güç ve iki taraflı %5 anlamlılık düzeyiyle kaba eşli hesap +7 puan için yaklaşık 320, +5 puan için yaklaşık 630 bağımsız görev verir. Bunlar planlama örnekleri; nihai sayı seçilen protokole ve pilot ayrışmasına bağlıdır.
