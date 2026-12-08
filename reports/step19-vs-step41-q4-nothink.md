# Step 19 ve Step 41 Q4 test karşılaştırması

7 Aralık 2026. İki Modal koşusu aynı 30 test görevini, görev ve model çağrısı başına aynı seed türetimini, tek L40S, dört paralel yuva, Q4_K_M taban, Q8_0 KV cache, 32.768 bağlam, 8.192 çıktı tokenı/tur ve 300 saniye ajan sınırını kullandı. Thinking kapalıydı. Her görev ve model bir kez denendi. Her koşuda Base yeniden çalıştırıldı. Her iki ledger'da 60 benzersiz görev ve kol kaydı doğrulandı.

## Başarı ve Base tekrarının etkisi

| Karşılaştırma | Ortak puanlı görev | İlk modelin başarısı | İkinci modelin başarısı | İkinci eksi ilk |
| --- | ---: | ---: | ---: | ---: |
| Step 19 koşusunun Base'i, Step 19 | 27 | 11 | 10 | −3,7 yüzde puan |
| Step 41 koşusunun Base'i, Step 41 | 30 | 15 | 15 | 0,0 yüzde puan |
| Step 19, Step 41 | 28 | 10 | 15 | +17,9 yüzde puan |
| Step 19 koşusunun Base'i, Step 41 koşusunun Base'i | 29 | 11 | 15 | +13,8 yüzde puan |

İlk satırda 8 ortak başarı, 14 ortak başarısızlık, 3 sadece Base ve 2 sadece Step 19 başarısı var. Eşli %95 bootstrap aralığı [−18,5, +11,1] yüzde puan ve exact McNemar p=1,00.

Adaptörlerin doğrudan karşılaştırmasında 9 ortak başarı, 12 ortak başarısızlık, 1 sadece Step 19 ve 6 sadece Step 41 başarısı var. Eşli %95 bootstrap aralığı [0,0, +35,7] yüzde puan ve exact McNemar p=0,125. İki farklı sunucu koşusunun karşılaştırması olduğu için bu fark çalıştırma değişkenliğini de içeriyor.

Dört sonucun da bulunduğu 27 görevde Step 19 koşusu Base 11 ve Step 19 10, Step 41 koşusu Base 15 ve Step 41 14. Her adaptör kendi koşusunda bir çözüm geride. Görev bazında `(Step41 − Base41) − (Step19 − Base19)` farkının ortalaması 0,0 yüzde puan. 30.000 görev bootstrap tekrarı (seed 41) ile betimsel %95 aralık [−25,9, +22,2] yüzde puan. Bu düzeltme koşuların tüm farklarını ortadan kaldırmaz.

Base tekrarında dört skor değişti: Vaccine Schedule, League Table, Ticket Scanner ve Club Fees. Base'in ilk puanlı model çağrısı 29 ortak görevin tamamında aynı prompt tokenı sayısına sahipti. İlk çağrının çıktı tokenı sayısı ve bitiş nedeni birlikte 18 görevde eşleşti. Kayıtlar token kimliği veya gerçek prompt içeriğini içermediğinden ilk ayrışma noktası belirlenemiyor. llama.cpp'de continuous batching ve prompt cache açık. Sabit seed aynı örnekleme sayısını belirler, fakat farklı batch boyutlarından gelen logit değişimlerini ortadan kaldırmaz. Bu, Base değişkenliğinin olası açıklamasıdır ve bu iki koşuda ayrıştırılmadı.

## OpenCode verimliliği

| Aynı 27 puanlı görevde ölçüm | Base (Step 19 koşusu) | Step 19 |
| --- | ---: | ---: |
| Ortalama ajan süresi | 18,45 sn | 48,11 sn |
| Ortanca ajan süresi | 9,99 sn | 12,76 sn |
| Ortalama çıktı tokenı | 1.914 | 3.761 |
| Ortalama model çağrısı | 14,33 | 15,78 |
| Ortalama OpenCode araç çağrısı | 14,93 | 16,07 |
| Ortalama model isteklerinde geçen süre | 12,44 sn | 41,41 sn |

Step 19, 27 görevin 20'sinde daha yavaş. Eşli ortanca fark +2,69 saniye. Ortalama +29,66 saniyelik farkın %67'si üç görevden geliyor (League Table, Geofences ve Vaccine Schedule). Çıktı tokenı farkının %85'i aynı üç görevden geliyor. Bu üç görev çıkarıldığında ortalama eşli süre farkı +10,95 saniye ve çıktı farkı +320 token. İkisi de başarılı olan 8 görevde Base 10,90 ve Step 19 16,80 saniye, çıktı tokenı 655 ve 1.090. Model istek süreleri kuyruk, prefill, üretim ve aktarımı birlikte içerir.

Adaptörlerin ikisinin de puanlandığı 28 görevde Step 19 ve Step 41 sırasıyla 47,50 ve 47,24 saniye, 3.700 ve 3.975 çıktı tokenı, 16,04 ve 14,68 araç çağrısı kullandı. Eşli ortanca fark Step 41 için −0,41 saniye ve +1 çıktı tokenı. Uzun denemeler iki modelde farklı görevlerde oluşuyor. League Table Step 19'da 229 saniye ve başarısız, Step 41'de 21 saniye ve başarılı. Ticket Scanner Step 19'da yaklaşık 24 ve Step 41'de 234 saniye, iki adaptörde de başarısız. Bu örnekler işleyiş farkını gösterir, tek başlarına genel üstünlük kanıtı değildir.

## Puansız sonuçlar

Step 19 koşusunda Base'de ASCII Table, Step 19'da Timesheet Invoice ve Ranked Choice birer HTTP 400 aldı. Sunucu logunda üç bağlam reddi var: 32.925, 34.017 ve 32.817 token. Slot kapasitesi 32.768. Bu üç deneme puanlamadan çıkarıldı. Ajan zaman aşımı kaydedilmedi. Step 41 thinking kapalı koşusunun 60 denemesi puanlandı.

## Kanıtlar

- [Step 19 ledger](../artifacts/eval-20261207-step19-q4-nothink/episodes.jsonl), [özet](../artifacts/eval-20261207-step19-q4-nothink/summary.json) ve [sunucu logu](../artifacts/eval-20261207-step19-q4-nothink/llama.log).
- [Step 41 ledger](../artifacts/eval-20261207-step41-q4-nothink/episodes.jsonl) ve [özet](../artifacts/eval-20261207-step41-q4-nothink/summary.json).
- Eşli başarı istatistiklerinde [repo hesaplayıcısı](../src/spark_opencode_rl/evaluate.py) kullanıldı. Bootstrap 10.000 tekrar, seed 41. Dört sonucu da olan alt küme için betimsel bootstrap ayrı hesaplandı.

