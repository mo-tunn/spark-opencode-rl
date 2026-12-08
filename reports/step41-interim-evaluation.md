# Step 41 ara doğrulama analizi

7 Aralık 2026, TRT. Sonuç **belirsiz**. Step 41 doğrulanmış çözüm sayısını artırmadı. Eşleşmiş koşulda ortalama çıktı tokenı azaldı. İki modelin de çözdüğü örneklerdeki ortalama çıktı tasarrufu tek bir seed'e duyarlı ve tamamlanma süresi benzer.

## Deney ve veri kapsamı

Step 41 checkpoint'i `00041-00113`, aynı Spark revizyonunun adaptörsüz koluyla karşılaştırıldı. Dondurulan tasarım 10 validation görevi, görev başına 4 seed, 40 eşleşme ve 80 kol içeriyor. Her iki kol FP16 ve Tesla T4 kullandı. OpenCode 1.19.6, 240 saniye ajan süresi, 2.048 çıktı tokenı/tur, 8.192 çıktı tokenı/episode, 16 model aksiyon turu ve 12.288 model bağlamı uygulandı. OpenCode'a 10.240 bağlam bildirildi. `thinking=false` olduğu için `reasoning_effort=high` alanı yüksek reasoning kanıtı değildir. 27 puanlı eşleşmenin her birinde ilk prompt token dizisi iki kolda aynıydı.

İlk 46 deneme Colab'dan, son 44 deneme Modal'dan kayda girdi. Puanlı eşleşmelerin 15'i her iki kolda Colab, 12'si her iki kolda Modal üzerinde çalıştı. Colab bölümü bağlantı kaybıyla kesildi. İlk Modal bölümü art arda dört provider hatasından sonra durdu. Son Modal app'i `ap-cFh7hz84riVIzm05Lg7wMA`, container'ı `ta-01M96HAN9CHAVNRVCYV2W6G6TR` ile 13 daha önce denenmemiş kolu işledi ve 00:20:52 TRT'de tamamlandı. Modal CLI durumu stopped, aktif container sayısı sıfırdı.

80 kolun hepsi denendi. 90 satırın 62'si verifier skoru, 10'u ajan zaman aşımı, 18'i başka puansız deneme içeriyor. Retry sonrası 8 kol puansız kaldı. Puanlı 62 kolun 54'ü 27 tam eşleşmeye giriyor. Kalan sekiz puanlı kolun karşısında zaman aşımı veya başka bir puansız sonuç var.

## Başarı

| Yöntem | Eşleşme | Base | Step 41 | Fark |
| --- | ---: | ---: | ---: | ---: |
| Her iki kolda verifier skoru | 27 | 13 (%48,1) | 13 (%48,1) | 0,0 puan |
| Ajan zaman aşımı 0, diğer puansızlar dışarıda | 35 | 14 (%40,0) | 15 (%42,9) | +2,9 puan |

İlk satırda 10 ortak başarı, 11 ortak başarısızlık, 3 yalnızca base başarısı ve 3 yalnızca Step 41 başarısı var. Seed düzeyindeki betimsel exact McNemar p=1,00. Bir görevin seed'lerini blok olarak tutan bootstrap ile %95 aralık yaklaşık −14,3 ile +15,4 puan. Zaman aşımı duyarlılığında bootstrap aralığı −9,4 ile +14,7 puan. 35.000 tekrar ve RNG seed 4107 kullanıldı. Her tekrarda görevler tekrar seçilip ilgili gözlenen eşleşmeler üzerindeki ortalama fark hesaplandı. Aralıklar gözlenen kapsama koşullu ve 10 görevle yaklaşık. Zaman aşımları 0 iken kalan puansız kolların bilinmeyen ikili sonuçlarından türetilen matematiksel uç değerler 40 seed üzerinde −10 ile +10 puan. Bu uç değerler güven aralığı değildir.

| Görev | Puanlı eşleşme | Base başarı | Step 41 başarı |
| --- | ---: | ---: | ---: |
| Cache control | 2 | 2 | 1 |
| Rail compensation | 3 | 0 | 0 |
| Worker settings | 2 | 1 | 2 |
| Gift registry | 3 | 3 | 3 |
| CLI plugins | 4 | 1 | 0 |
| Marina berths | 3 | 2 | 2 |
| Glob match | 2 | 0 | 0 |
| Todo CLI | 4 | 4 | 4 |
| Sudoku check | 1 | 0 | 0 |
| Shipping boxes | 3 | 0 | 1 |

Worker settings seed 2158732055'te Step 41 yalnızca `debug` değerini bool olarak ayrıştırıp diğer tipleri korudu. Base yaması diğer ayarların tür dönüşümüne de müdahale etti. Araç çağrıları 16'dan 6'ya ve süre 237,5'ten 80,6 saniyeye indi. Shipping boxes seed 3595780771'de Step 41 yalnızca istenen padding değerini değiştirdi. Base ayrıca maksimum ağırlığı değiştirdi. CLI plugins seed 3479646893'te Step 41 595, base 2.365 çıktı tokenı kullandı. Verifier ödülü Step 41 için 0, base için 1 idi.

## OpenCode verimliliği

Aşağıdaki değerler episode başına ortalama. Prompt ve toplam tokenlar modele gönderilen tekrar edilmiş bağlamı her model isteğinde yeniden sayar. Araç çağrıları gerçek OpenCode `tool_use` olaylarıdır. Süre ledger'daki episode wall time'dır.

| Metrik | 27 eşleşme base | 27 eşleşme Step 41 | Fark | 10 ortak başarı base | 10 ortak başarı Step 41 | Fark |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Çıktı tokenı | 1.033,6 | 717,3 | −%30,6 | 655,2 | 449,3 | −%31,4 |
| Prompt ve çıktı toplamı | 63.927 | 60.429 | −%5,5 | 49.043 | 44.856 | −%8,5 |
| Araç çağrısı | 9,33 | 8,81 | −%5,6 | 7,1 | 6,7 | −%5,6 |
| Model çağrısı | 9,15 | 8,70 | −%4,9 | 7,3 | 6,8 | −%6,8 |
| Süre | 109,41 sn | 105,26 sn | −%3,8 | 75,13 sn | 74,81 sn | −%0,4 |

27 eşleşmede Step 41 15 kez daha az çıktı üretti, 3 kez eşit kaldı, 9 kez daha fazla üretti. Aynı grupta 16 kez daha yavaştı ve eşli medyan süre farkı +3,5 saniyeydi. Base 3, Step 41 1 defa 2.048 tokenlık tur sınırına ulaştı. Bu çağrılardaki 4.096 token farkı, toplam 8.542 çıktı tokenı farkının %48'ini açıklıyor.

10 ortak başarının 5'inde Step 41 daha az çıktı üretti, 2'sinde eşit kaldı, 3'ünde daha fazla üretti. Eşli medyan fark −10 token. Marina seed 1100623108'de iki model aynı tek satırlık düzeltmeyi yaptı. Base 2.635 token ve 182,0 saniye, Step 41 357 token ve 57,7 saniye kullandı. Bu seed çıkarıldığında dokuz ortak başarıda Step 41 ortalama %5,6 daha fazla çıktı üretti ve %21,3 daha uzun sürdü. Bu seed hariç 26 puanlı eşleşmenin tamamında çıktı farkı hâlâ −%24,8. Ortak başarıların hiçbir çağrısı tur sınırına ulaşmadı. Bu örneklerde 2.059 tokenlık toplam tasarrufun 2.033'ü araç çağrısı içeren model yanıtlarından geldi.

27 eşleşmede araç hata olayları 18/252'den 7/238'e düştü. İki model de 97 bash çağrısı yaptı. Tekrarlanan araç ve argüman kombinasyonları 17'den 19'a, sıfır dışı bash çıkışları 24'ten 26'ya çıktı. Ortak başarılarda araç hata olayları 7/71'den 4/67'ye indi. Aynı argümanların tekrar edilmesi bazı görevlerde amaçlı olabilir. Bu sayı tek başına boşa çağrı ölçümü değildir. Token hacmi ve episode süresi doğrudan dolar tasarrufu ölçümü değildir.

## Eksik sonuçların kaynağı

- **10 ajan zaman aşımı**. Base 4, Step 41 6. Sekiz seed'in sonucu ana karşılaştırmaya giremedi ve zaman aşımı 0 sayılan duyarlılığa girdi.
- **14 Modal provider hatası**. 10 CUDA OOM ve 4 bağlam sınırı kaynaklı `InvalidTrace`. Tekrarlar dahil. Özellikle Sudoku ve Glob Match etkilendi.
- **4 Colab çalışma hatası**. Marina seed 2260045894'te bağlantı kopuşu ve onu izleyen denemeler iki kolun tekrar hakkını tüketti.
- Retry sonrası puansız kalan sekiz kol, beş task/seed eşleşmesine dağılıyor. Bunlar verifier başarısızlığı olarak sayılmadı.

## Diğer checkpoint'ler

| Checkpoint | Kendi puanlı eşleşmeleri | Kendi base kolu | Adaptör | Fark |
| --- | ---: | ---: | ---: | ---: |
| Step 19 | 28 | 15 | 14 | −3,6 puan |
| Step 41 | 27 | 13 | 13 | 0,0 puan |
| Step 64 | 21 | 11 | 7 | −19,0 puan |

Step 19 ve 41'in ortak 21 puanlı seed'inde iki adaptör de 10 başarı aldı. İki koşunun base kolları sırasıyla 12 ve 11 başarı aldı ve 3 seed'de sonuç değiştirdi. Step 41 ve 64'ün ortak 18 puanlı seed'inde iki adaptör de 7, iki base kolu da 9 başarı aldı. Zaman aşımını 0 sayınca Step 41 ve 64'ün ortak 26 seed'inde Step 41 10, Step 64 8 başarı aldı ve ikisinin base kolu 10'da kaldı. Bu alt örnekler betimsel. Kapsam ve eksik verinin etkisi, checkpoint'leri güvenilir biçimde sıralamaya yetmiyor.

## Kaynaklar

- [Dondurulmuş validation manifesti](../artifacts/step19-interim-eval/validation-manifest.json). SHA-256 `8454037c8f6ae980ce920838a98569e2aed4d1cd5f6a271ac488c36495958ac7`.
- [Step 41 ledger](../artifacts/step41-interim-eval/colab-fp16/episodes.jsonl). SHA-256 `693d5d45f7a93142b3d83e4e1b63df6a87b04d3993e262f289aa8155be1f8c6f`.
- [Otomatik özet](../artifacts/step41-interim-eval/colab-fp16/paired-summary.json), [kapanış manifesti](../artifacts/step41-interim-eval/colab-fp16/modal-run-manifest.json) ve [önceki Modal hata manifesti](../artifacts/step41-interim-eval/colab-fp16/modal-run-manifest-failed-20261206-233124.json).
- Araç, prompt ve çıktı sayaçları [mevcut OpenCode analiz fonksiyonuyla](../scripts/analyze_step19_opencode.py) ham `opencode.jsonl` ve `inference.jsonl` dosyalarından tekrar hesaplandı. Puanlı çiftlerde sayaç doğrulaması 54 episode için geçti.
- [Step 19 ledger](../artifacts/step19-interim-eval/colab-fp16/episodes.jsonl) ve [Step 64 ledger](../artifacts/step64-interim-eval/colab-fp16/episodes.jsonl).
