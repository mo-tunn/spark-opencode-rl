# Spark 1.7B eğitim kaydı · Optimizer adımı 1–9

Kesim noktası `train-20261202e/checkpoints/00009-00029`. Bu dosya checkpoint'i üreten `train-20261202a`, `train-20261202b` ve `train-20261202e` koşularını, son koşuda `g00029` sonuna kadar kapsar. Başka pilotlar, optimizer adımı üretmeyen ara lansmanlar ve `g00029` sonrasındaki denemeler özetin dışında. `raw-sealed/` dizini kaynak koşuların orijinal kayıtlarını içerir, dolayısıyla kesim sonrası bir satır orijinal dosyada bulunabilir. Kesime göre filtrelenmiş kayıtlar ana dizindeki JSONL dosyalarıdır.

## Reward, sinyal ve tokenlar

| Ölçüm | Sonuç |
|---|---:|
| Kayıtlı grup | 30 |
| Dört puanlı episode’la tamamlanan grup | 21 |
| Sıfır advantage veren grup | 12/21 (%57,1) |
| Karışık ödüllü ve optimizer adımı üreten grup | 9/21 (%42,9), tüm kayıtlı grupların 9/30’u (%30) |
| Eksik grup | 9/30 |
| Episode deneme kaydı | 126 |
| Puanlanan | 95, 45 başarılı ve 50 başarısız |
| Puanlanmayan | 31, tamamı replay parity reddi |
| Optimizer’a giren | 36, 19 başarılı ve 17 başarısız |
| Benzersiz görev | 26 denenen, 23 puanlanan, 7 gradiente giren |
| Reward std, tam gruplar | Ortalama 0,221652, medyan 0, örneklem std |
| Reward std, karışık gruplar | Ortalama 0,517189, medyan 0,5, aralık 0,5–0,577350 |
| Reward std, tüm puanlı episode’lar birlikte | 0,501956 |
| Puanlanan episode’ların aktif action tokenları | 60.004 |
| Tam ama eşit ödüllü gruplardaki aktif tokenlar | 30.689, optimizer’a girmedi |
| Eksik grupların puanlanan episode’larındaki aktif tokenlar | 7.288, optimizer’a girmedi |
| **Sıfır olmayan advantage ile loss’a giren token** | **22.027**, 7.252 pozitif ve 14.775 negatif advantage |
| Loss token / optimizer adımı | Ortalama 2.447,44, medyan 1.853, aralık 1.065–6.305 |
| Loss token / optimizer’a giren episode | Ortalama 611,86, medyan 401,5, aralık 94–2.742 |
| Loss token / katkı veren benzersiz görev | Ortalama 3.146,71, 7 görev üzerinden |
| Loss token / tüm benzersiz denenen görevler | Ortalama 847,19, katkı vermeyenler dahil |
| Model çağrısı / puanlanan episode | Ortalama 8,09, medyan 7, aralık 2–15 |
| Model çağrısı / optimizer’a giren episode | Ortalama 7,97, medyan 7, aralık 2–15 |

21 tam grubun başarı sayısına göre dağılımı `0/4 → 7`, `1/4 → 3`, `2/4 → 2`, `3/4 → 4`, `4/4 → 5`. Eksik grupların advantage’ı hesaplanmadı. Ham episode satırında verifier reward alanı dolu olsa bile `scored=false` olan denemeleri başarı/başarısızlık paydasından çıkardım.

Loss tokenı her geçerli action çağrısının completion mask’indeki etkin konumlardan saydım ve puanlanan 95 episode’un ham trace’iyle birebir doğruladım. 60.004 aktif tokenın %36,7’si güncellemeye girdi. 22.027 tokenın tamamı sıfır olmayan episode advantage’ı taşıyordu. Bu, clipping sonrası her tokenın ayrı ayrı sıfır olmayan gradyanı olduğunu ölçmez. Her episode grubun toplam ağırlığının 1/4’ünü alır. Bu yüzden negatif advantage tarafındaki ham token sayısının yüksekliği, negatif reward’un loss’ta aynı oranda daha ağır olduğu anlamına gelmez.

## Optimizer adımları

Advantage değerleri aşağıda yuvarlanmıştır. JSONL ve CSV dosyalarında orijinal float değerleri, loss, gradient norm, episode ID ve adapter hash’leri bulunur. Formül `A = (reward − grup ortalaması) / (örneklem std + 0,0001)`.

| Adım | Grup | Görev | Reward | Advantage | Reward std | Loss token |
|---:|---|---|---|---|---:|---:|
| 1 | g00003 | `py-timesheet-pay--raise-overtime-threshold` | `[1,1,0,0]` | `[+.866,+.866,−.866,−.866]` | 0,577350 | 1.065 |
| 2 | g00009 | `py-invoice-series--yearly-restart` | `[0,0,0,1]` | `[−.500,−.500,−.500,+1.500]` | 0,500000 | 3.785 |
| 3 | g00012 | `py-shop-tax--free-shipping` | `[1,1,0,1]` | `[+.500,+.500,−1.500,+.500]` | 0,500000 | 1.576 |
| 4 | g00018 | `py-tide-table--next-high-water` | `[1,1,1,0]` | `[+.500,+.500,+.500,−1.500]` | 0,500000 | 1.592 |
| 5 | g00023 | `py-survey-nps--nps-promoters` | `[1,0,1,1]` | `[+.500,−1.500,+.500,+.500]` | 0,500000 | 2.278 |
| 6 | g00024 | `py-astro-units--implement-format-duration` | `[0,0,0,1]` | `[−.500,−.500,−.500,+1.500]` | 0,500000 | 2.185 |
| 7 | g00025 | `py-ev-charging--dc-price` | `[0,1,0,1]` | `[−.866,+.866,−.866,+.866]` | 0,577350 | 1.853 |
| 8 | g00026 | `py-astro-units--implement-format-duration` | `[0,0,0,1]` | `[−.500,−.500,−.500,+1.500]` | 0,500000 | 6.305 |
| 9 | g00029 | `py-shop-tax--free-shipping` | `[1,1,1,0]` | `[+.500,+.500,+.500,−1.500]` | 0,500000 | 1.388 |

9. adımın dört episode’unda sırasıyla **335, 427, 532 ve 94** loss token ve **10, 10, 8 ve 2** model çağrısı vardı. Upstream GRPO loss `−0,0007306705`, gradient norm `0,8856907`, optimizer süresi `91,33 s`. Adapter digest `2e50d6…f1bafb` → `0110b7…1a470`. Ayrı proses reload kaydı pakette.

## Kullanılan ayarlar

| Adımlar | Run | Token / çağrı | Token / episode | Action / süre | Thinking | Loss token / güncellenen episode | Uzunluk sınırını gören güncellenen episode |
|---|---|---:|---:|---|---|---:|---:|
| 1–3 | `train-20261202a` | 512 | 4.096 | 12 / 180 s | Kapalı | 535,50 | 2/12 |
| 4–7 | `train-20261202b` | 512 | 4.096 | 12 / 180 s | Kapalı | 494,25 | 2/16 |
| 8–9 | `train-20261202e` | 2.048 | 8.192 | 16 / 240 s | Kapalı | 961,63 | 2/8 |

Model: `XHToken/Spark-X2.6-1.7B`, revision `0e60633b345b19ba9f56ed1fda197acd271e8546`, dondurulmuş BF16 taban. OpenCode 1.19.6, tek L40S. LoRA `r=16`, `alpha=32`, dropout 0, 16.748.032 eğitilebilir parametre. TRL 1.19.0 GRPO loss, AdamW `1e-5`, `beta=0`, gradient clip 1, bir adımda bir görev ve dört bağımsız episode. Sampling: temperature 1, top-p 1, top-k 0, repetition penalty 1. Üretim cache’li Spark eager, parite cache’siz tam dizi, sınırlar MAE 0,03 ve max hata 0,22. Yeni SDPA/parite yolu 9. adım checkpoint’inden sonra devreye girdi. `reasoning_effort=high` son iki run manifestinde yazılı olsa da thinking kapalıydı. Reasoning tokenları için ayrı bir ölçüm yok.

İlk iki profil birlikte optimizer’a giren episode başına 511,93 token, 2.048 profili ise 961,63 token işledi. Bu fark yaklaşık 1,88 kat. 2.048 profili sadece iki update içeriyor ve görevler/profil birlikte değiştiği için farkın ne kadarının token limitinden geldiği ölçülemiyor. `length` görülen çağrı sayısı optimizer’a giren 36 episode’da 6 engine çağrısı, bunların 5’i action; bu sayaç, episode düzeyindeki tüm durma nedenlerinin yerine geçmez.

## LFM3 karşılaştırmasının doğrulanması

LFM3 dashboard verisinden `model=LiquidAI/LFM3-1.7B`, `harness=opencode` ve optimizer adımı 1–9 filtrelendi. **17 grup ve 445.492 eğitim tokenı yalnızca OpenCode adaptörüne ait.** Hermes aynı kesimde 13 grup, Pi 36 grup. OpenCode için 8 rollout/grup ayarından 17×8=136 grup üyesi çıkar. Dashboard’un `batch/samples_per_step` metriği aynı kesimde toplam yaklaşık **131** örnek raporluyor. Upstream bu metriği forward tokenlarını ortalama dizi uzunluğuna bölerek topluyor; iki rakam da bizim 36 tekil, adı belli episode’umuzla birebir aynı ölçü değildir. **445.492 / 22.027 ≈ 20,22×** token hacmi farkı. LFM3 için yalnızca sıfır olmayan advantage’lı tokenların sayısı ve erken adımlardaki reasoning token dökümü erişilen telemetride ayrı alan olarak bulunmuyor. Dolayısıyla aradaki 20,22× farkın nedensel dağılımı çıkartılamıyor. [Dashboard verisi](https://harness-hub-harness-adapters-rl.hf.space/api/state) · [LFM3 model kartı](https://huggingface.co/harness-hub/LFM3-1.7B-opencode#training)

## Paket dosyaları

- `optimizer-steps.jsonl` ve `.csv`: 1–9. adımlar, orijinal TRL metrikleri ve episode eşleştirmesi.
- `groups-through-step-9.jsonl` ve `episodes-through-step-9.jsonl`: grupların ve denemelerin kesime kadar tüm satırları; satır bazında reward, skorlanma durumu, çağrı, mask tokenı, varsa gerçek advantage ve ret sebebi.
- `tasks.csv`: görev başına deneme ve loss token toplamı. `scored-trace-mask-audit.jsonl`: ham trace SHA-256, çağrı sayısı, mask sayımı ve uzunluk duruşları.
- `resolved-config.json`, `raw-sealed/`: etkin ayarlar, manifestler, launch kayıtları, ham makine okunabilir loglar ve Git revizyonundan çıkarılıp launch SHA-256 değerine karşı doğrulanmış üç TOML dosyası. CLI günlükleri çalıştırma transkriptidir; kaynak checksum envanterine dahil değildir.
- `summary.json`, `checkpoint-manifest.json`, `checkpoint-reload-proof.json`: tüm ölçüler, LFM3’ün ilk 9 adımına ait seçilmiş ham dashboard alanları ve checkpoint kimliği.
