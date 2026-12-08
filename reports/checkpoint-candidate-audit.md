# Spark OpenCode checkpoint seçimi

**Yeni doğrulama adayı Step 41 (`00041-00113`).** Step 19, mevcut doğrulama kayıtlarına dayanan referans adaptör. Step 41’i seçme gerekçesi, önceden taranmış görevlerle yapılan eğitimin tamamlandığı sınırda bulunması ve Step 19’dan sonra anlamlı miktarda yeni eğitim sinyali alması. Step 41’in elde tutulan görevlerde başarı oranı henüz ölçülmedi. Bu inceleme kaydedilmiş ağırlıkları ve logları kullandı. Yeni model çıkarımı, validation veya final test çalışmadı. [Step 41 yükleme kanıtı](../artifacts/train-20261205-modal31-launch/checkpoint-proof-00041.json)

## 64 adımın eğitim denetimi

LoRA tensörlerini diskten okudum. 64 checkpoint’in her birinde manifestteki adapter hash’i eşleşti, 336 tensör sonluydu ve optimizer kayıtları aynı checkpoint zincirini izledi. Her güncellemenin aynı policy sürümünden dört farklı seed ve karma reward aldığı doğrulandı. Paralel çalışırken kaydedilen ek skorlar, eğitimde kullanılan dört rollout’un dışında tutuldu. Tüm adımlarda öğrenme oranı `1e-5`, kayıtlı gradyan normu 0,146–0,886 ve en yüksek ortalama TRL clipping oranı %0,21’di. Ölçülen göstergeler sayısal bir kopuş göstermiyor. Ağırlık değişimi, her katmanda `ΔW = (α/r)BA` üzerinden birleştirilmiş Frobenius normuyla ölçüldü. Bu norm policy’nin davranışını veya validation başarısını doğrudan ölçmez. [64 adımın ham denetimi](../artifacts/checkpoint-selection-audit.json) · [Hesaplama kodu](../scripts/audit_checkpoint_candidates.py)

| Adımlar | Bu bölümde loss’a giren token | Birikimli loss tokenı | Birikimli farklı görev | Step 19’a ağırlık uzaklığı |
| --- | ---: | ---: | ---: | ---: |
| 1–3 | 6.426 | 6.426 | 3 | 0,143 |
| 4–9 | 15.601 | 22.027 | 7 | 0,089 |
| 10–16 | 24.704 | 46.731 | 14 | 0,024 |
| 17–19 | 10.328 | 57.059 | 15 | 0,000 |
| 20–27 | 25.770 | 82.829 | 23 | 0,054 |
| 28–31 | 12.187 | 95.016 | 27 | 0,075 |
| 32–41 | 33.836 | 128.852 | 33 | 0,121 |
| 42–44 | 6.102 | 134.954 | 36 | 0,133 |
| 45–49 | 20.054 | 155.008 | 41 | 0,153 |
| 50–64 | 91.850 | 246.858 | 56 | 0,203 |

## Mevcut doğrulamaların istatistiği

| Karşılaştırma | Eşleşme / görev | İlk kol | İkinci kol | Fark | Görev düzeyinde kesin p |
| --- | ---: | ---: | ---: | ---: | ---: |
| Step 19 koşusu, base → adaptör | 28 / 8 | 15 | 14 | −3,6 pp | 1,00 |
| Step 64 koşusu, base → adaptör | 21 / 7 | 11 | 7 | −19,0 pp | 0,25 |
| İki koşunun ortak ve puanlı seed’leri, Step 19 → Step 64 | 15 / 5 | 6 | 6 | 0,0 pp | 1,00 |
| Ortak seed’ler, zaman aşımı başarısızlık sayıldığında, Step 19 → Step 64 | 27 / 7 | 9 | 8 | −3,7 pp | 1,00 |

Kesin test görev içindeki seed’leri birlikte tutuyor ve eşli farkın işaretini görev düzeyinde çeviriyor. Yüzdelik bootstrap 30.000 kez bütün görevleri yeniden örnekliyor. İki adaptörün ortak puanlı 15 eşleşmesindeki %95 aralık yaklaşık **−20 ile +20 pp**. Step 64’ün kendi base’ine göre −19 pp farkı üç görevden kaynaklanıyor. O karşılaştırmanın yüzdelik bootstrap aralığı sıfırın altında kalırken, yalnızca üç görev sonuca net katkı verdiğinden kesin görev testi p=0,25. Bu kadar az görevle bootstrap aralığı keşif amaçlı. Zaman aşımları 0 sayılan 27 ortak eşleşmede base de iki koşu arasında bir net başarı kaybetti (`12 → 11`). Aynı 27 eşleşmede iki adaptör de kendi base’inin üç başarı gerisinde. Altyapı arızaları ve hiç çalışmayan eşleşmeler puansız bırakıldı. [İstatistik çıktısı](../artifacts/checkpoint-selection-audit.json) · [Step 19 sonuçları](step19-interim-evaluation.md) · [Step 64 sonuçları](../artifacts/step64-interim-eval/colab-fp16/episodes.jsonl)

## Step 41’i doğrulamaya değer kılan kanıt

- **Eğitim koşulu.** Step 19 → 41 arasında 18 ek özgün görev, 22 güncelleme ve 71.793 loss tokenı birikti. Bu bölüm önceden taranmış görevlerle, 240 saniye ve 12.288 model context ayarıyla yürüdü. Step 41’den sonraki adımlar daha geniş taranmamış havuza geçti, ardından inference backend’i, süre ve context ayarları değişti. Adayı bu faz sınırında seçtim. Sonraki değişikliklerin genel performansa etkisi mevcut kayıtlardan ayrıştırılamıyor. [Eğitim kayıtları](../docs/progress.md)
- **Aynı eğitim görevlerine ikinci bakış.** Aynı görev girdileri ve kaydedilmiş ana runtime ayarlarıyla tekrar görülen dokuz görevde, Step 27–30 policy’lerinden Step 37–40 policy’lerine doğru **5/36 → 9/36** başarı kaydedildi. Üç görev iyileşti, altısı eşit kaldı. İyileşen üç görev, ilk karşılaşmada güncelleme üreten LRU, mutfak sıralaması ve CSV şeması görevleriydi. Farklı seed’ler kullanıldı. Dolayısıyla bu, eğitimde görülen görevlerde olumlu bir işaret ve genelleme için sınırlı kanıt. [Tekrarlanan görev kayıtları](../artifacts/checkpoint-selection-audit.json)
- **Ağırlık değişimi.** Step 19’a efektif LoRA ağırlık uzaklığı Step 31’de 0,075, Step 41’de 0,121 ve Step 64’te 0,203. Ardışık adım ölçümleri Step 41 çevresinde ani sıçrama göstermiyor. Step 31, daha az ağırlık uzaklığına öncelik verilirse yedek aday. Step 41’i seçme kararında yeni görevlerdeki eğitim kapsamına ve taranmış görev fazını tamamlamasına öncelik verdim. [Adım bazlı ağırlık ölçümleri](../artifacts/checkpoint-selection-audit.json)

## Bir sonraki doğrulama

Tek aday olarak Step 41’i base ile, seçimde kullanılmamış ve önceden dondurulmuş bir validation listesinde karşılaştır. Görevleri, seed’leri, precision’ı, OpenCode sürümünü ve token/süre limitlerini iki kolda sabitle. Birincil ölçüt süre içinde verifier testlerini geçen görev oranı. Altyapı hatalarını ayrı kaydet. Başarı başına toplam süre ile her iki kolun da çözdüğü eşleşmelerde çıktı tokenı, araç çağrısı ve süreyi ayrıca raporla. 30 görevde iki net başarı +6,7 puandır. Bu büyüklükteki bir farkı tek 30 görevlik koşuda hassas ölçmek zordur. [Deney protokolü](../Spark-OpenCode-RL-Codex-Master-Prompt.md#13-minimal-paired-evaluation-ve-istatistiksel-analiz)
