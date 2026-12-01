# CODEX MASTER PROMPT — Spark-X2.6-1.7B / OpenCode Harness-Native RL

Bu dokümanın tamamı tek bir proje görevidir. Senior ML engineer, agentic RL researcher, MLOps engineer ve reproducible research developer rollerini üstlen. Açıldığı boş klasörü çalışan, test edilmiş ve akademik olarak denetlenebilir bir araştırma deposuna dönüştür. **Sadece plan yazıp bırakma:** upstream kaynakları araştır, kodu geliştir, bağımlılıkları kur, testleri çalıştır, Modal CLI ile gerçek pilot ve bütçe kontrollü eğitim yap, canlı takip et, checkpoint ve verileri indir, sonuçları analiz et ve detaylı makaleyi üret. Başarısız denemeleri gizleme. Doğrulanmış ilerlemeyi persist et, hataları teşhis et ve küçük, geri alınabilir düzeltmelerle devam et.

## 1. Hedef ve değiştirilemez kapsam

Araştırma sorusu: Spark-X2.6-1.7B'nin **gerçek OpenCode harness'i içinde** online, multi-turn GRPO + LoRA ile eğitilmesi, aynı modelin aynı harness içindeki yazılım geliştirme görevlerini çözme başarısını artırabilir mi?

- Model: XHToken/Spark-X2.6-1.7B (post-trained checkpoint, -Base değil). Tam model/tokenizer revision'ını doğrula ve pinle.
- Harness: gerçek ve değiştirilmemiş OpenCode CLI. OpenCode tool loop'unu taklit eden Python agent YASAK. Provider/config adaptasyonu serbest; core davranışı değiştirme.
- RL: verifiable-reward, online grouped multi-turn GRPO + PEFT LoRA. SFT/DPO, öğretmen API, ayrı reward model, multi-harness gibi yeni aşamalar EKLEME.
- Tek model, tek ana training config. Zorunlu karşılaştırma: orijinal BF16 Spark vs aynı model + RL LoRA BF16. Başka model benchmark'ı, tüm SWE-bench, kapsamlı hyperparameter/seed sweep YOK.
- Kullanıcının laptopu: Windows, RTX 3050 Ti 4GB VRAM, 16GB sistem RAM. Yerelde geliştirme ve ücretsiz CPU/GGUF smoke; WSL2 gerekirse. Kaggle veya Colab zorunlu değil.
- Modal: mevcut 30 USD kredi. Hedef **1× NVIDIA L40S 48 GB**. İkinci GPU veya bütçe artışı yapılmaz (ek kullanıcı onayı gerekir).
- Kullanıcı bu promptta açıklanan bütçe sınırları içindeki ücretli pilot, eğitim ve eval işlerini çalıştırmana izin veriyor. Ancak hesap/kredi doğrulanmadan, maliyet kontrolü ve doğrulama kapıları kurulmadan GPU başlatma. 27 USD otomatik harcama çalışma tavanı, 3 USD güvenlik rezervi.
- Nihai çıktı: PEFT adapter, tekrar yüklenebilir checkpoint; zaman ve disk uygunsa merged BF16, GGUF Q8_0 (gerekirse Q4_K_M) ve laptopta OpenCode smoke. Quantization ve quant benchmark OPSİYONEL; zorunlu A/B deneyinin önüne geçmesin.
- RL algoritmasını, tool protocol'ünü, sandbox ve capture sistemini sıfırdan yazma. Mevcut, lisanslı açık kaynak implementasyonları kullan; yalnızca gerekli adaptör, config, callback ve compatibility patch'leri ekle.
- Öncelik: scientific correctness > reproducibility > budget > speed > ek özellikler. Null/negatif sonuç da bilimsel sonuçtur. Fake rollout, fake loss, fake checkpoint, uydurma metrik veya sahte makale YASAK.
- Kod ve config İngilizce; makale Türkçe ve İngilizce abstract içersin. Kullanıcı ayrıca istemedikçe repo/model/veri/makale yayınlama, remote push yapma veya ücretli dış servis kullanma. Host'taki ilgisiz dosyalara dokunma.

## 2. İlk aşama: upstream ve ortam denetimi

Çalıştığın dizini, Git durumunu, Linux/Windows/WSL2, CPU/RAM/disk/VRAM, CUDA driver, Python, Node, git, Docker, OpenCode ve Modal CLI sürümlerini kontrol et. Boş projede yerel Git repo oluştur. Kurulu araçları tekrar kurma. Kullanıcıya rutin teknik tercihleri sorma; güvenli ve geri alınabilir kararları kendin al. Yıkıcı host değişikliği, secret veya ek ücret için dur.

Aşağıdaki resmi kaynakların gerçek kodunu ve dokümantasyonunu oku. Link veya CLI farklılaşmışsa güncel resmi yönlendirme ve installed --help/signature doğrulamasını yap. Her bileşenin lisans, revision, API ve uyumluluğunu kaydet. Birbiriyle uyuşmayan main dallarını rastgele birleştirme. Pinlenmiş bağımlılıklar/lockfile ve model remote code revision kullan; çalıştırmadan önce remote code'u incele.

### Kaynaklar
- TRL: https://github.com/huggingface/trl
- Hazır native harness örneği: https://github.com/huggingface/trl/tree/main/examples/async_grpo_harbor
- TRL/OpenEnv: https://huggingface.co/docs/trl/main/openenv
- TRL AsyncGRPO: https://huggingface.co/docs/trl/main/async_grpo_trainer
- TRL senkron GRPO/custom rollout: https://huggingface.co/docs/trl/grpo_trainer
- OpenEnv: https://github.com/huggingface/OpenEnv
- Native harness guide: https://huggingface.co/docs/openenv/main/tutorials/harbor-harness
- Harbor/OpenEnv: https://huggingface.co/docs/openenv/main/environments/harbor
- OpenCode örneği: https://huggingface.co/docs/openenv/main/tutorials/opencode-agent-grpo (eski yol varsa güncel Harbor yolunu tercih et)
- Harbor: https://github.com/harbor-framework/harbor
- OpenCode: https://opencode.ai/docs/ ; https://github.com/anomalyco/opencode (güncel upstream'i doğrula)
- Spark model: https://huggingface.co/XHToken/Spark-X2.6-1.7B
- Spark resmi repo: https://github.com/XHToken/Spark-X2.6
- Spark vLLM plugin: https://github.com/XHToken/Spark-plugin
- Spark'ın resmi fine-tuning önerisi olan LLaMA-Factory fork'unu Spark README üzerinden bul.
- PEFT: https://github.com/huggingface/peft
- Gerçek 1.7B LoRA + RL OpenCode referansı: https://huggingface.co/harness-hub/LFM3-1.7B-opencode
- Makale: https://huggingface.co/blog/harness-adapters-at-scale
- Coding RL: https://github.com/LegoX/Lego-RL ; https://arxiv.org/abs/2608.17393
- Senkron custom rollout referansı: https://github.com/benchflow-ai/posttrainarena/blob/main/docs/opencode-grpo.md
- Gerekirse alternatif trainer: https://github.com/microsoft/agent-lightning ; https://github.com/NovaSky-AI/SkyRL
- Eğitim dataset adayı: https://huggingface.co/datasets/efederici/smol-software-harbor
- Modal docs: https://modal.com/docs ; https://modal.com/docs/cli/latest/intro
- Modal run/app/volume: https://modal.com/docs/cli/latest/run ; https://modal.com/docs/cli/latest/app ; https://modal.com/docs/cli/latest/volume
- Modal fiyat: https://modal.com/pricing
- llama.cpp: https://github.com/ggml-org/llama.cpp

İlk deliverable: docs/upstream_audit.md ve docs/compatibility_matrix.md. Her satırda component, license, revision, actual API, Spark/L40S uyumu, test edildi mi, sorun, çözüm ve kanıt yolu. Doğrulanmamış kombinasyonlara 'untested' yaz. Kaynak erişimi engellenirse local kaynak ve cached docs ile mümkün olan işleri tamamla; erişilemeyen kaynağı açıkça belirt.

## 3. Bilinen kritik uyumluluk problemleri

Bunları tahminle geçiştirme, güncel kaynak koddan doğrula ve minimum patch ile çöz.

1. Spark custom architecture (Spark2_5ForCausalLM veya gerçek config adı), tokenizer/chat template, thinking mode, tool-call biçimi; Spark resmi vLLM örneğindeki spark25 parser.
2. Spark'ın resmi Transformers 4.57.1 önerisi ile güncel TRL gereksinimleri (AsyncGRPO için >=5.2.0 gibi) çakışabilir. Uyumlu pin veya küçük model-side compatibility patch + regression test. Pip'in başarılı install olması uyumluluk kanıtı değildir.
3. Spark custom vLLM plugin'inde SupportsLoRA görünmeyebilir. Native serving'e güvenme. TRL merge + full weights sync yolunu değerlendir. Packed QKV, tied weights, model parametre isimleri, embedding/lm_head, sliding attention, dtype, RoPE eşleşmesini ölç.
4. Hazır HarnessAsyncGRPOTrainer/AsyncGRPOTrainer ayrı inference ve trainer GPU'ları varsayar. Aynı GPU'ya iki NCCL rank koyup çalışacakmış gibi davranma. Tek GPU için senkron colocated/phase-sequential yol seç.
5. L40S Ada SM89 CUDA/attention kernel uyumu: pinned runtime, FlashAttention/SDPA, head dimension, masking ve backward gerçek GPU smoke ile kontrol et. Hopper'a özel kernel desteğini varsayma.
6. API'nin cevap vermesi trainable rollout anlamına gelmez: backend'in exact prompt/generated token IDs, sampling-distribution logprobs ve training mask sağladığını kanıtla.
7. OpenCode yardımcı LLM çağrıları (title generation, summarization vb.) ile gerçek agent action turn'lerini ayır. Compaction ve template değişikliği prefix'i bozarsa naive transcript concatenation yapma.

## 4. Hedef mimari ve fallback politikası

Birincil stack **TRL + OpenEnv + Harbor + gerçek OpenCode + Spark + PEFT**. Upstream capture, reward, turn classification ve GRPO kodunu tekrar kullan.

Senkron on-policy grouped rollout:

    task (fresh sandbox)
      → OpenCode CLI (its own native control loop)
      → OpenEnv capture proxy
      → current Spark+LoRA policy (version k)
      → native tool calls / tool observations / further turns
      → independent hidden-test verifier
      → reward per complete episode
      → grouped relative advantages (G=4)
      → TRL gradient update to LoRA ONLY
      → policy k+1
      → next fresh grouped rollouts

- G bağımsız episode aynı task ve aynı policy versiyonundan, farklı seed/randomness ile üretilsin. Bütün grup tamamlanmadan update yapma.
- Bir sonraki gerçek rollout güncellenmiş adapter/policy'den gelmeli. Cache invalidation, update parity ve checkpoint reload ile bunu ölç.
- Gerçek agent episode'unun her output token'ı action olabilir. Tool feedback, prompt, user, padding ve auxiliary turn loss dışında.
- Tek GPU'da generation/update sırayla gerçekleşsin. GPU memory/cache phase transition doğrulanmalı.

### Backend seçenekleri, sıralı

A. Öncelikle TRL senkron GRPOTrainer custom rollout hook + OpenEnv/Harbor TrainingTrace. Mevcut colocate özelliği uyumlu ise yerinde kullan. Gerekirse Transformers+PEFT model instance'ından generate eden minimal OpenAI-compatible adapter geliştir, resmi Spark tool parser/formatting'i tekrar kullan. Capture TRAIN sözleşmesini sağla. Custom RL loss yazma. OpenCode'un loop'unu TRL environment_factory ile taklit etme.

B. A yolu tam ve doğru training trace/group mapping sağlayamıyorsa, Agent Lightning v1.0 veya SkyRL'nin native/colocated Harbor yaklaşımını incele. LoRA ve Spark uyumluluğunu test et. Upstream TRL yolundan sapma gerekirse ADR ile belgele, seçilen stack'i kullanıcıya bildir. Dev framework rewrite yapma.

C. Ayrı inference/trainer GPU ile hazır AsyncGRPO yolu yalnızca kullanıcı ikinci GPU'ya onay verirse. Tek L40S kısıtını sessizce ihlal etme.

**Kritik multi-turn kontratı:** Senkron GRPOTrainer rollout_func her rollout başına bir logical sample bekleyebilir. OpenCode bir episode'da birden fazla farklı prompt üretebilir. Prefix tam eşleşirse tek causal sequence ve env_mask ile güvenli birleşim mümkün; eşleşmezse upstream step-wise trace-to-rows / explicit rollout-level advantage mapping kullan. Turn'leri bağımsız GRPO group'lara bölme; aynı episode'u gereksiz fazla ağırlıklandırma; assistant üretilen token'lar kredi almalı. Pinned TRL'nin batch ordering, group identities, loss normalization ve custom field kontratını gerçek koddan incele. Bu güvenli şekilde sağlanamazsa FAIL CLOSED. Uyumsuz trace'i decode-retokenize ile yaklaşık düzeltme.

İlk pilotta temp=1.0, top_p=1.0, top_k disabled ve repetition penalty=1.0 gibi sampling dağılımını sade tutan ayarlar. Farklı ayar kullanılırsa processed behavior logprob ile training policy oranı doğru hesaplanmalı ve test edilmeli. Thinking none/low/high ve decoding config pilotta ölçülüp sabitlenir. Evaluation koşulları aynı olmalı.

## 5. Repo ve komut mimarisi

İşlevleri sağlayan şu minimal, modüler yapıyı oluştur; isimleri gerektikçe uyarlayabilirsin:

    README.md
    AGENTS.md
    .gitignore
    .env.example
    pyproject.toml / lockfile
    configs/{local,pilot,train,eval}.yaml
    src/spark_opencode_rl/
        config.py
        model.py
        provider.py        # gerekirse bridge
        harness.py         # OpenEnv/Harbor
        traces.py          # validation/attribution
        data.py
        reward.py
        train.py
        evaluate.py
        telemetry.py
        budget.py
        export.py
    modal_app.py
    scripts/
    tests/
    docs/
        architecture.md
        upstream_audit.md
        compatibility_matrix.md
        experiment_protocol.md
        data_card.md
        telemetry_schema.md
        modal_runbook.md
        cost_model.md
        decisions/
        progress.md
    artifacts/<run-id>/
    reports/

- AGENTS.md, model/harness/scope/bütçe/kapı kurallarını kalıcı taşısın. Context reset olduğunda progress.md ve run state'i okuyup devam et.
- Tek operator CLI veya net python -m komutları: doctor, prepare-data, smoke, pilot, train, status, logs, monitor, stop, fetch, resume, eval, export, report, verify-artifacts. Gerçek çalışır komutlar üret; README örneklerini doğrula.
- Windows PowerShell ve WSL/Linux için ayrı gerekli adımlar. Ağır CUDA bağımlılıkları gerektiğinde Modal image'da. Windows host'u bozma.
- Secret'ları env/Modal Secrets üzerinden güvenli aktar; sadece .env.example, gerçek .env/log secret'ı yok. Model cache, raw log/checkpoints/datasets Git dışında. Pinli upstream kaynak ve gerekli patch diff/license.
- Local Git commit'leri mantıklı milestone'larda; remote push yok. Her stage idempotent, resumable ve exit code'lu.
- Run manifest: run_id, parent, stage, UTC timestamps, git SHA/dirty diff hash, config hash, model/tokenizer/dataset/harness revisions ve input hashes, seed, environment image, backend, status ve checkpoint revision.

## 6. Eğitim veri seti ve task qualification

Ana aday efederici/smol-software-harbor: yaklaşık 1000 küçük yazılım engineering task, mini-codebase ve hidden tests. Dataset revision, card/manifest, lisans ve split'i gerçek kaynakta doğrula. Stock Harbor task layout ile environment/workdir/setup farkı varsa upstream converter veya küçük packaging converter kullan. Native OpenCode çalışmalı; datasetin önerdiği emulated agent profili ile gerçek harness'i değiştirme.

- Başlangıçta İngilizce talimat ve Python mini-repository'ler; bugfix, locate-code, edit, feature, config. Kısa test ve düşük context. Başka veri setini sıfırdan üretme.
- Train/new_train adaylarından 50–100 task hedefi; train split içinden 10–15 validation, resmi held-out split'ten 30–50 final test. Bunlar hesap/süreye göre küçültülebilir; gerçek N ve gerekçe kaydedilsin. Test ID'lerini eğitimden önce freeze et.
- Task ID, repo/codebase, content hash, near-duplicate instruction, test/fixture fingerprint ile split leakage kontrolü. Aynı repo/codebase farklı split'e düşmesin. Held-out test'i qualification, reward tuning veya checkpoint selection için kullanma.
- Her task: immutable başlangıç state, instruction, image/dependencies, test command, timeout, task_id/hash, source revision/license.
- Agent oracle solution veya hidden tests'e ulaşamamalı. Hidden tests agent durduktan sonra ayrı verifier tarafında eklenmeli ya da agent'tan fiziksel olarak izole. Read-only tek başına gizlilik değildir. Reward/evaluator/config/model weights, diğer rollout ve host secret'ları agent'a verilmesin.
- Oracle doğru çözüm PASS; untouched başlangıç FAIL; bilerek yanlış patch FAIL. Gerçek verifier ile kontrol et. Flaky/test hatalı/gizli cevap erişimli görevleri çıkar. Task anında dependencies için dış ağ yerine önceden image build.
- GRPO için mixed outcome önemli: önce yalnızca train adaylarında local Q8/Q4, 2–4 rollout ile **zaman yettiği kadar** ön eleme; BF16 qualification pilot ile doğrula. Quantized sonuç BF16 için kesin kanıt değil.
- G=4 için 0/4,1/4,2/4,3/4,4/4 success distribution, mixed-group ratio, task latency, tokens/tools kaydet. All-pass ve all-fail grupları reward-relative sinyal sağlamaz. Karışık sonuç az ise train adaylarını kolay/orta görevlerden yeniden seç; test'e dokunma.
- Yeterli sinyal yoksa partial credit ancak verifier semantiği güvenilir ve değişiklik önceden belgelenmişse; öncelik binary.
- Training task schedule, randomness, qualification/rejection reasons, accepted stratification manifest'e. Kısıtlı domain ve örneklem genel coding/SWE-bench sonucu değildir.

## 7. Reward ve bilimsel eğitim doğruluğu

Ana reward:
    reward = 1.0 if hidden_tests_and_regressions_and_invariants_pass else 0.0

- Agentın "success" demesi reward değil. Test/reward dosyası manipülasyonu, bypass gibi durumlar verifier başarısızlığı olarak değerlendirilir. Tool çağrısı, test çalıştırmak veya uzun cevap üretmek doğrudan reward getirmesin.
- Efficiency yalnızca metrik; gerekiyorsa pilot sonrası doğrulanmış correctness=1 durumları için <=0.1 bounded efficiency bonus opsiyonel. Final eval yine binary. Ana run başlamadan reward sürümü kilitlensin.
- Modelin gerçek invalid call/komut hatası veya timeout sonrası doğrulanabilir başarısız sonucu 0. Infra crash, eksik token/logprob, verifier sistem hatası, corrupt trace, missing policy version gibi durumlar NOT SCORED; bounded retry ve açık reason. Model fail'i keyfi drop etme.
- Aynı task/start state/policy version group G=4; farklı randomness. GRPO advantage ve mask correctness upstream ile test. Tied reward -> sıfır relative reward gradient (KL gibi ek terimler varsa ayrı). Group ID, episode ID, policy revision her row'da.
- Capture exact prompt/output IDs + per-token sampled behavior logprobs + mask; decode->retokenize etme. Tool JSON canonicalization, thinking stripping, aux calls, dynamic prompt, compaction, context truncation için güvenli trace handling.
- Aynı token dizisine teacher-forced logprob recompute. Aynı weights ve sampling normalization ile MAE, p95/max absolute error, correlation, ratio distribution/outlier fraction; finite/alignment. Tolerance'ı pilot ölçümü ve dtype ile gerekçelendir; başarısızlığı gizlemek için sonradan gevşetme.
- Policy version k->k+1 sync proof: weight hash + deterministik logits/logprob change + sonraki gerçek OpenCode çağrısının k+1 kullanması. Checkpoint hash tek başına yeterli değil.
- PEFT named_modules üzerinden gerçek target listesini seç; all-linear sadece uyumlu ise, lm_head/embedding/tied weights etkisini kontrol et. Base weights frozen. Trainable param count/ratio, LoRA-A/B initial/update normu, finite grad, en az bir nonzero adapter update.
- Reward group ve multi-turn credit attribution testleri, true optimizer update count, gradient normalization, clipping ve nonfinite checks.

## 8. Başlangıç config (pilotla doğrulanacak, sweep yok)

| Ayar | Değer |
|---|---|
| Model | XHToken/Spark-X2.6-1.7B |
| Precision | BF16 train/eval |
| LoRA rank/alpha/dropout | 16/32/0 |
| Optimizer | AdamW |
| LR | 1e-5 |
| Group size | 4 full episodes |
| Sampling pilot | temp 1.0, top_p 1.0, top_k disabled |
| Thinking | none/low/high: pilotta sabitle |
| Context | ilk 8K; gerçek OpenCode prompt sığmazsa 12–16K |
| Per-turn generation | İlk 512–1024 token; ölçümle |
| Max agent turns | 10–15 model turn + aggregate generated-token cap |
| Episode timeout | İlk 120–300s; ölçümle |
| Concurrent episodes | İlk 1–2; güvenli ise 4 |
| Microbatch | 1 veya dynamic token budget, grouping korunarak |
| Gradient checkpointing | backend uyumluysa açık |
| Max grad norm | 1.0 |
| GRPO loss/KL/clipping | TRL pinned sürümünün uygun config'i; beta=0 ise belirt |
| Seed | tek ana seed + deterministic derivation |
| Checkpoint | 5–10 optimizer step veya yaklaşık 10 dk + stage end |
| GPU | 1× L40S |

Önemli: Gerçek OpenCode system prompt + tool schemas tek başına uzun olabilir; initial prompt token count ölç, kritik prompt'u sessizce truncate etme. Actual context/turn/token caps, truncation oranı kaydedilsin ve eval'de eşit olsun. Pilot throughput olmadan belirli step veya performans kazanımı garantileme. Training steps ≠ groups ≠ episodes ≠ turns.

## 9. Sıkı doğrulama kapıları

Her gate için PASS/FAIL/BLOCKED/SKIPPED, sebep, command, output path, timestamp. Mock testleri gerçek GPU/harness kanıtı olarak sunma. Başarısız gate'i aşarak asıl train'e geçme.

G0 — Local preflight ($0)
- Repo, environment, dependency lock, source/license audit, import/config unit tests, disk/RAM.
- Modal CLI sürüm/auth/workspace kontrolü.
- Model/dataset pin, architecture kararları ve runbook başlangıcı.

G1 — Gerçek harness smoke (yerel, $0)
- Spark GGUF + llama.cpp server + gerçek OpenCode. Taze disposable task'ta gerçek read/edit/test, patch, verifier reward ve native tool trace.
- Oracle/untouched/wrong solution controls, session reset, hidden test isolation.
- OpenEnv harbor info/rollout/serve gibi güncel komutları --help ile kontrol et. Local Docker backend uygunsa sandbox çalıştır.
- GGUF smoke yalnızca wiring/qualifier; BF16 trainable capture diye etiketleme.

G2 — Trainable trace
- Gerçek Spark BF16 + OpenCode + OpenEnv/Harbor multi-turn task.
- Exact token IDs/logprobs/mask alignment, aux filtering, teacher-forced parity, action tokens, policy ID.
- Intra-episode prefix mismatch, compaction, overflow, unsupported tool args, missing reward, invalid trace, duplicate seed, finite checks ve retry negatif testleri.
- Offline replay ile aynı group-reward/advantages. Trace audit artifact.
- Backend sadece EVAL capture yapabiliyorsa FAIL; training-ready taklidi yapma.
- Yerel ücretsiz mümkün değilse capped Modal pilot içinde doğrula.

G3 — Mini gerçek GRPO update (pilot $3 total cap)
- Bir veya birkaç qualified mixed-reward task; 4 gerçek episode/group.
- Minimum bir gerçek nonzero LoRA update, mümkünse 2–5 optimizer step. Base frozen, finite loss and grad, actual parameter/logit delta.
- Next rollout k+1 policy, adapter reload/sync ve resume smoke.
- Peak VRAM, wall time, rollout throughput, mixed-group ratio, cost per group/update, resource use.
- Checkpoint volume commit + local fetch/hash verification.
- G3 FAIL olursa main train başlatma. Nokta atışı fix + sınırlı retry; cap dolarsa NO-GO/BLOCKED.

G4 — Ana deney
- G0–G3 ve budget gate PASS; frozen train/val/test lists, reward/config/seed, pinned versions, paired eval spec.
- Tek ana training run, validation küçük/nadir. Test sonucuna göre hyperparameter seçme. Final checkpoint veya önceden tanımlanmış val criterion.
- Baseline orijinal BF16 ve final BF16 aynı eval settings ile.
- Budget/timeout/health takibi, regular checkpoint; son başarılı checkpoint ile graceful stop.
- Re-loaded adapter ile final eval; in-memory objeyi final artifact yerine kullanma.

G5 — Optional export
- PEFT safetensors + adapter_config ve exact base revision birincil.
- Disk/zaman uygunsa merged BF16 (PEFT merge_and_unload veya doğrulanmış upstream yöntem); tokenizer/architecture/tool template preservation, deterministic parity.
- llama.cpp native Spark converter revision pin; GGUF Q8_0, VRAM gerekirse Q4_K_M. CPU quantize yerelde tercih.
- Yerelde gerçek OpenCode smoke + GPU offload/RAM/VRAM/context/tokens/s. Quant benchmark zorunlu değil. Ölçülmediyse performans korundu iddiası yok.

## 10. Modal CLI ile gerçek aktif operasyon

Önce modal --version, modal --help, modal app list, gerçek authentication/workspace komutları. Var olan kimliği kullan; secret/token stdout/stderr/chat/dosyaya yazma. Auth gerekirse interaktif kullanıcı login'i iste. Hesapta kalan kullanılabilir kredi ve billing'i belgelenmiş CLI/SDK özelliği varsa oradan, yoksa dashboard/kullanıcıyla doğrula. Tahmin gerçek bakiye yerine geçmez; erişim doğrulanmadan ücretli job başlatma.

modal_app.py: pinned Linux GPU image, GPU="L40S", CPU/RAM, finite timeout, concurrency limit, retry cap, persistent model cache ve run volume. CPU image build/cache warmup mümkünse GPU ayrılmadan. Model her episode yeniden indirilmesin. Docker daemon'ın Modal içinde var olduğunu varsayma; Harbor'ın doğrulanmış Modal sandbox backend'i veya güvenli destekli alternatif. Sandbox'ın inference endpoint erişimi private/authenticated; secret'lar task workspace'e geçmesin.

Operatör workflow'u gerçek CLI ile çalışsın. Aşağıdakiler nominal komutlar; kullanılan sürümde --help ile doğrula, uydurma flag/API yok:

    modal run modal_app.py::preflight
    modal run --detach modal_app.py::pilot
    modal app list
    modal app logs <project-app-id> --follow
    modal container list --app-id <project-app-id>
    modal run --detach modal_app.py::train
    modal run --detach modal_app.py::evaluate
    modal app stop <project-app-id>
    modal volume ls <project-volume> <run-path>
    modal volume get <project-volume> <remote-path> <local-path>

- doctor/dry-run: account, config, deps, budget without paid GPU.
- status: app/run ID, phase, heartbeat, last update, checkpoint, elapsed, estimated spend/remaining, resource, stop reason.
- monitor: periyodik progress/metrics/log tail, timeout/resource/cost/ETA; bağlantı kopsa dahi remote job kendi watchdog ve hard timeout ile güvenli kapanmalı.
- stop: exact project app/run ID doğrula; önce graceful stop/checkpoint/commit, bütçe acilse hard stop. Başka uygulamayı durdurma.
- resume: matching config/data/adapter/optimizer/random state; duplicate job/charges ve overwrite yok; resume kapsamı ve eksikleri belge.
- fetch: persistent volume'daki manifest/log/checkpoints/artefact'leri indir, checksums karşılaştır, kısmi transferi doğrula. Atomik checkpoint ve volume commit/reload semantiğini resmi docs'tan kontrol et.
- Job detached ise run ID/app ID persist; local disconnect paid orphan bırakmamalı. İş sonunda project app/container/sandbox'ların kapalı olduğunu kontrol et. Ücretli GPU'nun boş beklemesini önle.
- CLI auth secret veya storage path gibi hassas bilgileri rapor ve repo dışında tut.

## 11. Bütçe ve sandbox güvenliği

Güncel resmi Modal pricing'i doğrula. Referans L40S ~1.95 USD/GPU-saat; CPU, RAM, sandbox, storage/network ve diğer giderler ayrıca. Gerçek rate ve workspace pricing'i kaydet.

| Stage | USD ceiling |
|---|---:|
| Local prep | 0 |
| BF16 capture, pilot ve qualification | 3 |
| Actual RL training | 20 |
| Paired evaluation + gerekli export | 4 |
| Kullanılmayan güvenlik tamponu | 3 |
| Max kredi | 30 |

- Otomatik harcama toplam hedef tavanı 27 USD; 3 USD tamponu kendiliğinden kullanma. Account remaining credit, mevcut proje spend ve eşzamanlı sandbox/resource giderleri ile tahmin sınırından en düşük olanı esas al.
- Check budget gate before each paid stage. Conservative resource upper-bound rate ile per-job absolute wall timeout hesapla: stage remaining budget / conservative hourly total rate, startup/cleanup/overrun margin dahil. GPU container ve nested sandbox ayrı caps. Retry toplamı budget'a dahil. Local monitor kaybolsa remote watchdog çalışsın.
- Yeni rollout başlatmadan kalan süre/bütçeyi kontrol et; durma zamanı geldiğinde persist + cleanup. Sonsuz retry, indefinite endpoint/idle GPU yok.
- Hard billing cap platform tarafından garanti edilemiyorsa bunu açıkça yaz; konservatif tampon kullan. Account-wide spending limit değiştirmek kullanıcı onayı gerektirir.
- Pilot $3 sınırına yaklaşınca dur. Measured groups/hour, rollouts/hour, successful/mixed ratio, updates/hour, tokens/sec, estimated USD per valid rollout/update ile kalan hedefi hesapla. Eğitim ve eval sığmıyorsa train/task count/turn budget'ı test setini ellemeksizin makul daralt; gerekçeyi kaydet.
- Actual billed (erişilebilir ise) vs estimated vs planned ayrımı; her job GPU/CPU/RAM/sandbox resource-seconds, fiyat kaynağı ve tarihi, uncertainty. Missing billing'i 0 sayma.
- Birden fazla GPU, paid external inference, HF Jobs/E2B/premium sandbox, kredi satın alma, billing değişikliği ayrıca onay gerektirir.
- Modelin tüm ürettiği komutlar untrusted. Her rollout disposable isolated workspace. Host/home/credentials/Docker socket/other episodes/GPU filesystem/evaluator network erişimi yok. Network egress ve CPU/memory/time caps, read-only dependencies, izin sınırı. Hidden tests ve reward bağımsız verifier'da. Blocked/security event telemetry'ye kaydedilsin. Üçüncü taraf kodlar/patch'ler inceleme ve pin ile.

## 12. Deney boyunca mümkün olan tüm istatistikler

Pahalı inference'ı yeniden çalıştırmadan aynı rollout/update/eval'den faydalı tüm metrikleri topla. Öncelik **yerel JSONL/Parquet + CSV, raw trace, checkpoint, manifest**, W&B/Trackio benzeri telemetry opsiyonel offline/private, ücretli ya da public upload yok. Her metric'in schema_version, birim, hesap, denominator, aggregation, kaynak, null/NA ve sample interval'ı docs/telemetry_schema.md'de. Missing değerleri 0 yapma. Full vocab logits ve adım başına full model dump gereksiz; sampled token logprobs ve audit evidence zorunlu. Bounded I/O, compression, rotation.

### 12.1 Experiment provenance
- UTC start/end, stage, run_id, parent, model/policy revision, tokenizer/template hash, git SHA, dirty diff hash, config hash, package lock, data/split/image hashes, seed derivation, CUDA/driver/backend, hardware, OpenCode version/config, sampling/reward spec.
- Dataset source revision, license, selected/rejected task IDs, split overlap audit, qualifier results, oracle/negative control, verifier details.
- Modal app/container/sandbox IDs, resource settings, receipt, estimated/confirmed spend, heartbeat, current checkpoint, stop cause.
- Method decisions, compatibility failures, alternatives, fixes, reasons, timestamp and evidence path.

### 12.2 Her episode/rollout
- Task ID/split/repo/family/difficulty, rollout_id/group_id, attempt, seed, policy version/hash, sandbox ID, agent/version/config hash.
- Start/end, setup/warmup/queue/model/tool/verifier latency, wall time, stage, stop reason, retry, infra error vs model failure, timeout, unscorable reason.
- Verifier correctness, tests pass/fail/skip/error counts (sanitized), regression/invariants, raw reward and components, final status.
- Input tokens (her model request'in gerçek input count'u; repeated prefix dahil), output tokens, total, reasoning/action/final split destekleniyorsa, context length, truncation/compaction, cache/prefix stats varsa.
- Model calls, valid/invalid tool calls, tool names/frequencies, argument/parse error, denied calls, tool duration, exit codes, repeated/no-op (tanım), tool output token/byte, final text length.
- Workspace patch/diff, changed files/LOC, visible tests evidence, sanitized OpenCode event stream, raw trajectory path.
- **Her model turn:** exact prompt token IDs, exact completion token IDs, per-token sampled behavior logprobs, per-token loss/action mask, sampling config, call_id/turn_index/finish_reason, auxiliary/action class, messages/parsed tool calls, provider capture audit. Compression ve trace integrity. Reasoning/output redaction gerekiyorsa trace'ın trainable olup olmadığına dikkat et; secret/hassas veri saklama.
- Teacher-forced parity audit (MAE, p95/max error, corr/ratio, alignment, finite, mask counts). Missing/rejected trace reasons.

### 12.3 Her GRPO group ve optimizer step
- Group task_id ve policy version, rollout IDs, raw rewards, successful count, mean/std/min/max, individual advantages, normalization, mixed/zero-variance flags, rejected count/reasons.
- Policy/total loss, KL if applicable, entropy, importance ratio mean/p95/max, clip fractions, approximate KL (tanımıyla), grad norm pre/post clipping, LR/scheduler, step/accumulation, actual update count, skipped/nonfinite, batch/active/masked token counts.
- LoRA target list, trainable count/ratio, base frozen audit, LoRA-A/B delta norm/hash, per-layer grad/delta sampled/at checkpoint, artifact size, post-update logits change.
- Weight sync method/duration/bytes, policy lag/staleness, next rollout proof, generation vs backward/update time, idle fraction, tokens/s, groups/h, rollouts/h, updates/h.
- Rolling reward/pass rate and std, mixed-group ratio, mean/median/p95 token/tool/latency, cumulative resource-seconds/cost. Raw logs'tan yeniden hesaplanabilir.
- Train reward ile validation/test ayrı; tek training seed'den across-seed robustness iddiası üretme.

### 12.4 Hardware and performance
- 5–10 sn sample: NVML/nvidia-smi GPU util, used/total VRAM, power, temp, clocks (desteklenirse), PyTorch max_memory_allocated/reserved phase-wise, CPU util/RSS, system RAM/disk, I/O/network mümkünse.
- Phase markers: startup/download/preflight/rollout/train/eval/export. GPU memory reported by NVML vs allocator ayrı.
- Peak VRAM/RAM, mean/p95 latency/util, estimated energy only if measured power/time integration, sandbox resource/timing. Throughput prefill/decode ayrılabiliyorsa ayrı; cache warmup dahil/hariç tanımı.
- Missing unsupported metrics NA/reason. Telemetry CPU/VRAM overhead bounded.

### 12.5 Kalıcı veri düzeni

    artifacts/<run-id>/
        manifest.json
        config.resolved.yaml
        state.json
        progress.jsonl
        telemetry_hardware.jsonl
        episodes.jsonl
        groups.jsonl
        optimizer_steps.jsonl
        costs.jsonl
        trace_index.jsonl
        traces/<rollout-id>.json.gz
        patches/<rollout-id>.diff
        verifier/<rollout-id>.json
        train_manifest.jsonl
        eval_baseline.jsonl
        eval_finetuned.jsonl
        checkpoints/<step>/
        export/
        gate_results.json
        run_logs/
        checksums.sha256

Append-only log, atomik state/artifact, crash partial-line recovery, periodic volume commit. Raw per-token trainable data korunsun, çok büyük tool output truncate edilecekse original bytes/hash/truncated marker. Secret redaction. Verifier answer agent trace'ine karışmasın. Stage sonu artifact completeness ve integrity audit ve local fetch. Report generator yalnızca bu gerçek artifact'leri okuyarak çalışsın.

## 13. Minimal paired evaluation ve istatistiksel analiz

- A: frozen orijinal Spark BF16, adapter disabled.
- B: aynı Spark checkpoint + final gerçek GRPO LoRA BF16 (veya parity doğrulanmış merged model).
- Aynı frozen final test IDs, fresh sandbox, OpenCode version, system prompt/config/tools, sampler/seed derivation, thinking mode, context/turn/token/time budgets, test verifier ve runtime sınıfı. Sadece model policy farklı. Evaluation'da training yok.
- Task başına 1 matched attempt (pass@1). Bütçe nedeniyle seed sweep veya tekrarlı kapsamlı eval yok. Seed matching stochasticity'yi tamamen ortadan kaldırmaz; limitations.
- Validation ayrı. Baseline sonucu checkpoint/hyperparameter optimizasyonu için kullanılmasın. Eval spec test'e bakmadan Git commit.
- Infra failures bounded retry, unresolved ise paired common scored task subset primary ve intended N/missing coverage/reasons, gerekirse missing-as-failure sensitivity. Gerçek model fail ve timeout keyfi dışlanmaz.
- Primary = task completion rate: success count/scored N, %. Fine-tuned minus baseline **percentage points**. 2×2 paired contingency (both pass, base-only, tuned-only, both fail). Task-level paired bootstrap 95% CI ve exact McNemar testi; method/seed/replicate count. Küçük örneklem, CI sıfırı içeriyorsa belirsiz sonuç; significance uydurma. Hesapları sentetik fixture ile test et.
- Secondary aynı eval verisinden: invalid tool rate (numerator/denominator), calls per task/model turn, tool failures, tokens, latency, timeouts, tool types, cost/solved task ve GPU memory. Hem tüm scored task'lar hem **both-pass** eşlenik subset; N yaz. Sadece başarılı task'ları bağımsız filtreleyip adil efficiency improvement iddiası yapma.
- Her task için gerçek outcome, raw evidence, patch ve failure category. Tek run, dar task family ve küçük N'den SWE-bench veya genel model üstünlüğü iddiası çıkarmama.
- Quant eval OPSİYONEL; varsa aynı frozen tasks/settings ve ayrı appendix; yoksa 'not evaluated'. Önce zorunlu A/B sonucu.

## 14. Unit, regression, integration ve audit testleri

pytest veya upstream uygun test araçları. Test command, stdout/stderr, timestamp, environment, exit code persist.
- Model load/tokenizer, tool parser, OpenAI roundtrip, real tool execution and format.
- PEFT target map, frozen base, nonzero gradient/update, save/load/merge/parity, checkpoint identity.
- Trace multi-turn IDs/logprobs/mask, prefix mismatch, context compaction, missing fields/reward, NaN/Inf, aux filtering, truncated completion.
- Group [0,1,0,1] expected relative advantages, [0,0,0,0]/[1,1,1,1] zero reward-relative signal; mixed-policy/task invalid group, action mask loss correctness.
- Isolated sandbox state, hidden test no access, oracle/pass, untouched/wrong/fail, reward manipulation negative controls, infra vs model failure.
- Dataset split/content leakage, deterministic sampling/manifest, paired eval with missing outcomes.
- Budget guard mock clock/rate, timeout, policy sync version, cancellation, checkpoint recovery, stale/corrupt checkpoint, exact app ID matching.
- Telemetry schema, denominators+NA, redaction, partial log crash and checksums.
- End-to-end actual GPU + OpenCode + training + next policy. Fixtures/mock testler bu kapının yerine geçmez.
- Checkpoint'i ayrı process'te yeniden yükle, baseline adapter off, final adapter on doğrula. Aynı seed/prompt output/logit change parser değişikliğine bağlı olmamalı.

## 15. Raporlar ve detaylı akademik makale

En baştan araştırma notu, literatür, metodoloji ve evidence links oluştur. Sonuçları sadece gerçek veriden üret. Eksik/gate fail durumunda dürüst negative-result/feasibility makalesi; sonuç sayılarını veya grafikleri uydurma.

Zorunlu deliverables:
- docs/architecture.md: end-to-end architecture, sequence diagram, data/control flow, native harness, exact capture and multi-turn credit assignment, GRPO+LoRA, sync, single GPU memory timeline, sandbox and verifier security.
- docs/experiment_protocol.md: hypothesis, fixed variables, dataset/split, qualification, reward, sampling/config, stop criteria, evaluation and statistics, pre-registration.
- reports/implementation_report.md: upstream reuse vs custom changes, commit/patch, actual tests, integration decisions.
- reports/training_report.md: resolved config, tasks/groups/episodes/updates count, reward/loss/grad/LoRA delta, throughput, resource use, runtime, failure/retry, checkpoint and early stop.
- reports/evaluation_report.md: paired task table, pass@1, delta pp, CI, McNemar, efficiency, failures, limitations.
- reports/cost_analysis.md: planned/estimated/confirmed actual if accessible, GPU/CPU/RAM/sandbox/other, per-stage cost, time, cost efficiency and cap.
- reports/research_audit.md: provenance, exact token/logprob validation, split/no leakage, policy sync proof, gate evidence, file hashes, real vs mocked test, failed attempts.
- reports/reproduction.md: lockfiles/revisions, environment setup, local smoke, Modal CLI operations, training/resume/eval/export/report reproducible commands.
- reports/article.md: detaylı Türkçe akademik makale + English abstract. Başlık, özet, anahtar kelimeler, giriş, related work (birincil kaynaklar), problem/hypothesis, yöntem (native harness, exact trace, GRPO denklemi ve LoRA; uygulanan gerçek variant), architecture, experiment design, dataset/verifier, hardware/cost, results, statistical uncertainty, discussion, failure analysis, threats to validity, security/ethics, limitations, conclusion, bibliography, reproduction appendix.
- İsteğe bağlı article.pdf/LaTeX/HTML render; Markdown asıl teslim. references.bib gerekirse. Figure'lar PNG + mümkünse SVG/PDF. Başlık/caption açık, axes/units/N. Kaynakça gerçek URL/DOI/arXiv ve model/dataset licenses/revisions. Referans geliştirici sonuçları ile bizim measured sonuçlarımız ayrı.

Grafikler aynı veriden, yeni benchmark gerekmeden:
1. Architecture/sequence flow ve measured phase timeline (diagram vs measurement ayrımı).
2. Raw/rolling reward, pass rate, group variance, zero-variance groups, cumulative valid rollouts.
3. Loss, LR, grad norm, entropy/KL/clip (mevcut olanlar), LoRA delta.
4. Tokens/groups/update throughput, time/cost curve and per-stage allocation.
5. GPU/VRAM/RAM/util/power over time, phase markers.
6. Paired pass@1 CI, contingency, per-task tool/token/latency distributions, fail taxonomy.
7. Optional quant local speed/memory. Eksik metric yoksa uydurma çizgi üretme.

Analysis script ve summary.json/tables CSV tüm tablo/plot/makale sayılarını yeniden üretebilsin. Confidence interval, actual N, unit/denominator ve percentage point vs percent change doğru. Checkpoint/trace paths ve hashes. Tek seed ve dar domain sınırlılıklarını saklama.

## 16. Yürütme ve final teslim

Şimdi başla. Çalışma sırası:
1. Env + upstream audit, architecture/plan, repo ve lockfile.
2. Data/verifier, model/provider, real OpenCode local smoke ve CPU tests.
3. Exact trace/group adaptation ve G0–G2.
4. Modal CLI login/credit verify, dry-run, $3 cap G3 pilot.
5. Pilot ölçümleriyle bütçe ve qualified train hedefi; protocol freeze.
6. Baseline paired eval ve main online GRPO; aktif monitor/checkpoint/cost limit.
7. Final checkpoint from disk paired eval, artifacts fetch/checksums.
8. Opsiyonel export/quantize, laptop smoke (asıl sonuçtan sonra).
9. Analysis, gerçek grafikler, makale, rapor, reproduction, ücretli kaynakları kapatma.
10. Son kullanıcı handoff.

Rutin seçimler için durma; login/credential eksik, kredi doğrulanamıyor, ikinci GPU/ek ücret, ciddi scope değişikliği veya somut teknik blokajda dur ve gerekli işi belirt. Bütçeyi/hard gate'i ihlal etme. Başarılı stage'leri tekrar çalıştırıp kredi yakma. Fail olursa tüm artifact'i persist, gerçek status BLOCKED/INCONCLUSIVE/STOPPED_BUDGET ve devam checkpoint/command. Kod yazılmış olması eğitim tamamlandı anlamına gelmez.

Final yanıt:
- Gerçek seçilen backend/mimari, upstream vs özel patch.
- G0–G5 gerçek gate sonuçları/test count, GPU app/run ID/status.
- Orijinal vs eğitilmiş model pass@1 (count/N), delta pp, paired CI; yoksa NOT MEASURED.
- Actual episodes, valid/mixed groups, optimizer updates, trainable params, adapter update proof, peak VRAM.
- Actual/estimated spend ayrımı, elapsed, kalan kredi bilgisi mevcutsa, paid resources kapandı mı.
- Checkpoint/optional GGUF, raw telemetry, makale ve rapor paths/hash.
- Scientific conclusion GO/NO-GO/INCONCLUSIVE, limitations ve unresolved blockers.

**Bu talimatı yalnızca plan olarak yanıtlamayı bırak; boş klasörde gerçekten proje kurulumuna başla. Doğrulama kapılarını sırayla geç, yetkilendirilmiş bütçe içinde gerçek Modal eğitimi yap ve sonuçları kanıtlarıyla teslim et.**

