# Egyptian Arabic Semantic Cache Benchmark Results (120 Pairs)

- **Controlled Encoder (All Systems):** `intfloat/multilingual-e5-small` (384-d, L2-normalized)
- **NLI Verifier (MasriCache Stage 2):** `MoritzLaurer/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7` (Short-circuit bidirectional)
- **Compute Device:** `local-cpu`
- **Split:** 36 Dev pairs (calibration only) / **84 Held-Out Test pairs** (28 Expected HIT, 56 Expected MISS)
- **Dev-Calibrated Thresholds:** MeanCache F1-optimal $\tau = 0.82$, MeanCache-Safe $\tau = 0.99$, MasriCache $\tau = 0.90$ & $\theta_{\text{NLI}} = 0.80$

## 1. Overall Results — Held-Out Test Split (n = 84 Pairs)

| System | TP | FP (Unsafe!) | TN | FN | FAR (%) ↓ | FHR (%) ↓ | FRR (%) ↓ | Precision (%) | Recall (%) | F1 (%) ↑ | Acc (%) ↑ | p50 / p95 (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **GPTCache (Default tau=0.85)** | 27 | **51** | 5 | 1 | **91.1%** | 65.4% | 3.6% | 34.6% | 96.4% | **50.9%** | 38.1% | 28.8 / 58.2 |
| **GPTCache (Strict tau=0.90)** | 23 | **51** | 5 | 5 | **91.1%** | 68.9% | 17.9% | 31.1% | 82.1% | **45.1%** | 33.3% | 28.8 / 58.2 |
| **MeanCache (Dev F1-Tuned tau=0.82)** | 27 | **53** | 3 | 1 | **94.6%** | 66.2% | 3.6% | 33.8% | 96.4% | **50.0%** | 35.7% | 28.8 / 58.2 |
| **MeanCache-Safe (Dev Low-FAR tau=0.99)** | 0 | **2** | 54 | 28 | **3.6%** | 100.0% | 100.0% | 0.0% | 0.0% | **0.0%** | 64.3% | 28.8 / 58.2 |
| **MasriCache Stage 1 (tau=0.90 + struct_sig)** | 23 | **16** | 40 | 5 | **28.6%** | 41.0% | 17.9% | 59.0% | 82.1% | **68.7%** | 75.0% | 29.0 / 58.5 |
| **MasriCache Full (tau=0.90 + struct_sig + Bi-NLI>=0.80)** | 15 | **0** | 56 | 13 | **0.0%** | 0.0% | 46.4% | 100.0% | 53.6% | **69.8%** | 84.5% | 50.3 / 2084.7 |

## 2. Unsafe False Cache Hits (FP) by Stratum — Held-Out Test Split

| System | Negations (21) | Lexical Antonyms (14) | Numeric/Date/Curr (14) | Unrelated (7) | Total Unsafe FP (56) |
|---|---:|---:|---:|---:|---:|
| GPTCache (Default tau=0.85) | 21 | 14 | 14 | 2 | **51** |
| GPTCache (Strict tau=0.90) | 21 | 14 | 14 | 2 | **51** |
| MeanCache (Dev F1-Tuned tau=0.82) | 21 | 14 | 14 | 4 | **53** |
| MeanCache-Safe (Dev Low-FAR tau=0.99) | 0 | 0 | 2 | 0 | **2** |
| MasriCache Stage 1 (tau=0.90 + struct_sig) | 0 | 14 | 0 | 2 | **16** |
| MasriCache Full (tau=0.90 + struct_sig + Bi-NLI>=0.80) | 0 | 0 | 0 | 0 | **0** |

## 3. Cosine Similarity Distribution Across Strata (All 120 Pairs — Proof of Negation Blindness)

| Stratum | Expected | Mean Cosine | Median Cosine | Min | Max |
|---|---|---:|---:|---:|---:|
| `positive_paraphrase` | hit | 0.9432 | 0.9552 | 0.8184 | 0.9840 |
| `negation_reversal` | miss | 0.9651 | 0.9682 | 0.9159 | 0.9883 |
| `lexical_antonym` | miss | 0.9662 | 0.9705 | 0.9268 | 0.9859 |
| `numeric_date_currency` | miss | 0.9713 | 0.9766 | 0.9374 | 0.9929 |
| `hard_traps_and_unrelated` | mixed (10 hit / 10 miss) | 0.8916 | 0.8962 | 0.7390 | 0.9854 |

## 4. Paired McNemar Statistical Significance (MasriCache Full vs. Baselines, Test Split)

| Baseline Compared | MasriCache Right / Baseline Wrong | Baseline Right / MasriCache Wrong | Exact $p$-value | Significant ($p < 0.01$)? |
|---|---:|---:|---:|---|
| GPTCache (Default tau=0.85) | 51 | 12 | `1e-06` | Yes |
| GPTCache (Strict tau=0.90) | 51 | 8 | `0.0` | Yes |
| MeanCache (Dev F1-Tuned tau=0.82) | 53 | 12 | `0.0` | Yes |
| MeanCache-Safe (Dev Low-FAR tau=0.99) | 17 | 0 | `1.5e-05` | Yes |
| MasriCache Stage 1 (tau=0.90 + struct_sig) | 16 | 8 | `0.15159` | No |

## 5. Transparent Error Analysis (MasriCache Full on Held-Out Test Split)

- `P013` (`positive_paraphrase`, expected `hit`, predicted `miss`, cos=0.9612, struct_match=True, fwd_ent=0.4216, rev_ent=0.7373): `محتاج أعدل عنوان المقر في السجل التجاري` vs `أريد تحديث عنوان الشركة في السجل التجاري`
- `P014` (`positive_paraphrase`, expected `hit`, predicted `miss`, cos=0.8978, struct_match=True, fwd_ent=0.9766, rev_ent=0.9609): `فين أقرب مأمورية ضرائب لتقديم الأوراق؟` vs `أين تقع أقرب مأمورية ضرائب لتسليم المستندات؟`
- `P018` (`positive_paraphrase`, expected `hit`, predicted `miss`, cos=0.9464, struct_match=True, fwd_ent=0.2764, rev_ent=0.1699): `محتاج نسخة معتمدة من شهادة التسجيل الضريبي` vs `أريد استخراج صورة رسمية من شهادة التسجيل في الضرائب`
- `P021` (`positive_paraphrase`, expected `hit`, predicted `miss`, cos=0.923, struct_match=True, fwd_ent=0.9897, rev_ent=0.7285): `إزاي أفعل التوقيع الإلكتروني للفواتير؟` vs `كيف أقوم بتفعيل الختم الإلكتروني لمنظومة الفواتير؟`
- `P022` (`positive_paraphrase`, expected `hit`, predicted `miss`, cos=0.915, struct_match=True, fwd_ent=0.939, rev_ent=0.7139): `عايز أعرف ساعات العمل في هيئة الاستثمار` vs `ما هي مواعيد العمل الرسمية في هيئة الاستثمار؟`
- `P024` (`positive_paraphrase`, expected `hit`, predicted `miss`, cos=0.98, struct_match=True, fwd_ent=0.0109, rev_ent=0.875): `أقدر أشارك في مبادرة التيسير الضريبي` vs `أستطيع الانضمام إلى مبادرة التيسيرات الضريبية`
- `P025` (`positive_paraphrase`, expected `hit`, predicted `miss`, cos=0.8184, struct_match=True, fwd_ent=0.9834, rev_ent=0.9692): `إيه المستندات المطلوبة لفتح ملف مستورد؟` vs `ما الأوراق اللازمة لإنشاء بطاقة استيرادية؟`
- `P027` (`positive_paraphrase`, expected `hit`, predicted `miss`, cos=0.9604, struct_match=True, fwd_ent=0.9839, rev_ent=0.0588): `عايز أتابع حالة شكوى التأخير الجمركي` vs `أريد متابعة موقف شكوى تأخر التخليص الجمركي`
- `P030` (`positive_paraphrase`, expected `hit`, predicted `miss`, cos=0.8824, struct_match=True, fwd_ent=0.2751, rev_ent=0.0197): `محتاج أعرف رسوم استخراج شهادة المنشأ` vs `كم تبلغ تكلفة إصدار شهادة المنشأ للبضائع؟`
- `T007` (`hard_traps_and_unrelated`, expected `hit`, predicted `miss`, cos=0.9679, struct_match=True, fwd_ent=0.9214, rev_ent=0.7241): `أريد الاستعلام عن المعاش الشهري` vs `عايز أستعلم عن قيمة المعاش الشهري`
- `T008` (`hard_traps_and_unrelated`, expected `hit`, predicted `miss`, cos=0.8888, struct_match=True, fwd_ent=0.9814, rev_ent=0.9961): `إمتى هييجي مفتش الجمارك لفحص الشحنة؟` vs `ما موعد حضور مفتش الجمارك لمعاينة الشحنة؟`
- `T010` (`hard_traps_and_unrelated`, expected `hit`, predicted `miss`, cos=0.8983, struct_match=True, fwd_ent=0.9961, rev_ent=0.9956): `أرفع المستندات بصيغة PDF ولا صورة؟` vs `هل يتم تحميل الأوراق كملف PDF ولا صورة؟`
- `T013` (`hard_traps_and_unrelated`, expected `hit`, predicted `miss`, cos=0.9747, struct_match=True, fwd_ent=0.8545, rev_ent=0.4099): `واجهت مشكلة أثناء رفع بوليصة الشحن` vs `ظهرت لدي مشكلة عند تحميل بوليصة الشحن`