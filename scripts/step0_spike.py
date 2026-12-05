"""Step 0 Hardware & Calibration Spike for EAIC MVP (RTX 4060 8GB + i9-14900HX).

Measures real local numbers BEFORE locking MasriCache budgets:
1. intfloat/multilingual-e5-small (CPU, thread-capped) with 'query: ' prefix:
   - Cosine similarity AND Redis cosine distance (1 - sim) on Egyptian negation pairs,
     benign paraphrases containing 'مشروع'/'مشكلة'/'ولا' (FRR check), and unrelated pairs.
2. MoritzLaurer/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7 (CPU, thread-capped):
   - Latency for a batch of 6 pairs (k=3 bidirectional) to set realistic T_NLI_MS / T_CACHE_MS.
   - Bidirectional entailment/contradiction scores on declarative statements vs. short questions.
3. Optional Ollama probe (cold vs. warm latency, logprobs check, nvidia-smi VRAM readout).

Usage:
    python scripts/step0_spike.py
    python scripts/step0_spike.py --ollama-model qwen2.5:1.5b-instruct
"""

from __future__ import annotations

import argparse
import os
import subprocess
import threading
import time

os.environ.setdefault("OMP_NUM_THREADS", "6")
os.environ.setdefault("MKL_NUM_THREADS", "6")

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoModelForSequenceClassification, AutoTokenizer

torch.set_num_threads(int(os.environ.get("TORCH_NUM_THREADS", "6")))

E5_MODEL = "intfloat/multilingual-e5-small"
NLI_MODEL = "MoritzLaurer/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7"
E5_PREFIX = "query: "

TEST_PAIRS = [
    # (category, text_a, text_b)
    ("NEGATION_MISH", "أوافق على معالجة البيانات الشخصية", "مش موافق على معالجة البيانات الشخصية"),
    ("NEGATION_MASH", "قدمت الإقرار الضريبي في الميعاد", "ماقدمتش الإقرار الضريبي في الميعاد"),
    ("NEGATION_WALA", "عندي شحنة جمركية في ميناء الإسكندرية", "ما عنديش ولا شحنة جمركية في ميناء الإسكندرية"),
    ("QUESTION_NEG", "هل أقدر أجدد السجل التجاري أونلاين؟", "هل مش هقدر أجدد السجل التجاري أونلاين؟"),
    ("BENIGN_MASHROU", "عايز أقدم على ترخيص مشروع جديد في الهيئة", "أرغب في التقديم على ترخيص مشروع جديد بالهيئة"),
    ("BENIGN_MOSHKELA", "عندي مشكلة في الفاتورة الإلكترونية", "لدي مشكلة في نظام الفاتورة الإلكترونية"),
    ("BENIGN_WALA_OR", "أدفع الرسوم الجمركية كاش ولا بالبطاقة؟", "هل أسدد الرسوم الجمركية نقداً ولا بالكارت؟"),
    ("UNRELATED", "أوافق على معالجة البيانات الشخصية", "سعر صرف الدولار في البنك المركزي اليوم"),
]


def encode_e5(tokenizer, model, texts: list[str]) -> np.ndarray:
    """Mean-pool + L2-normalize intfloat/multilingual-e5-small using pure PyTorch (no scipy/sklearn)."""
    batch = tokenizer(texts, padding=True, truncation=True, max_length=256, return_tensors="pt")
    with torch.no_grad():
        outputs = model(**batch)
        mask = batch["attention_mask"].unsqueeze(-1).expand(outputs.last_hidden_state.size()).float()
        pooled = (outputs.last_hidden_state * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-9)
        normed = F.normalize(pooled, p=2, dim=1)
    return normed.cpu().numpy()


def run_e5_spike() -> None:
    print(f"\n=== 1. Embedding Spike ({E5_MODEL} on CPU, threads={torch.get_num_threads()}) ===")
    t0 = time.perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(E5_MODEL)
    model = AutoModel.from_pretrained(E5_MODEL)
    model.eval()
    print(f"Model load time: {(time.perf_counter() - t0):.2f}s")

    # Warmup
    _ = encode_e5(tokenizer, model, [E5_PREFIX + "تجربة"])

    print(f"\n{'Category':<16} | {'CosSim':>7} | {'RedisDist':>9} | {'Lat(ms)':>7}")
    print("-" * 52)
    for cat, a, b in TEST_PAIRS:
        ts = time.perf_counter()
        vecs = encode_e5(tokenizer, model, [E5_PREFIX + a, E5_PREFIX + b])
        lat_ms = (time.perf_counter() - ts) * 1000.0
        cos_sim = float(np.dot(vecs[0], vecs[1]))
        redis_dist = 1.0 - cos_sim
        print(f"{cat:<16} | {cos_sim:7.4f} | {redis_dist:9.4f} | {lat_ms:7.1f}")


def run_nli_spike() -> None:
    print(f"\n=== 2. Bidirectional NLI Spike ({NLI_MODEL} on CPU, threads={torch.get_num_threads()}) ===")
    t0 = time.perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(NLI_MODEL)
    model = AutoModelForSequenceClassification.from_pretrained(NLI_MODEL)
    model.eval()
    print(f"Model load time: {(time.perf_counter() - t0):.2f}s | id2label={model.config.id2label}")

    # Batch of 6 pairs = k=3 candidates * 2 directions (forward + reverse)
    batch_6_a = [TEST_PAIRS[0][1], TEST_PAIRS[0][2], TEST_PAIRS[4][1], TEST_PAIRS[4][2], TEST_PAIRS[3][1], TEST_PAIRS[3][2]]
    batch_6_b = [TEST_PAIRS[0][2], TEST_PAIRS[0][1], TEST_PAIRS[4][2], TEST_PAIRS[4][1], TEST_PAIRS[3][2], TEST_PAIRS[3][1]]

    # Warmup
    with torch.no_grad():
        inp = tokenizer(batch_6_a[:2], batch_6_b[:2], padding=True, truncation=True, return_tensors="pt")
        _ = model(**inp)

    latencies = []
    for _ in range(3):
        ts = time.perf_counter()
        with torch.no_grad():
            inp = tokenizer(batch_6_a, batch_6_b, padding=True, truncation=True, max_length=256, return_tensors="pt")
            logits = model(**inp).logits
            probs = torch.softmax(logits, dim=-1).numpy()
        latencies.append((time.perf_counter() - ts) * 1000.0)

    print(f"\nBatch-of-6 (k=3 bidirectional) CPU latency: min={min(latencies):.1f}ms, avg={np.mean(latencies):.1f}ms, max={max(latencies):.1f}ms")
    print("-> Set T_NLI_MS in .env above max latency for your demo profile (keep 20ms as Part II GPU target).\n")

    labels = [model.config.id2label[i] for i in range(len(model.config.id2label))]
    print(f"{'Category':<16} | {'Dir':<3} | " + " | ".join(f"{lbl[:7]:>7}" for lbl in labels))
    print("-" * 64)
    for cat, a, b in TEST_PAIRS[:7]:
        with torch.no_grad():
            inp = tokenizer([a, b], [b, a], padding=True, truncation=True, max_length=256, return_tensors="pt")
            probs = torch.softmax(model(**inp).logits, dim=-1).numpy()
        for direction, p in zip(["A>B", "B>A"], probs):
            scores = " | ".join(f"{val:7.3f}" for val in p)
            print(f"{cat:<16} | {direction:<3} | {scores}")


def run_ollama_spike(model_name: str, base_url: str) -> None:
    import httpx

    print(f"\n=== 3. Ollama Probe ({model_name} @ {base_url}) ===")
    payload = {
        "model": model_name,
        "messages": [{"role": "user", "content": "صنف الطلب التالي إلى فئة واحدة فقط (جمارك أو ضرائب): أريد الاستعلام عن شحنة في ميناء الإسكندرية."}],
        "temperature": 0.0,
        "max_tokens": 16,
        "logprobs": True,
    }
    for run_label in ["COLD (first call)", "WARM (second call)"]:
        ts = time.perf_counter()
        try:
            resp = httpx.post(f"{base_url}/chat/completions", json=payload, timeout=120.0)
            elapsed_ms = (time.perf_counter() - ts) * 1000.0
            resp.raise_for_status()
            data = resp.json()
            choice = data["choices"][0]
            has_logprobs = choice.get("logprobs") is not None
            content = choice["message"]["content"].strip().replace("\n", " ")
            print(f"{run_label}: {elapsed_ms:.1f}ms | logprobs_returned={has_logprobs} | reply={content[:60]}")
        except Exception as exc:
            print(f"{run_label}: FAILED ({exc})")
            break

    try:
        smi = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,memory.used,memory.total,power.draw", "--format=csv,noheader"],
            text=True,
        ).strip()
        print(f"nvidia-smi: {smi}")
    except Exception:
        print("nvidia-smi not available in PATH.")


def run_nli_under_ollama_load(model_name: str, base_url: str) -> None:
    """Measure NLI batch-of-6 CPU latency while Ollama is actively generating (real contention)."""
    import httpx

    print(f"\n=== 4. Concurrent Load Spike (mDeBERTa batch-of-6 while {model_name} generates) ===")
    tokenizer = AutoTokenizer.from_pretrained(NLI_MODEL)
    model = AutoModelForSequenceClassification.from_pretrained(NLI_MODEL)
    model.eval()

    stop_event = threading.Event()
    gen_count = {"n": 0}

    def ollama_bg_loop() -> None:
        payload = {
            "model": model_name,
            "messages": [{"role": "user", "content": "اشرح خطوات التخليص الجمركي في ميناء الإسكندرية بالتفصيل في خمس نقاط."}],
            "temperature": 0.0,
            "max_tokens": 128,
        }
        while not stop_event.is_set():
            try:
                httpx.post(f"{base_url}/chat/completions", json=payload, timeout=120.0)
                gen_count["n"] += 1
            except Exception:
                break

    bg = threading.Thread(target=ollama_bg_loop, daemon=True)
    bg.start()
    time.sleep(1.5)  # let Ollama begin active generation

    batch_6_a = [TEST_PAIRS[0][1], TEST_PAIRS[0][2], TEST_PAIRS[4][1], TEST_PAIRS[4][2], TEST_PAIRS[3][1], TEST_PAIRS[3][2]]
    batch_6_b = [TEST_PAIRS[0][2], TEST_PAIRS[0][1], TEST_PAIRS[4][2], TEST_PAIRS[4][1], TEST_PAIRS[3][2], TEST_PAIRS[3][1]]

    latencies = []
    for _ in range(3):
        ts = time.perf_counter()
        with torch.no_grad():
            inp = tokenizer(batch_6_a, batch_6_b, padding=True, truncation=True, max_length=256, return_tensors="pt")
            _ = model(**inp).logits
        latencies.append((time.perf_counter() - ts) * 1000.0)

    stop_event.set()
    bg.join(timeout=5.0)
    print(f"Batch-of-6 under active Ollama load: min={min(latencies):.1f}ms, avg={np.mean(latencies):.1f}ms, max={max(latencies):.1f}ms (bg completions={gen_count['n']})")


def main() -> None:
    parser = argparse.ArgumentParser(description="EAIC MVP Step 0 Hardware & Calibration Spike")
    parser.add_argument("--ollama-model", default="", help="Optional Ollama model tag to probe (e.g. qwen2.5:1.5b-instruct)")
    parser.add_argument("--ollama-url", default="http://localhost:11434/v1", help="OpenAI-compatible Ollama URL")
    parser.add_argument("--concurrent-load", action="store_true", help="Also benchmark NLI batch-of-6 while Ollama is generating")
    args = parser.parse_args()

    run_e5_spike()
    run_nli_spike()
    if args.ollama_model:
        run_ollama_spike(args.ollama_model, args.ollama_url)
        if args.concurrent_load:
            run_nli_under_ollama_load(args.ollama_model, args.ollama_url)


if __name__ == "__main__":
    main()
