"""Controlled Head-to-Head Benchmark: GPTCache vs. MeanCache vs. MasriCache on Egyptian Arabic.

Protocol (zero test leakage, controlled encoder):
- Every system receives identical pre-seeded cache entries and identical L2-normalized
  embeddings from `intfloat/multilingual-e5-small` (with `query: ` prefix).
- Dataset: 120 stratified Egyptian Arabic administrative pairs (36 Dev / 84 Held-Out Test)
  spanning 5 strata: positive paraphrases, Egyptian negation reversals, lexical antonyms,
  numeric/date/currency reversals, and benign-word traps / unrelated queries.
- Systems compared on the unseen 84-pair Test Split:
  1. GPTCache (Default Cosine, tau=0.85)
  2. GPTCache (Strict Cosine, tau=0.90)
  3. MeanCache (Dev-Calibrated Scalar Cosine, F1-optimal tau_tuned)
  4. MeanCache-Safe (Dev-Calibrated Scalar Cosine, low-FAR tau_safe)
  5. MasriCache Stage 1 (Ablation: Cosine + 5-slot Egyptian struct_sig)
  6. MasriCache Full (Proposed: Cosine + 5-slot struct_sig + Short-Circuit Bidirectional NLI)

Outputs (saved to eaic-mvp/benchmarks/results/):
- benchmark_results.json
- comparison_summary.md
- comparison_table.tex
- fig_far_f1_comparison.png
- fig_stratum_false_hits.png
- fig_pareto_sweep.png
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import httpx
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "services" / "gateway"))

from privacy import extract_struct_sig, normalize_arabic  # noqa: E402

BENCH_PATH = Path(__file__).resolve().parent / "egyptian_cache_bench_120.json"
OUT_DIR = Path(__file__).resolve().parent / "results"
OUT_DIR.mkdir(parents=True, exist_ok=True)

E5_MODEL_NAME = "intfloat/multilingual-e5-small"
NLI_MODEL_NAME = "MoritzLaurer/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7"
EMBED_PREFIX = "query: "


class HttpNlpBackend:
    """Calls the running EAIC Docker nlp-service (http://localhost:8001) via httpx."""

    def __init__(self, base_url: str) -> None:
        self.base_url = base_url.rstrip("/")
        self.client = httpx.Client(timeout=60.0)
        h = self.client.get(f"{self.base_url}/health")
        h.raise_for_status()
        info = h.json()
        self.device_label = f"docker-nlp-service ({info.get('e5_model', 'e5-small')})"

    def encode_single(self, text: str) -> tuple[np.ndarray, float]:
        t0 = time.perf_counter()
        r = self.client.post(f"{self.base_url}/embed", json={"texts": [text], "apply_prefix": True})
        r.raise_for_status()
        data = r.json()
        return np.array(data["embeddings"][0], dtype=np.float32), (time.perf_counter() - t0) * 1000.0

    def nli_score(self, premise: str, hypothesis: str) -> tuple[dict, float]:
        t0 = time.perf_counter()
        r = self.client.post(
            f"{self.base_url}/nli/batch",
            json={"pairs": [{"premise": premise, "hypothesis": hypothesis}], "caller": "cache_validation"},
        )
        r.raise_for_status()
        data = r.json()
        return data["results"][0], (time.perf_counter() - t0) * 1000.0


class LocalTorchNlpBackend:
    """Loads e5-small and mDeBERTa-v3 locally with pure PyTorch + transformers (blocking sklearn/scipy DLLs)."""

    def __init__(self) -> None:
        # Prevent transformers from importing optional sklearn/scipy C extensions blocked by WDAC
        sys.modules["sklearn"] = None  # type: ignore[assignment]
        sys.modules["scipy"] = None  # type: ignore[assignment]
        import torch
        import torch.nn.functional as F
        from transformers import AutoModel, AutoModelForSequenceClassification, AutoTokenizer

        self.torch = torch
        self.F = F
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.device_label = f"local-{self.device}"
        print(f"[bench] Loading local HuggingFace models on {self.device}...")
        t0 = time.perf_counter()
        self.e5_tok = AutoTokenizer.from_pretrained(E5_MODEL_NAME)
        self.e5_model = AutoModel.from_pretrained(E5_MODEL_NAME).to(self.device)
        self.e5_model.eval()

        self.nli_tok = AutoTokenizer.from_pretrained(NLI_MODEL_NAME)
        self.nli_model = AutoModelForSequenceClassification.from_pretrained(NLI_MODEL_NAME).to(self.device)
        self.nli_model.eval()

        label2id = {k.lower(): v for k, v in self.nli_model.config.label2id.items()}
        self.entail_idx = label2id.get("entailment", 0)
        self.contrad_idx = label2id.get("contradiction", 2)
        print(f"[bench] Models loaded in {time.perf_counter() - t0:.2f}s (device={self.device})")

    def encode_single(self, text: str) -> tuple[np.ndarray, float]:
        t0 = time.perf_counter()
        batch = self.e5_tok([f"{EMBED_PREFIX}{text}"], padding=True, truncation=True, max_length=256, return_tensors="pt").to(self.device)
        with self.torch.no_grad():
            out = self.e5_model(**batch)
            mask = batch["attention_mask"].unsqueeze(-1).expand(out.last_hidden_state.size()).float()
            pooled = (out.last_hidden_state * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-9)
            vec = self.F.normalize(pooled, p=2, dim=1)[0].cpu().numpy()
        return vec, (time.perf_counter() - t0) * 1000.0

    def nli_score(self, premise: str, hypothesis: str) -> tuple[dict, float]:
        t0 = time.perf_counter()
        batch = self.nli_tok([premise], [hypothesis], padding=True, truncation=True, max_length=256, return_tensors="pt").to(self.device)
        with self.torch.no_grad():
            logits = self.nli_model(**batch).logits
            probs = self.torch.softmax(logits, dim=-1)[0].cpu().tolist()
        e = float(probs[self.entail_idx])
        c = float(probs[self.contrad_idx])
        return {"entailment": round(e, 4), "contradiction": round(c, 4), "neutral": round(1.0 - e - c, 4)}, (time.perf_counter() - t0) * 1000.0


def evaluate_predictions(records: list[dict], preds: list[bool], latencies: list[float]) -> dict:
    tp = fp = tn = fn = 0
    for rec, pred in zip(records, preds):
        gold = rec["expected"] == "hit"
        if pred and gold:
            tp += 1
        elif pred and not gold:
            fp += 1
        elif not pred and not gold:
            tn += 1
        else:
            fn += 1

    far = (fp / (fp + tn) * 100.0) if (fp + tn) else 0.0
    frr = (fn / (fn + tp) * 100.0) if (fn + tp) else 0.0
    precision = (tp / (tp + fp) * 100.0) if (tp + fp) else 100.0
    recall = (tp / (tp + fn) * 100.0) if (tp + fn) else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0
    acc = ((tp + tn) / len(records) * 100.0) if records else 0.0
    fhr = (fp / (tp + fp) * 100.0) if (tp + fp) else 0.0  # False Cache Hit Rate among served hits

    lat_arr = np.array(latencies, dtype=float)
    return {
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "far_pct": round(far, 2),
        "fhr_pct": round(fhr, 2),
        "frr_pct": round(frr, 2),
        "precision_pct": round(precision, 2),
        "recall_pct": round(recall, 2),
        "f1_pct": round(f1, 2),
        "accuracy_pct": round(acc, 2),
        "p50_ms": round(float(np.percentile(lat_arr, 50)), 2),
        "p95_ms": round(float(np.percentile(lat_arr, 95)), 2),
    }


def mcnemar_exact(records: list[dict], pred_a: list[bool], pred_b: list[bool]) -> dict:
    """Exact two-sided McNemar test comparing correctness of system A vs system B."""
    b_only = 0  # A right, B wrong
    c_only = 0  # A wrong, B right
    for rec, pa, pb in zip(records, pred_a, pred_b):
        gold = rec["expected"] == "hit"
        ca = pa == gold
        cb = pb == gold
        if ca and not cb:
            b_only += 1
        elif not ca and cb:
            c_only += 1
    n = b_only + c_only
    if n == 0:
        p_val = 1.0
    else:
        k = min(b_only, c_only)
        p_val = min(1.0, 2.0 * sum(math.comb(n, i) for i in range(k + 1)) * (0.5 ** n))
    return {"a_better": b_only, "b_better": c_only, "p_value": round(p_val, 6)}


def predict_cosine(records: list[dict], tau: float) -> tuple[list[bool], list[float]]:
    preds = [r["cosine"] >= tau for r in records]
    lats = [r["embed_ms"] + 0.3 for r in records]  # embedding + HNSW vector lookup (~0.3ms)
    return preds, lats


def predict_masri_stage1(records: list[dict], tau: float) -> tuple[list[bool], list[float]]:
    preds = []
    lats = []
    for r in records:
        hit = (r["cosine"] >= tau) and r["struct_match"]
        preds.append(hit)
        lats.append(r["embed_ms"] + 0.3 + r["struct_ms"])
    return preds, lats


def predict_masri_full(records: list[dict], tau: float, theta_nli: float, contra_cap: float = 0.25) -> tuple[list[bool], list[float]]:
    preds = []
    lats = []
    for r in records:
        t = r["embed_ms"] + 0.3 + r["struct_ms"]
        if r["cosine"] < tau or not r["struct_match"]:
            preds.append(False)
            lats.append(t)
            continue
        # Short-circuiting bidirectional NLI: A->B first, skip B->A if A->B fails
        t += r["nli_fwd_ms"]
        fwd_ok = (r["nli_fwd"]["entailment"] >= theta_nli) and (r["nli_fwd"]["contradiction"] < contra_cap)
        if not fwd_ok:
            preds.append(False)
            lats.append(t)
            continue
        t += r["nli_rev_ms"]
        rev_ok = (r["nli_rev"]["entailment"] >= theta_nli) and (r["nli_rev"]["contradiction"] < contra_cap)
        preds.append(rev_ok)
        lats.append(t)
    return preds, lats


def calibrate_on_dev(dev_records: list[dict]) -> dict:
    """Learn optimal thresholds strictly on the Dev Split (zero test leakage)."""
    taus = [round(x, 2) for x in np.arange(0.75, 0.995, 0.01)]

    # 1. MeanCache (F1-optimal scalar cosine threshold)
    best_mean_f1 = (-1.0, 0.90)
    # 2. MeanCache-Safe (highest recall subject to FAR <= 5% on dev, else lowest FAR)
    best_safe = (-1.0, -1.0, 0.95)  # (-far, recall, tau)

    for tau in taus:
        p, l = predict_cosine(dev_records, tau)
        m = evaluate_predictions(dev_records, p, l)
        if m["f1_pct"] > best_mean_f1[0]:
            best_mean_f1 = (m["f1_pct"], tau)
        if m["far_pct"] <= 5.0:
            cand = (0.0, m["recall_pct"], tau)
        else:
            cand = (-m["far_pct"], m["recall_pct"], tau)
        if cand > best_safe:
            best_safe = cand

    # 3. MasriCache Full (tune tau and theta_nli on Dev prioritizing FAR == 0 then max F1)
    best_masri = (-1.0, -1.0, 0.85, 0.70)  # (-far, f1, tau, theta)
    for tau in [round(x, 2) for x in np.arange(0.80, 0.965, 0.02)]:
        for theta in [0.55, 0.60, 0.65, 0.70, 0.75, 0.80]:
            p, l = predict_masri_full(dev_records, tau, theta)
            m = evaluate_predictions(dev_records, p, l)
            cand = (-m["far_pct"], m["f1_pct"], tau, theta)
            if cand > best_masri:
                best_masri = cand

    return {
        "meancache_tau_f1": best_mean_f1[1],
        "meancache_tau_safe": best_safe[2],
        "masricache_tau": best_masri[2],
        "masricache_theta_nli": best_masri[3],
    }


def make_charts(
    summary: dict,
    stratum_fp: dict,
    sweep_data: dict,
    system_order: list[str],
    short_labels: dict[str, str],
) -> None:
    plt.rcParams.update({"font.size": 10, "axes.edgecolor": "#DADCE0", "axes.linewidth": 0.8})

    # Chart 1: FAR (lower is better) vs F1 (higher is better)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 4.8), dpi=300)
    labels = [short_labels[s] for s in system_order]
    fars = [summary[s]["far_pct"] for s in system_order]
    f1s = [summary[s]["f1_pct"] for s in system_order]
    colors = ["#C5221F", "#E37400", "#F9AB00", "#F29900", "#1A73E8", "#137333"]

    x = np.arange(len(labels))
    bars1 = ax1.bar(x, fars, color=colors, width=0.58, edgecolor="#202124", linewidth=0.5)
    ax1.set_title("False Acceptance Rate (FAR %) — Lower Is Safer", fontweight="bold", pad=10)
    ax1.set_ylabel("FAR (%) — Unsafe Hits on Negations/Antonyms/Numbers")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, rotation=20, ha="right", fontsize=8.5)
    ax1.set_ylim(0, max(max(fars) * 1.18, 10))
    ax1.grid(axis="y", linestyle="--", alpha=0.4)
    for b, v in zip(bars1, fars):
        ax1.text(b.get_x() + b.get_width() / 2, v + 1.2, f"{v:.1f}%", ha="center", va="bottom", fontsize=8.5, fontweight="bold")

    bars2 = ax2.bar(x, f1s, color=colors, width=0.58, edgecolor="#202124", linewidth=0.5)
    ax2.set_title("Overall F1 Score (%) — Higher Is Better", fontweight="bold", pad=10)
    ax2.set_ylabel("F1 Score (%)")
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, rotation=20, ha="right", fontsize=8.5)
    ax2.set_ylim(0, 108)
    ax2.grid(axis="y", linestyle="--", alpha=0.4)
    for b, v in zip(bars2, f1s):
        ax2.text(b.get_x() + b.get_width() / 2, v + 1.5, f"{v:.1f}%", ha="center", va="bottom", fontsize=8.5, fontweight="bold")

    fig.suptitle("Egyptian Arabic Semantic Cache Comparison (Held-Out Test Split, n=84 Pairs)", fontsize=12, fontweight="bold")
    fig.tight_layout()
    fig.savefig(OUT_DIR / "fig_far_f1_comparison.png", dpi=300)
    plt.close(fig)

    # Chart 2: Unsafe False Hits (FP) by Stratum
    neg_strata = ["negation_reversal", "lexical_antonym", "numeric_date_currency", "hard_traps_and_unrelated"]
    stratum_names = ["Egyptian\nNegations (21)", "Lexical\nAntonyms (14)", "Numeric / Date /\nCurrency (14)", "Unrelated\nIntents (7)"]
    plot_systems = [system_order[0], system_order[2], system_order[4], system_order[5]]
    plot_colors = ["#C5221F", "#F9AB00", "#1A73E8", "#137333"]

    fig, ax = plt.subplots(figsize=(10.5, 4.8), dpi=300)
    x = np.arange(len(neg_strata))
    w = 0.19
    for idx, sys_name in enumerate(plot_systems):
        vals = [stratum_fp[sys_name][st] for st in neg_strata]
        offset = (idx - 1.5) * w
        bars = ax.bar(x + offset, vals, width=w, label=short_labels[sys_name], color=plot_colors[idx], edgecolor="#202124", linewidth=0.4)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.35, str(v), ha="center", va="bottom", fontsize=8, fontweight="bold")

    ax.set_title("Unsafe False Cache Hits (FP) by Linguistic Stratum (Held-Out Test Split)", fontweight="bold", pad=10)
    ax.set_ylabel("Number of Unsafe False Cache Hits (FP)")
    ax.set_xticks(x)
    ax.set_xticklabels(stratum_names, fontsize=9)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.legend(frameon=True, fontsize=8.5)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "fig_stratum_false_hits.png", dpi=300)
    plt.close(fig)

    # Chart 3: FAR vs FRR Pareto Curve across cosine threshold tau
    fig, ax = plt.subplots(figsize=(8.2, 5.2), dpi=300)
    for label, key, color, marker in [
        ("Cosine-Only (GPTCache / MeanCache Family)", "cosine", "#C5221F", "o"),
        ("MasriCache Stage 1 (Cosine + 5-Slot struct_sig)", "stage1", "#1A73E8", "s"),
        ("MasriCache Full (Cosine + struct_sig + Bidirectional NLI)", "full", "#137333", "^"),
    ]:
        pts = sweep_data[key]
        frrs = [p["frr_pct"] for p in pts]
        fars = [p["far_pct"] for p in pts]
        ax.plot(frrs, fars, marker=marker, markersize=4.5, linewidth=2.0, color=color, label=label)
        # Annotate selected tau points
        for p in pts:
            if p["tau"] in (0.85, 0.90, 0.94, 0.98):
                ax.annotate(f"τ={p['tau']:.2f}", (p["frr_pct"], p["far_pct"]), textcoords="offset points", xytext=(4, 4), fontsize=7.5, color=color)

    ax.set_title("FAR–FRR Pareto Frontier Across Cosine Thresholds τ ∈ [0.75, 0.99] (RQ3)", fontweight="bold", pad=10)
    ax.set_xlabel("False Rejection Rate — FRR (%) [Missed Paraphrases, Lower Is Better]")
    ax.set_ylabel("False Acceptance Rate — FAR (%) [Unsafe Hits, Lower Is Better]")
    ax.set_xlim(-2, 105)
    ax.set_ylim(-2, 105)
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend(loc="upper right", frameon=True, fontsize=8.5)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "fig_pareto_sweep.png", dpi=300)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--nlp-url", default="http://localhost:8001", help="EAIC Docker nlp-service URL")
    parser.add_argument("--local-hf", action="store_true", help="Force local HuggingFace PyTorch models")
    args = parser.parse_args()

    dataset = json.loads(BENCH_PATH.read_text(encoding="utf-8"))
    pairs = dataset["pairs"]
    print(f"[bench] Loaded {len(pairs)} pairs ({sum(p['split']=='dev' for p in pairs)} dev, {sum(p['split']=='test' for p in pairs)} test)")

    backend = None
    if not args.local_hf:
        try:
            backend = HttpNlpBackend(args.nlp_url)
            print(f"[bench] Connected to live EAIC NLP service: {backend.device_label}")
        except Exception as exc:
            print(f"[bench] Live nlp-service ({args.nlp_url}) unavailable ({exc}); falling back to local PyTorch...")
    if backend is None:
        backend = LocalTorchNlpBackend()

    device = backend.device_label

    # Warmup pass so timings reflect warm steady state
    _ = backend.encode_single("أوافق على معالجة البيانات")
    _ = backend.nli_score("أوافق على معالجة البيانات", "مش موافق على معالجة البيانات")

    # Precompute canonicalization, embeddings, struct_sig, and bidirectional NLI for every pair
    t_all = time.perf_counter()
    enriched: list[dict] = []
    for p in pairs:
        seed_norm = normalize_arabic(p["seed"])
        query_norm = normalize_arabic(p["query"])

        seed_vec, _ = backend.encode_single(seed_norm)
        query_vec, embed_ms = backend.encode_single(query_norm)
        cosine = float(np.dot(seed_vec, query_vec))

        ts0 = time.perf_counter()
        seed_sig = extract_struct_sig(seed_norm)
        query_sig = extract_struct_sig(query_norm)
        struct_match = seed_sig == query_sig
        struct_ms = (time.perf_counter() - ts0) * 1000.0

        fwd, fwd_ms = backend.nli_score(query_norm, seed_norm)
        rev, rev_ms = backend.nli_score(seed_norm, query_norm)

        enriched.append({
            **p,
            "cosine": round(cosine, 4),
            "embed_ms": round(embed_ms, 2),
            "struct_match": struct_match,
            "seed_sig": seed_sig,
            "query_sig": query_sig,
            "struct_ms": round(struct_ms, 3),
            "nli_fwd": fwd,
            "nli_fwd_ms": round(fwd_ms, 2),
            "nli_rev": rev,
            "nli_rev_ms": round(rev_ms, 2),
        })

    print(f"[bench] Scored all {len(enriched)} pairs in {time.perf_counter() - t_all:.1f}s on {device}")

    dev_records = [r for r in enriched if r["split"] == "dev"]
    test_records = [r for r in enriched if r["split"] == "test"]

    cal = calibrate_on_dev(dev_records)
    print(f"[bench] Dev-calibrated parameters: {cal}")

    systems = [
        ("GPTCache (Default tau=0.85)", lambda recs: predict_cosine(recs, 0.85)),
        ("GPTCache (Strict tau=0.90)", lambda recs: predict_cosine(recs, 0.90)),
        (f"MeanCache (Dev F1-Tuned tau={cal['meancache_tau_f1']:.2f})", lambda recs: predict_cosine(recs, cal["meancache_tau_f1"])),
        (f"MeanCache-Safe (Dev Low-FAR tau={cal['meancache_tau_safe']:.2f})", lambda recs: predict_cosine(recs, cal["meancache_tau_safe"])),
        (f"MasriCache Stage 1 (tau={cal['masricache_tau']:.2f} + struct_sig)", lambda recs: predict_masri_stage1(recs, cal["masricache_tau"])),
        (f"MasriCache Full (tau={cal['masricache_tau']:.2f} + struct_sig + Bi-NLI>={cal['masricache_theta_nli']:.2f})", lambda recs: predict_masri_full(recs, cal["masricache_tau"], cal["masricache_theta_nli"])),
    ]
    short_labels = {
        systems[0][0]: "GPTCache\n(τ=0.85)",
        systems[1][0]: "GPTCache\n(τ=0.90)",
        systems[2][0]: f"MeanCache\n(τ={cal['meancache_tau_f1']:.2f})",
        systems[3][0]: f"MeanCache-Safe\n(τ={cal['meancache_tau_safe']:.2f})",
        systems[4][0]: "MasriCache\nStage 1",
        systems[5][0]: "MasriCache\nFull (Ours)",
    }

    summary_test: dict[str, dict] = {}
    summary_all120: dict[str, dict] = {}
    test_preds: dict[str, list[bool]] = {}
    stratum_fp: dict[str, dict[str, int]] = {}
    stratum_detail: dict[str, dict[str, dict]] = {}

    strata_list = ["positive_paraphrase", "negation_reversal", "lexical_antonym", "numeric_date_currency", "hard_traps_and_unrelated"]

    for name, fn in systems:
        preds_t, lats_t = fn(test_records)
        test_preds[name] = preds_t
        summary_test[name] = evaluate_predictions(test_records, preds_t, lats_t)

        preds_a, lats_a = fn(enriched)
        summary_all120[name] = evaluate_predictions(enriched, preds_a, lats_a)

        stratum_fp[name] = {}
        stratum_detail[name] = {}
        for st in strata_list:
            sub_idx = [i for i, r in enumerate(test_records) if r["stratum"] == st]
            sub_recs = [test_records[i] for i in sub_idx]
            sub_preds = [preds_t[i] for i in sub_idx]
            sub_lats = [lats_t[i] for i in sub_idx]
            m = evaluate_predictions(sub_recs, sub_preds, sub_lats)
            stratum_fp[name][st] = m["fp"]
            stratum_detail[name][st] = m

    # McNemar significance tests: MasriCache Full vs every baseline on Held-Out Test Split
    masri_full_name = systems[-1][0]
    mcnemar_results = {}
    for name, _ in systems[:-1]:
        mcnemar_results[name] = mcnemar_exact(test_records, test_preds[masri_full_name], test_preds[name])

    # Threshold sweep for Pareto curve (Test Split)
    sweep_taus = [round(x, 2) for x in np.arange(0.75, 0.995, 0.01)]
    sweep_data = {"cosine": [], "stage1": [], "full": []}
    for tau in sweep_taus:
        for key, fn in [
            ("cosine", lambda r, t=tau: predict_cosine(r, t)),
            ("stage1", lambda r, t=tau: predict_masri_stage1(r, t)),
            ("full", lambda r, t=tau: predict_masri_full(r, t, cal["masricache_theta_nli"])),
        ]:
            p, l = fn(test_records)
            m = evaluate_predictions(test_records, p, l)
            sweep_data[key].append({"tau": tau, "far_pct": m["far_pct"], "frr_pct": m["frr_pct"], "f1_pct": m["f1_pct"]})

    # Collect error cases of MasriCache Full on Test Split for transparent error analysis
    masri_errors = []
    for rec, pred in zip(test_records, test_preds[masri_full_name]):
        gold = rec["expected"] == "hit"
        if pred != gold:
            masri_errors.append({
                "id": rec["id"],
                "stratum": rec["stratum"],
                "expected": rec["expected"],
                "predicted": "hit" if pred else "miss",
                "cosine": rec["cosine"],
                "struct_match": rec["struct_match"],
                "nli_fwd": rec["nli_fwd"],
                "nli_rev": rec["nli_rev"],
                "seed": rec["seed"],
                "query": rec["query"],
            })

    # Cosine similarity statistics by stratum (great thesis insight!)
    stratum_cosine_stats = {}
    for st in strata_list:
        vals = [r["cosine"] for r in enriched if r["stratum"] == st]
        stratum_cosine_stats[st] = {
            "mean": round(float(np.mean(vals)), 4),
            "median": round(float(np.median(vals)), 4),
            "min": round(float(np.min(vals)), 4),
            "max": round(float(np.max(vals)), 4),
        }

    # Save JSON
    payload = {
        "device": str(device),
        "encoder": E5_MODEL_NAME,
        "nli_model": NLI_MODEL_NAME,
        "calibration_dev": cal,
        "test_summary": summary_test,
        "all120_summary": summary_all120,
        "stratum_test_detail": stratum_detail,
        "stratum_cosine_stats": stratum_cosine_stats,
        "mcnemar_masricache_full_vs": mcnemar_results,
        "masricache_full_test_errors": masri_errors,
        "pareto_sweep_test": sweep_data,
        "pairs_scored": enriched,
    }
    (OUT_DIR / "benchmark_results.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    # Charts
    make_charts(summary_test, stratum_fp, sweep_data, [s[0] for s in systems], short_labels)

    # Markdown Summary
    md_lines = [
        "# Egyptian Arabic Semantic Cache Benchmark Results (120 Pairs)",
        "",
        f"- **Controlled Encoder (All Systems):** `{E5_MODEL_NAME}` (384-d, L2-normalized)",
        f"- **NLI Verifier (MasriCache Stage 2):** `{NLI_MODEL_NAME}` (Short-circuit bidirectional)",
        f"- **Compute Device:** `{device}`",
        f"- **Split:** 36 Dev pairs (calibration only) / **84 Held-Out Test pairs** (28 Expected HIT, 56 Expected MISS)",
        f"- **Dev-Calibrated Thresholds:** MeanCache F1-optimal $\\tau = {cal['meancache_tau_f1']:.2f}$, MeanCache-Safe $\\tau = {cal['meancache_tau_safe']:.2f}$, MasriCache $\\tau = {cal['masricache_tau']:.2f}$ & $\\theta_{{\\text{{NLI}}}} = {cal['masricache_theta_nli']:.2f}$",
        "",
        "## 1. Overall Results — Held-Out Test Split (n = 84 Pairs)",
        "",
        "| System | TP | FP (Unsafe!) | TN | FN | FAR (%) ↓ | FHR (%) ↓ | FRR (%) ↓ | Precision (%) | Recall (%) | F1 (%) ↑ | Acc (%) ↑ | p50 / p95 (ms) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, _ in systems:
        m = summary_test[name]
        md_lines.append(
            f"| **{name}** | {m['tp']} | **{m['fp']}** | {m['tn']} | {m['fn']} | **{m['far_pct']:.1f}%** | {m['fhr_pct']:.1f}% | {m['frr_pct']:.1f}% | {m['precision_pct']:.1f}% | {m['recall_pct']:.1f}% | **{m['f1_pct']:.1f}%** | {m['accuracy_pct']:.1f}% | {m['p50_ms']:.1f} / {m['p95_ms']:.1f} |"
        )

    md_lines += [
        "",
        "## 2. Unsafe False Cache Hits (FP) by Stratum — Held-Out Test Split",
        "",
        "| System | Negations (21) | Lexical Antonyms (14) | Numeric/Date/Curr (14) | Unrelated (7) | Total Unsafe FP (56) |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for name, _ in systems:
        d = stratum_fp[name]
        tot = sum(d[st] for st in ["negation_reversal", "lexical_antonym", "numeric_date_currency", "hard_traps_and_unrelated"])
        md_lines.append(
            f"| {name} | {d['negation_reversal']} | {d['lexical_antonym']} | {d['numeric_date_currency']} | {d['hard_traps_and_unrelated']} | **{tot}** |"
        )

    md_lines += [
        "",
        "## 3. Cosine Similarity Distribution Across Strata (All 120 Pairs — Proof of Negation Blindness)",
        "",
        "| Stratum | Expected | Mean Cosine | Median Cosine | Min | Max |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for st in strata_list:
        s = stratum_cosine_stats[st]
        exp = dataset["metadata"]["strata"][st]["expected"]
        md_lines.append(f"| `{st}` | {exp} | {s['mean']:.4f} | {s['median']:.4f} | {s['min']:.4f} | {s['max']:.4f} |")

    md_lines += [
        "",
        "## 4. Paired McNemar Statistical Significance (MasriCache Full vs. Baselines, Test Split)",
        "",
        "| Baseline Compared | MasriCache Right / Baseline Wrong | Baseline Right / MasriCache Wrong | Exact $p$-value | Significant ($p < 0.01$)? |",
        "|---|---:|---:|---:|---|",
    ]
    for name, res in mcnemar_results.items():
        sig = "Yes" if res["p_value"] < 0.01 else ("Marginal (p<0.05)" if res["p_value"] < 0.05 else "No")
        md_lines.append(f"| {name} | {res['a_better']} | {res['b_better']} | `{res['p_value']}` | {sig} |")

    md_lines += [
        "",
        "## 5. Transparent Error Analysis (MasriCache Full on Held-Out Test Split)",
        "",
    ]
    if not masri_errors:
        md_lines.append("Zero errors on the held-out test split.")
    else:
        for e in masri_errors:
            md_lines.append(
                f"- `{e['id']}` (`{e['stratum']}`, expected `{e['expected']}`, predicted `{e['predicted']}`, cos={e['cosine']}, struct_match={e['struct_match']}, fwd_ent={e['nli_fwd']['entailment']}, rev_ent={e['nli_rev']['entailment']}): `{e['seed']}` vs `{e['query']}`"
            )

    (OUT_DIR / "comparison_summary.md").write_text("\n".join(md_lines), encoding="utf-8")

    # Thesis-ready LaTeX Table
    tex_lines = [
        r"\begin{table}[htbp]",
        r"\centering",
        r"\small",
        r"\caption{Controlled Head-to-Head Comparison of Semantic Caching Strategies on Held-Out Egyptian Arabic Benchmark ($n = 84$ Pairs; Controlled Encoder: \texttt{multilingual-e5-small})}",
        r"\label{tab:cache_benchmark_120}",
        r"\renewcommand{\arraystretch}{1.15}",
        r"\begin{tabularx}{\textwidth}{@{}X r r r r r r r@{}}",
        r"\toprule",
        r"\textbf{Cache Strategy} & \textbf{FP} & \textbf{FAR (\%)} $\downarrow$ & \textbf{FRR (\%)} $\downarrow$ & \textbf{Prec. (\%)} & \textbf{Rec. (\%)} & \textbf{F1 (\%)} $\uparrow$ & \textbf{$p95$ (ms)} \\",
        r"\midrule",
    ]
    tex_names = [
        r"GPTCache (Default $\tau = 0.85$)",
        r"GPTCache (Strict $\tau = 0.90$)",
        rf"MeanCache (Dev F1-Tuned $\tau = {cal['meancache_tau_f1']:.2f}$)",
        rf"MeanCache-Safe (Dev Low-FAR $\tau = {cal['meancache_tau_safe']:.2f}$)",
        rf"MasriCache Stage~1 ($\tau = {cal['masricache_tau']:.2f}$ + \texttt{{struct\_sig}})",
        rf"\textbf{{MasriCache Full (Stage~1 + Bi-NLI)}}",
    ]
    for (name, _), tname in zip(systems, tex_names):
        m = summary_test[name]
        row_prefix = r"\rowcolor{green!12} " if name == masri_full_name else ""
        tex_lines.append(
            f"{row_prefix}{tname} & {m['fp']} & {m['far_pct']:.1f} & {m['frr_pct']:.1f} & {m['precision_pct']:.1f} & {m['recall_pct']:.1f} & {m['f1_pct']:.1f} & {m['p95_ms']:.1f} \\\\"
        )
    tex_lines += [
        r"\bottomrule",
        r"\end{tabularx}",
        r"\end{table}",
    ]
    (OUT_DIR / "comparison_table.tex").write_text("\n".join(tex_lines), encoding="utf-8")

    print("\n=== HELD-OUT TEST SPLIT SUMMARY (n=84) ===")
    for name, _ in systems:
        m = summary_test[name]
        print(f"{name:62s} | FP={m['fp']:2d} FAR={m['far_pct']:5.1f}% FRR={m['frr_pct']:5.1f}% Prec={m['precision_pct']:5.1f}% Rec={m['recall_pct']:5.1f}% F1={m['f1_pct']:5.1f}% p95={m['p95_ms']:5.1f}ms")
    print(f"\n[bench] Saved all results & charts to: {OUT_DIR}")


if __name__ == "__main__":
    main()
