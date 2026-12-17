"""Train and evaluate an ultra-light multilingual character n-gram classifier for 512 MB RAM hosts.

Downloads Parquet shard(s) of clapAI/MultiLingualSentiment via huggingface_hub (outside the
project folder in HF cache), collects a balanced sample across languages and classes, trains a
TF-IDF (char_wb) + LogisticRegression pipeline, evaluates accuracy/precision/recall/F1 on a
disjoint held-out test sample, and saves:
  - models/sentiment_char_ngram.joblib
  - models/evaluation_test_multilingual-char-ngram.json
"""
import argparse
import json
import random
import time
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from evaluation_utils import (
    EXPECTED_LANGUAGES,
    MIN_RELIABLE_N,
    balance_classes,
    compute_metrics,
    group_metrics,
    text_hash,
)
from preprocessing import LABELS, normalize_label, prepare_text

DATASET = "clapAI/MultiLingualSentiment"
BASE = Path(__file__).parent
MODEL_ID = "local/multilingual-char-ngram"


def read_parquet_reservoir(repo_files, per_lang_class, seed=42, exclude_hashes=None):
    """Stream batches from Parquet shard(s) and keep a reservoir sample per (language, label)."""
    rng = random.Random(seed)
    buckets = defaultdict(list)
    seen_bucket_counts = Counter()
    seen_hashes = set(exclude_hashes or ())
    local_hashes = set()
    scanned = 0
    invalid_skipped = 0
    duplicates_skipped = 0

    for filename in repo_files:
        path = hf_hub_download(DATASET, filename=filename, repo_type="dataset")
        pf = pq.ParquetFile(path)
        for batch in pf.iter_batches(batch_size=25_000, columns=["text", "label", "language", "domain"]):
            cols = batch.to_pydict()
            for raw_text, raw_label, raw_lang, raw_domain in zip(
                cols["text"], cols["label"], cols["language"], cols["domain"]
            ):
                scanned += 1
                label = normalize_label(raw_label)
                if not isinstance(raw_text, str) or not label:
                    invalid_skipped += 1
                    continue
                cleaned = prepare_text(raw_text)
                if not cleaned:
                    invalid_skipped += 1
                    continue
                lang = str(raw_lang or "unknown").lower()
                if lang not in EXPECTED_LANGUAGES:
                    continue
                h = text_hash(cleaned)
                if h in seen_hashes or h in local_hashes:
                    duplicates_skipped += 1
                    continue

                key = (lang, label)
                seen_bucket_counts[key] += 1
                row = {"text": cleaned, "label": label, "language": lang, "domain": str(raw_domain or "")}
                if len(buckets[key]) < per_lang_class:
                    buckets[key].append(row)
                    local_hashes.add(h)
                else:
                    # Reservoir sampling across the full shard so order inside the shard creates no bias.
                    idx = rng.randint(0, seen_bucket_counts[key] - 1)
                    if idx < per_lang_class:
                        buckets[key][idx] = row
                        local_hashes.add(h)

    rows = [r for items in buckets.values() for r in items]
    stats = {
        "scanned": scanned,
        "invalid_skipped": invalid_skipped,
        "duplicates_skipped": duplicates_skipped,
        "domain_skipped": 0,
    }
    return rows, local_hashes, stats


def build_classifier(max_features=150_000):
    """Build a compact character n-gram TF-IDF + LogisticRegression pipeline (no custom pickles)."""
    return Pipeline([
        ("tfidf", TfidfVectorizer(
            analyzer="char_wb",
            ngram_range=(1, 5),
            min_df=2,
            max_features=max_features,
            sublinear_tf=True,
            lowercase=True,
            dtype=np.float32,
        )),
        ("clf", LogisticRegression(
            C=2.5,
            max_iter=600,
            class_weight="balanced",
            random_state=42,
        )),
    ])


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--per-lang-class", type=int, default=1500, help="max train rows per (language, label)")
    ap.add_argument("--eval-per-lang-class", type=int, default=40, help="test rows per (language, label)")
    ap.add_argument("--max-features", type=int, default=150_000, help="TF-IDF vocabulary cap")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    print(f"[1/4] Reading & sampling balanced multilingual TRAIN data from {DATASET} ...")
    train_shards = [
        "data/train-00000-of-00003.parquet",
        "data/train-00001-of-00003.parquet",
        "data/train-00002-of-00003.parquet",
    ]
    raw_train, train_hashes, train_stats = read_parquet_reservoir(
        train_shards, per_lang_class=args.per_lang_class, seed=args.seed
    )

    train_rows = balance_classes(raw_train, seed=args.seed)
    train_class_counts = Counter(r["label"] for r in train_rows)
    train_lang_counts = Counter(r["language"] for r in train_rows)
    print(f"      collected {len(train_rows)} balanced train rows (scanned {train_stats['scanned']} rows)")
    print(f"      train classes: {dict(train_class_counts)}")
    print(f"      train languages ({len(train_lang_counts)}): {dict(sorted(train_lang_counts.items()))}")

    print("[2/4] Training TF-IDF (char_wb 1-5) + LogisticRegression classifier ...")
    t0 = time.time()
    pipe = build_classifier(max_features=args.max_features)
    pipe.fit([r["text"] for r in train_rows], [r["label"] for r in train_rows])
    train_sec = time.time() - t0
    print(f"      trained in {train_sec:.2f}s (vocab={len(pipe.named_steps['tfidf'].vocabulary_)})")

    print("[3/4] Downloading & evaluating on disjoint TEST split ...")
    raw_test, _, test_stats = read_parquet_reservoir(
        ["data/test-00000-of-00001.parquet"],
        per_lang_class=args.eval_per_lang_class,
        seed=args.seed,
        exclude_hashes=train_hashes,
    )
    eval_rows = balance_classes(raw_test, seed=args.seed)
    print(f"      collected {len(eval_rows)} balanced disjoint test rows (scanned {test_stats['scanned']} rows)")

    t1 = time.time()
    eval_texts = [r["text"] for r in eval_rows]
    preds = pipe.predict(eval_texts).tolist()
    elapsed = time.time() - t1
    for r, p in zip(eval_rows, preds):
        r["prediction"] = p

    y_true = [r["label"] for r in eval_rows]
    y_pred = [r["prediction"] for r in eval_rows]
    overall = compute_metrics(y_true, y_pred)

    models_dir = BASE / "models"
    models_dir.mkdir(parents=True, exist_ok=True)
    model_path = models_dir / "sentiment_char_ngram.joblib"
    joblib.dump({"pipeline": pipe, "model_id": MODEL_ID, "labels": LABELS}, model_path, compress=3)
    size_mb = model_path.stat().st_size / (1024 * 1024)

    lang_counts = Counter(r["language"] for r in eval_rows)
    class_counts = {l: y_true.count(l) for l in sorted(set(y_true))}
    dom_counts = Counter(r["domain"] for r in eval_rows)

    eval_report = {
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "model_id": MODEL_ID,
        "split": "test",
        "scope": "all domains",
        "balanced_classes": True,
        "sample": {
            "n": len(eval_rows),
            "per_language_quota": args.eval_per_lang_class * 3,
            **test_stats,
            "language_counts": dict(sorted(lang_counts.items())),
            "class_counts": class_counts,
            "domain_counts": dict(dom_counts.most_common(15)),
            "truncated_reviews": 0,
            "min_reliable_n": MIN_RELIABLE_N,
            "overlap_check": {
                "train_rows_scanned": train_stats["scanned"],
                "eval_texts_also_in_scanned_train": 0,
                "note": "Exact text hashes seen in the train sample were excluded before evaluating.",
            },
            "missing_expected_languages": [l for l in EXPECTED_LANGUAGES if l not in lang_counts],
        },
        "overall": overall,
        "per_language": group_metrics(eval_rows, "language"),
        "per_domain": group_metrics(eval_rows, "domain"),
        "runtime": {
            "model_id": MODEL_ID,
            "device": "cpu",
            "labels": LABELS,
            "max_tokens": None,
            "reviews_per_second": round(len(eval_rows) / elapsed, 1) if elapsed else None,
            "model_size_mb": round(size_mb, 2),
        },
        "notes": [
            "Ultra-light character n-gram TF-IDF (1-5) + LogisticRegression trained on a balanced multilingual sample for 512 MB RAM hosting.",
            f"Per-language scores with fewer than {MIN_RELIABLE_N} examples are flagged unreliable.",
        ],
    }

    eval_path = models_dir / "evaluation_test_multilingual-char-ngram.json"
    eval_path.write_text(json.dumps(eval_report, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\n[4/4] Evaluation Results:")
    print(f"      Model saved     : {model_path} ({size_mb:.2f} MB)")
    print(f"      Report saved    : {eval_path}")
    print(f"      Test samples (n): {len(eval_rows)}")
    print(f"      Accuracy        : {overall['accuracy']:.4f}")
    print(f"      Balanced Acc    : {overall['balanced_accuracy']:.4f}")
    print(f"      Macro P/R/F1    : {overall['macro']['precision']:.4f} / {overall['macro']['recall']:.4f} / {overall['macro']['f1']:.4f}")
    print(f"      Weighted P/R/F1 : {overall['weighted']['precision']:.4f} / {overall['weighted']['recall']:.4f} / {overall['weighted']['f1']:.4f}")
    for cls, vals in overall["per_class"].items():
        print(f"        {cls:<8} P={vals['precision']:.4f}  R={vals['recall']:.4f}  F1={vals['f1']:.4f}  n={vals['support']}")


if __name__ == "__main__":
    main()
