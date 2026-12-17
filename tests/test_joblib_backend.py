"""Tests for JoblibBackend and select_backend (Render 512 MB RAM path)."""
from pathlib import Path

import joblib

from preprocessing import LABELS
from sentiment_engine import JoblibBackend, select_backend
from train_multilingual_lite import build_classifier


def test_joblib_backend_load_and_predict(tmp_path):
    texts = [
        "breathtaking sunset friendly guides loved it",
        "terrible dirty overcrowded rude staff awful",
        "visited the fort at 9 am small museum",
    ] * 4
    labels = ["Positive", "Negative", "Neutral"] * 4
    pipe = build_classifier(max_features=500).fit(texts, labels)
    model_path = tmp_path / "model.joblib"
    joblib.dump({"pipeline": pipe, "model_id": "local/test-ngram", "labels": LABELS}, model_path)

    backend = JoblibBackend(model_path)
    backend.load()
    res = backend.predict(["friendly sunset guides"])[0]
    assert res["label"] in LABELS
    assert abs(sum(res["probabilities"].values()) - 1.0) < 1e-5
    assert res["truncated"] is False
    assert backend.info()["model_id"] == "local/test-ngram"


def test_select_backend_honors_joblib_env(monkeypatch, tmp_path):
    model_path = tmp_path / "sentiment_char_ngram.joblib"
    monkeypatch.setenv("SENTIMENT_BACKEND", "joblib")
    monkeypatch.setenv("SENTIMENT_JOBLIB_PATH", str(model_path))
    b = select_backend(tmp_path)
    assert isinstance(b, JoblibBackend)
    assert b.model_path == Path(model_path)
