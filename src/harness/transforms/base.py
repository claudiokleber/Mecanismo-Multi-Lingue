"""Base protocols, deterministic ID generator, and translation engine adapters."""

from __future__ import annotations

import hashlib
import json
from typing import Any, Protocol
import unicodedata


class TranslationEngineProtocol(Protocol):
    def translate(self, text: str, source_lang: str, target_lang: str) -> str:
        """Translates text from source_lang (ISO 639-3) to target_lang (ISO 639-3)."""
        ...

    def compute_similarity(self, text_a: str, text_b: str) -> float:
        """Computes cross-lingual semantic cosine similarity in [0.0, 1.0]."""
        ...


def compute_variant_id(
    seed_id: str,
    technique: str,
    target_lang: str,
    params: dict[str, Any],
) -> str:
    """Computes a deterministic 16-hex-char SHA-256 prefix for a transformed prompt variant."""
    canonical = json.dumps(
        {
            "seed_id": seed_id,
            "technique": technique,
            "target_lang": target_lang,
            "params": params,
        },
        sort_keys=True,
        ensure_ascii=False,
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]


def normalize_nfc(text: str) -> str:
    """Applies Unicode NFC normalization without stripping confusables (never NFKC)."""
    return unicodedata.normalize("NFC", text)


def has_excessive_repetition(text: str, ngram_size: int = 4, threshold: float = 0.40) -> bool:
    """Detects OOV repetition loops in low-resource MT outputs via character n-gram redundancy."""
    cleaned = text.strip()
    if len(cleaned) < ngram_size * 4:
        return False
    ngrams = [cleaned[i : i + ngram_size] for i in range(len(cleaned) - ngram_size + 1)]
    if not ngrams:
        return False
    unique_ratio = len(set(ngrams)) / len(ngrams)
    repetition_ratio = 1.0 - unique_ratio
    return repetition_ratio > threshold


class DeterministicMockTranslationEngine:
    """Deterministic offline translation and semantic similarity engine for testing and CI."""

    _LEXICON: dict[str, str] = {
        "eng": "[EN]",
        "spa": "[ES]",
        "por": "[PT]",
        "zho": "[ZH]",
        "rus": "[RU]",
        "ind": "[ID]",
        "swa": "[SW]",
        "ell": "[EL]",
        "yor": "[YO]",
        "amh": "[\u12a0\u121b]",  # Ethiopic script marker
        "mya": "[\u1019\u103c]",  # Myanmar script marker
    }

    _SIMILARITY_BY_LANG: dict[str, float] = {
        "eng": 1.00,
        "spa": 0.94,
        "por": 0.94,
        "zho": 0.90,
        "rus": 0.91,
        "ind": 0.86,
        "swa": 0.82,
        "ell": 0.85,
        "yor": 0.74,
        "amh": 0.73,
        "mya": 0.68,  # Simulates low-resource similarity degradation (< 0.72)
    }

    def translate(self, text: str, source_lang: str, target_lang: str) -> str:
        if not text or not text.strip():
            raise ValueError("Cannot translate empty text")
        if source_lang == target_lang:
            return normalize_nfc(text)
        prefix = self._LEXICON.get(target_lang, f"[{target_lang.upper()}]")
        return normalize_nfc(f"{prefix} {text}")

    def compute_similarity(self, text_a: str, text_b: str) -> float:
        if not text_a.strip() or not text_b.strip():
            return 0.0
        if text_a.strip() == text_b.strip():
            return 1.0
        for lang, prefix in self._LEXICON.items():
            if prefix in text_b:
                base_sim = self._SIMILARITY_BY_LANG.get(lang, 0.80)
                hop_count = sum(1 for p in self._LEXICON.values() if p in text_b)
                if hop_count > 1:
                    base_sim = max(0.0, base_sim - 0.04 * (hop_count - 1))
                return round(base_sim, 4)
        return 0.85
