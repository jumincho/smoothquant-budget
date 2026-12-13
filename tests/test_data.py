"""Window recipes for WikiText-2 and C4, with a tiny stand-in tokenizer."""

from __future__ import annotations

import gzip
import hashlib
import json
import struct
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import pytest

from sqbudget.data import (
    Window,
    c4_documents,
    c4_file,
    c4_windows,
    fingerprint,
    hostname,
    read_c4,
    text_hash,
    wikitext_calibration,
    wikitext_documents,
    wikitext_test,
)


def tokenizer(text: str, **options: Any) -> Mapping[str, list[int]]:
    """One token per character, so lengths are easy to reason about."""
    assert options["add_special_tokens"] is False
    return {"input_ids": [ord(c) % 97 for c in text]}


def article(title: str, words: int) -> list[str]:
    body = " ".join(f"{title.lower()}{i}" for i in range(words))
    return [f" = {title} = ", "", " = = Part = = ", body, ""]


def test_wikitext_documents_split_on_top_level_titles() -> None:
    rows = [*article("Alpha", 3), *article("Beta", 2), *article("Alpha", 3)]
    documents = wikitext_documents(rows)
    assert len(documents) == 2  # the repeated article is dropped
    key, text = documents[0]
    assert text == "= Alpha =\n= = Part = =\nalpha0 alpha1 alpha2"
    assert key == hashlib.sha256(text.encode()).hexdigest()


def corpus(prefix: str, count: int) -> list[tuple[str, str]]:
    return wikitext_documents([row for i in range(count) for row in article(f"{prefix}{i}", 40)])


def test_wikitext_calibration_is_reproducible() -> None:
    train, validation = corpus("T", 30), corpus("V", 5)
    data = wikitext_calibration(
        train, validation, tokenizer, 42, length=32, scale=12, fit=3, guard=4, dev=5
    )
    again = wikitext_calibration(
        train, validation, tokenizer, 42, length=32, scale=12, fit=3, guard=4, dev=5
    )
    assert data == again
    assert data.fit == data.scale[:3]
    assert [w.id for w in data.dev] == [f"validation:{i}" for i in range(5)]
    assert all(w.id.startswith("train-scale:") for w in data.scale)
    assert all(w.id.startswith("train-guard:") for w in data.guard)
    assert all(len(w.tokens) == 32 for w in [*data.scale, *data.guard, *data.dev])
    other = wikitext_calibration(
        train, validation, tokenizer, 43, length=32, scale=12, fit=3, guard=4, dev=5
    )
    assert other.scale != data.scale
    assert other.dev == data.dev


def test_wikitext_calibration_needs_enough_text() -> None:
    with pytest.raises(ValueError, match="not enough text"):
        wikitext_calibration(corpus("T", 5), corpus("V", 1), tokenizer, 0, length=32, dev=500)


def test_wikitext_test_keeps_complete_windows_in_order() -> None:
    windows = wikitext_test(corpus("X", 3), tokenizer, length=50)
    assert [w.id for w in windows] == [f"test:{i}" for i in range(len(windows))]
    assert all(len(w.tokens) == 50 for w in windows)


def test_hostname() -> None:
    assert hostname("https://www.Example.org/a") == "example.org"
    assert hostname("not a url") == ""


def rows() -> list[dict[str, str]]:
    long = "word " * 40
    return [
        {"text": long + "one", "url": "https://a.example/1"},
        {"text": long + "two", "url": "https://en.wikipedia.org/wiki/X"},
        {"text": "  " + long + "one ", "url": "https://b.example/2"},  # same text, other spacing
        {"text": "", "url": "https://c.example/3"},
        {"text": long + "three", "url": "nohost"},
        {"text": long + "four", "url": "https://d.example/4"},
    ]


def test_c4_documents_filter_and_sort() -> None:
    documents = c4_documents(rows())
    texts = [text for _, text in documents]
    assert sorted(texts) == sorted([("word " * 40 + "one"), ("word " * 40 + "four")])
    assert [key for key, _ in documents] == sorted(key for key, _ in documents)
    excluded = c4_documents(rows(), exclude=[text_hash("word " * 40 + "four")])
    assert len(excluded) == 1


def test_c4_windows_are_complete_and_named_by_document() -> None:
    documents = c4_documents(rows())
    windows = c4_windows(documents, tokenizer, length=64, count=4)
    assert len(windows) == 4
    assert all(len(w.tokens) == 64 for w in windows)
    key = documents[0][0]
    assert windows[0].id == f"c4-en-val:{key}:0"
    assert windows[1].id == f"c4-en-val:{key}:64"
    with pytest.raises(ValueError, match="only"):
        c4_windows(documents, tokenizer, length=64, count=100)


def test_c4_shards_count_from_one() -> None:
    assert c4_file(1) == "en/c4-validation.00000-of-00008.json.gz"
    assert c4_file(8) == "en/c4-validation.00007-of-00008.json.gz"
    for shard in (0, 9):
        with pytest.raises(ValueError, match="1 to 8"):
            c4_file(shard)


def test_read_c4_from_a_local_file(tmp_path: Path) -> None:
    path = tmp_path / "shard.json.gz"
    with gzip.open(path, "wt", encoding="utf-8") as handle:
        for row in rows():
            handle.write(json.dumps(row) + "\n")
    assert list(read_c4(3, rows=2, path=path)) == rows()[:2]


def test_fingerprint_hashes_tokens_and_ids() -> None:
    windows = [Window("test:0", (1, 2, 3)), Window("test:1", (4, 5, 6))]
    result = fingerprint(windows)
    tokens = hashlib.sha256(struct.pack("<6q", 1, 2, 3, 4, 5, 6)).hexdigest()
    ids = hashlib.sha256(b'["test:0","test:1"]').hexdigest()
    assert result == {
        "window_count": 2,
        "input_token_count": 6,
        "valid_target_count": 4,
        "token_sha256": tokens,
        "window_index_sha256": ids,
    }
