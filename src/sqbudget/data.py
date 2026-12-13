"""Evaluation and calibration windows from WikiText-2 and C4.

A window is a run of ``length`` token ids scored with teacher forcing, so it has
``length - 1`` targets. The recipes below follow the recorded runs:

- **WikiText-2 calibration.** Train-split articles are split 80/20 with a fixed seed into a
  scale pool and a guard pool. Calibration windows are drawn from the scale pool with the
  calibration seed, the first few of them double as the block-ranking windows, and the first
  windows of the validation split are the development set.
- **WikiText-2 test.** Every complete window of the test split, in order.
- **C4 holdouts.** The first 8192 rows of one English C4 validation shard, without Wikimedia
  sites, deduplicated and sorted by text hash. Each document is tokenized on its own and cut
  into complete windows, and the first ``count`` windows are kept.

Window ids carry their source, so :func:`sqbudget.stats.document_key` can group the windows of
one C4 document. :func:`fingerprint` hashes the tokens the same way the recorded runs did, which
lets anyone check that they rebuilt the same windows.

Only the readers that download data need extra packages (``huggingface_hub`` and ``pyarrow``,
installed with the ``model`` extra). The recipes themselves are plain Python.
"""

from __future__ import annotations

import gzip
import hashlib
import json
import random
import re
import struct
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from itertools import islice
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

WIKITEXT_ID = "Salesforce/wikitext"
WIKITEXT_CONFIG = "wikitext-2-raw-v1"
WIKITEXT_REVISION = "b08601e04326c79dfdd32d625aee71d232d685c3"
TRAIN_PARTITION_SEED = 48127

C4_ID = "allenai/c4"
C4_REVISION = "1588ec454efa1a09f29cd18ddd04fe05fc8653a2"
C4_ROWS = 8192
WIKI_DOMAINS = frozenset({
    "wikipedia.org", "wikimedia.org", "wiktionary.org", "wikibooks.org", "wikiquote.org",
    "wikisource.org", "wikivoyage.org", "wikinews.org", "wikiversity.org", "wikidata.org",
})  # fmt: skip

_TITLE = re.compile(r"^\s*=\s*([^=\n]+?)\s*=\s*$")

# A tokenizer is called like a Hugging Face tokenizer and returns a mapping with "input_ids".
Tokenizer = Callable[..., Mapping[str, Any]]


@dataclass(frozen=True)
class Window:
    """A window of token ids with an id that names its source."""

    id: str
    tokens: tuple[int, ...]


@dataclass(frozen=True)
class CalibrationData:
    """The calibration, block-ranking, guard and development windows of one seed."""

    scale: list[Window]
    fit: list[Window]
    guard: list[Window]
    dev: list[Window]


def encode(tokenizer: Tokenizer, text: str) -> list[int]:
    """Tokenize ``text`` without special tokens."""
    encoded = tokenizer(
        text,
        add_special_tokens=False,
        return_attention_mask=False,
        return_token_type_ids=False,
        verbose=False,
    )
    return list(encoded["input_ids"])


def text_hash(text: str) -> str:
    """SHA-256 of a text with its whitespace collapsed, the id of a C4 document."""
    return hashlib.sha256(" ".join(text.split()).encode()).hexdigest()


def fingerprint(windows: Sequence[Window]) -> dict[str, Any]:
    """Hash a list of windows the way the recorded runs did.

    ``token_sha256`` hashes every token as a little-endian 64-bit integer, window after window,
    and ``window_index_sha256`` hashes the JSON list of window ids.
    """
    tokens = hashlib.sha256()
    count = 0
    for window in windows:
        tokens.update(struct.pack(f"<{len(window.tokens)}q", *window.tokens))
        count += len(window.tokens)
    ids = json.dumps([w.id for w in windows], separators=(",", ":"), sort_keys=True)
    return {
        "window_count": len(windows),
        "input_token_count": count,
        "valid_target_count": count - len(windows),
        "token_sha256": tokens.hexdigest(),
        "window_index_sha256": hashlib.sha256(ids.encode()).hexdigest(),
    }


# WikiText-2 ----------------------------------------------------------------------------------


def wikitext_documents(rows: Iterable[str]) -> list[tuple[str, str]]:
    """Rebuild articles from WikiText rows.

    An article starts at a top-level ``= Title =`` row. Rows are stripped, empty rows dropped,
    rows joined with one newline, and an article whose exact text was seen before is skipped.
    Returns ``(sha256 of the text, text)`` pairs in reading order.
    """
    documents: list[tuple[str, str]] = []
    seen: set[str] = set()
    pending: list[str] = []

    def flush() -> None:
        if pending:
            value = "\n".join(pending)
            key = hashlib.sha256(value.encode()).hexdigest()
            if key not in seen:
                seen.add(key)
                documents.append((key, value))

    for row in rows:
        text = row.strip()
        if not text:
            continue
        if _TITLE.match(text):
            flush()
            pending = []
        pending.append(text)
    flush()
    return documents


def _stream(documents: Sequence[tuple[str, str]], tokenizer: Tokenizer) -> list[int]:
    return encode(tokenizer, "\n\n".join(text for _, text in documents))


def _cut(stream: Sequence[int], prefix: str, length: int, indices: Iterable[int]) -> list[Window]:
    return [Window(f"{prefix}:{i}", tuple(stream[i * length : (i + 1) * length])) for i in indices]


def wikitext_calibration(
    train: Sequence[tuple[str, str]],
    validation: Sequence[tuple[str, str]],
    tokenizer: Tokenizer,
    seed: int,
    *,
    length: int = 512,
    scale: int = 128,
    fit: int = 8,
    guard: int = 8,
    dev: int = 32,
) -> CalibrationData:
    """Draw the calibration windows of one seed from WikiText-2 articles.

    The train articles are shuffled with a fixed seed and the first fifth becomes the guard
    pool, so calibration and guard windows never share an article. ``scale`` and ``guard``
    window positions are then sampled with ``seed``, and ``fit`` is the first ``fit`` scale
    windows.
    """
    if length < 2 or not 0 <= fit <= scale or min(scale, dev) < 1 or guard < 0:
        raise ValueError("invalid window counts")
    keys = [key for key, _ in train]
    random.Random(TRAIN_PARTITION_SEED).shuffle(keys)
    guard_keys = set(keys[: len(keys) // 5])
    streams = {
        "scale": _stream([d for d in train if d[0] not in guard_keys], tokenizer),
        "guard": _stream([d for d in train if d[0] in guard_keys], tokenizer),
        "dev": _stream(validation, tokenizer),
    }
    for role, count in (("scale", scale), ("guard", guard), ("dev", dev)):
        if count > len(streams[role]) // length:
            raise ValueError(f"not enough text for {count} {role} windows")
    rng = random.Random(seed)
    scale_at = rng.sample(range(len(streams["scale"]) // length), scale)
    guard_at = rng.sample(range(len(streams["guard"]) // length), guard)
    scale_windows = _cut(streams["scale"], "train-scale", length, scale_at)
    return CalibrationData(
        scale=scale_windows,
        fit=scale_windows[:fit],
        guard=_cut(streams["guard"], "train-guard", length, guard_at),
        dev=_cut(streams["dev"], "validation", length, range(dev)),
    )


def wikitext_test(
    test: Sequence[tuple[str, str]], tokenizer: Tokenizer, *, length: int = 512
) -> list[Window]:
    """Every complete window of the WikiText-2 test split, in order."""
    stream = _stream(test, tokenizer)
    return _cut(stream, "test", length, range(len(stream) // length))


def read_wikitext(split: str, directory: Path | None = None) -> list[str]:
    """Read the rows of a WikiText-2 split from a local copy or the pinned Hub revision."""
    filename = f"{split}-00000-of-00001.parquet"
    if directory is not None:
        path = directory / filename
        if not path.is_file():
            path = directory / WIKITEXT_CONFIG / filename
    else:
        from huggingface_hub import hf_hub_download

        path = Path(
            hf_hub_download(
                WIKITEXT_ID,
                f"{WIKITEXT_CONFIG}/{filename}",
                repo_type="dataset",
                revision=WIKITEXT_REVISION,
            )
        )
    import pyarrow.parquet as pq

    rows: list[str] = pq.read_table(path, columns=["text"]).column("text").to_pylist()
    return rows


# C4 ------------------------------------------------------------------------------------------


def hostname(url: str) -> str:
    """Lower-cased host of a URL without a leading ``www.``."""
    try:
        name = (urlsplit(url).hostname or "").lower().rstrip(".")
    except ValueError:
        return ""
    return name.removeprefix("www.")


def c4_documents(
    rows: Iterable[Mapping[str, Any]], exclude: Iterable[str] = ()
) -> list[tuple[str, str]]:
    """Select documents from C4 rows (``text`` and ``url``).

    Drops empty texts, rows without a host, Wikimedia sites, texts whose hash is in
    ``exclude`` (for example the WikiText articles) and repeats. Returns ``(text hash, text)``
    pairs sorted by hash.
    """
    excluded = set(exclude)
    documents: dict[str, str] = {}
    for row in rows:
        text = str(row["text"]).strip()
        host = hostname(str(row["url"]))
        key = text_hash(text)
        wiki = any(host == d or host.endswith("." + d) for d in WIKI_DOMAINS)
        if text and host and not wiki and key not in excluded and key not in documents:
            documents[key] = text
    return sorted(documents.items())


def c4_windows(
    documents: Sequence[tuple[str, str]],
    tokenizer: Tokenizer,
    *,
    length: int = 512,
    count: int = 2048,
) -> list[Window]:
    """Cut documents into complete windows and keep the first ``count``.

    Documents shorter than one window are skipped. Window ids read
    ``c4-en-val:{document hash}:{first token offset}``.
    """
    windows: list[Window] = []
    for key, text in documents:
        ids = encode(tokenizer, text)
        for start in range(0, len(ids) - length + 1, length):
            windows.append(Window(f"c4-en-val:{key}:{start}", tuple(ids[start : start + length])))
            if len(windows) == count:
                return windows
    raise ValueError(f"the documents hold only {len(windows)} of {count} windows")


def c4_file(shard: int) -> str:
    """File name of English C4 validation shard ``shard`` of 8, counted from 1."""
    if not 1 <= shard <= 8:
        raise ValueError("C4 has eight English validation shards, counted from 1 to 8")
    return f"en/c4-validation.{shard - 1:05d}-of-00008.json.gz"


def read_c4(shard: int, rows: int = C4_ROWS, path: Path | None = None) -> Iterator[dict[str, Any]]:
    """Yield the first ``rows`` rows of English C4 validation shard ``shard`` (1 to 8)."""
    name = c4_file(shard)
    if path is None:
        from huggingface_hub import hf_hub_download

        path = Path(
            hf_hub_download(
                C4_ID,
                name,
                repo_type="dataset",
                revision=C4_REVISION,
            )
        )
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        for line in islice(handle, rows):
            row: dict[str, Any] = json.loads(line)
            yield row
