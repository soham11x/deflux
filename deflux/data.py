"""Toy and text corpora for continuous language modelling experiments.

The synthetic tasks are intentionally small.  They isolate properties that matter
for the design choices discussed in the blog:

* ``brackets``: long-range nesting; a closing token is easy only after its opener.
* ``rhyme``: a global constraint between two distant positions.
* ``sentiment``: a reward that depends jointly on two positions.
* ``text``: character-level chunks from a text file (TinyShakespeare works well).
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, field
from pathlib import Path

import torch

from .config import DataConfig


# ---------------------------------------------------------------------------
# Vocabulary
# ---------------------------------------------------------------------------


class Vocab:
    """Simple token <-> id mapping."""

    def __init__(self, tokens: list[str], specials: tuple[str, ...] = ()):
        merged: list[str] = []
        seen: set[str] = set()
        for token in list(specials) + list(tokens):
            if token not in seen:
                merged.append(token)
                seen.add(token)
        self.itos = merged
        self.stoi = {token: i for i, token in enumerate(self.itos)}
        self.specials = list(specials)

    def __len__(self) -> int:
        return len(self.itos)

    def encode(self, sequence: list[str] | str) -> list[int]:
        return [self.stoi[token] for token in sequence]

    def decode(self, ids) -> list[str]:
        return [self.itos[int(i)] for i in ids]

    def to_tokens(self) -> list[str]:
        return list(self.itos)

    def __repr__(self) -> str:
        preview = self.itos[:8]
        return f"Vocab(size={len(self)}, tokens={preview}{'...' if len(self) > 8 else ''})"


@dataclass
class Corpus:
    """A fixed-length token corpus."""

    vocab: Vocab
    tokens: torch.Tensor  # [N, L], int64
    task: str
    metadata: dict = field(default_factory=dict)
    name: str = ""

    def __len__(self) -> int:
        return int(self.tokens.shape[0])

    def __getitem__(self, index: int) -> torch.Tensor:
        return self.tokens[index]

    def split(self, val_frac: float = 0.05, seed: int = 0) -> tuple["Corpus", "Corpus"]:
        n = len(self)
        if n < 2 or val_frac <= 0:
            return self, self
        generator = torch.Generator().manual_seed(seed)
        perm = torch.randperm(n, generator=generator)
        n_val = max(1, int(round(n * val_frac)))
        n_val = min(n_val, n - 1)
        val_idx = perm[:n_val]
        train_idx = perm[n_val:]
        train = Corpus(self.vocab, self.tokens[train_idx], self.task, dict(self.metadata), self.name)
        val = Corpus(self.vocab, self.tokens[val_idx], self.task, dict(self.metadata), self.name)
        return train, val


# ---------------------------------------------------------------------------
# Synthetic tasks
# ---------------------------------------------------------------------------

BRACKET_PAIRS: tuple[tuple[str, str], ...] = (("(", ")"), ("[", "]"), ("{", "}"))
BRACKET_TOKENS = [token for pair in BRACKET_PAIRS for token in pair]
CLOSE_TO_OPEN = {close: open_ for open_, close in BRACKET_PAIRS}
OPEN_TO_CLOSE = {open_: close for open_, close in BRACKET_PAIRS}


def _bracket_sequence(rng: random.Random, length: int) -> list[str]:
    if length % 2:
        raise ValueError("bracket sequences need an even length")
    tokens: list[str] = []
    stack: list[str] = []
    while len(tokens) < length:
        remaining = length - len(tokens)
        if not stack:
            open_, close = rng.choice(BRACKET_PAIRS)
            tokens.append(open_)
            stack.append(close)
        elif remaining <= len(stack):
            tokens.append(stack.pop())
        elif rng.random() < 0.55:
            open_, close = rng.choice(BRACKET_PAIRS)
            tokens.append(open_)
            stack.append(close)
        else:
            tokens.append(stack.pop())
    if stack:
        raise RuntimeError("internal bracket generator error")
    return tokens


def is_valid_brackets(tokens: list[str]) -> bool:
    stack: list[str] = []
    for token in tokens:
        if token in OPEN_TO_CLOSE:
            stack.append(token)
        elif token in CLOSE_TO_OPEN:
            if not stack or stack.pop() != CLOSE_TO_OPEN[token]:
                return False
        else:
            return False
    return not stack


def make_brackets(seq_len: int, n_samples: int, seed: int) -> Corpus:
    rng = random.Random(seed)
    if seq_len % 2:
        raise ValueError("seq_len must be even for the bracket task")
    vocab = Vocab(BRACKET_TOKENS)
    rows = []
    for _ in range(n_samples):
        text = _bracket_sequence(rng, seq_len)
        rows.append(vocab.encode(text))
    tokens = torch.tensor(rows, dtype=torch.long)
    return Corpus(
        vocab=vocab,
        tokens=tokens,
        task="brackets",
        metadata={"task": "brackets"},
        name="brackets",
    )


# Rhyme families.  Every word is unique so the family mapping is unambiguous.
RHYME_FAMILIES: dict[str, list[str]] = {
    "ight": ["light", "night", "bright", "flight", "sight", "tight"],
    "ake": ["make", "take", "lake", "cake", "wake", "brake"],
    "ove": ["love", "dove", "glove", "above", "shove", "cove"],
    "ay": ["day", "play", "stay", "gray", "way", "clay"],
}
RHYME_WORDS = [word for words in RHYME_FAMILIES.values() for word in words]
RHYME_SEP = "<sep>"


def make_rhyme(seq_len: int, n_samples: int, seed: int) -> Corpus:
    # Layout: w0 w1 r0 <sep> w2 w3 r1
    if seq_len != 7:
        raise ValueError("the rhyme task uses seq_len=7")
    rng = random.Random(seed)
    vocab = Vocab(RHYME_WORDS + [RHYME_SEP])
    family_of: dict[str, int] = {}
    for family_id, (_, words) in enumerate(RHYME_FAMILIES.items()):
        for word in words:
            family_of[word] = family_id

    rows = []
    for _ in range(n_samples):
        family = rng.choice(list(RHYME_FAMILIES))
        rhyme0 = rng.choice(RHYME_FAMILIES[family])
        rhyme1 = rng.choice(RHYME_FAMILIES[family])
        words = [rng.choice(RHYME_WORDS) for _ in range(4)]
        text = [words[0], words[1], rhyme0, RHYME_SEP, words[2], words[3], rhyme1]
        rows.append(vocab.encode(text))
    tokens = torch.tensor(rows, dtype=torch.long)
    return Corpus(
        vocab=vocab,
        tokens=tokens,
        task="rhyme",
        metadata={
            "task": "rhyme",
            "family_of": family_of,
            "rhyme_positions": [2, 6],
            "sep": RHYME_SEP,
        },
        name="rhyme",
    )


POS_WORDS = ["good", "great", "happy", "kind", "smart", "brave", "calm", "bright"]
NEG_WORDS = ["bad", "awful", "sad", "cruel", "dumb", "scared", "angry", "dull"]
SENTIMENT_WORDS = POS_WORDS + NEG_WORDS


def make_sentiment(seq_len: int, n_samples: int, seed: int) -> Corpus:
    # Two-word phrases.  The default reward is XOR, so neither word alone
    # predicts the reward: the pair must be considered jointly.
    if seq_len != 2:
        raise ValueError("the sentiment task uses seq_len=2")
    rng = random.Random(seed)
    vocab = Vocab(SENTIMENT_WORDS)
    rows = []
    for _ in range(n_samples):
        text = [rng.choice(SENTIMENT_WORDS), rng.choice(SENTIMENT_WORDS)]
        rows.append(vocab.encode(text))
    tokens = torch.tensor(rows, dtype=torch.long)
    pos_ids = [vocab.stoi[w] for w in POS_WORDS]
    neg_ids = [vocab.stoi[w] for w in NEG_WORDS]
    return Corpus(
        vocab=vocab,
        tokens=tokens,
        task="sentiment",
        metadata={
            "task": "sentiment",
            "pos_ids": pos_ids,
            "neg_ids": neg_ids,
            "rule": "xor",
        },
        name="sentiment",
    )


# ---------------------------------------------------------------------------
# Character-level text
# ---------------------------------------------------------------------------

TOY_TEXT = """
The quick brown fox jumps over the lazy dog. A continuous flow does not need a
discrete token at every step. It can revise a whole sequence in parallel, moving
from noise toward a clean sentence. The model predicts a distribution over the
next clean token, then takes its expectation in embedding space. Language has
structure at many scales: brackets nest, rhymes couple, and a final answer
depends on the reasoning that came before it.
""".strip()


def make_text(seq_len: int, n_samples: int, seed: int, path: str | None) -> Corpus:
    if path:
        text = Path(path).read_text(encoding="utf-8")
    else:
        text = TOY_TEXT
    text = " ".join(text.split())
    if len(text) < seq_len:
        repeats = math.ceil(seq_len / max(1, len(text)))
        text = text * repeats
    chars = sorted(set(text))
    vocab = Vocab(chars)
    encoded = vocab.encode(list(text))
    max_start = len(encoded) - seq_len
    if max_start <= 0:
        raise ValueError("text is shorter than seq_len")
    rng = random.Random(seed)
    rows = []
    for _ in range(n_samples):
        start = rng.randint(0, max_start)
        rows.append(encoded[start : start + seq_len])
    tokens = torch.tensor(rows, dtype=torch.long)
    return Corpus(
        vocab=vocab,
        tokens=tokens,
        task="text",
        metadata={"task": "text", "path": path},
        name="text",
    )


# ---------------------------------------------------------------------------
# Public factory
# ---------------------------------------------------------------------------


def make_corpus(cfg: DataConfig) -> Corpus:
    name = cfg.name.lower()
    if name in {"bracket", "brackets", "dyck"}:
        return make_brackets(cfg.seq_len, cfg.n_samples, cfg.seed)
    if name in {"rhyme", "rhymes", "couplet", "couplets"}:
        return make_rhyme(cfg.seq_len, cfg.n_samples, cfg.seed)
    if name in {"sentiment", "sentiments"}:
        return make_sentiment(cfg.seq_len, cfg.n_samples, cfg.seed)
    if name in {"text", "chars", "char"}:
        return make_text(cfg.seq_len, cfg.n_samples, cfg.seed, cfg.path)
    raise ValueError(f"unknown corpus: {cfg.name!r}")


def task_metric(tokens: torch.Tensor, corpus: Corpus) -> dict[str, float]:
    """Task-specific coherence / validity metrics."""

    task = corpus.task
    vocab = corpus.vocab
    rows = [[vocab.itos[int(i)] for i in row] for row in tokens.tolist()]
    if task == "brackets":
        valid = sum(is_valid_brackets(row) for row in rows) / max(1, len(rows))
        return {"valid_bracket_rate": valid}
    if task == "rhyme":
        family_of = corpus.metadata["family_of"]
        a, b = corpus.metadata["rhyme_positions"]
        valid = sum(
            row[a] in family_of
            and row[b] in family_of
            and family_of[row[a]] == family_of[row[b]]
            for row in rows
        ) / max(1, len(rows))
        return {"rhyme_match_rate": valid}
    if task == "sentiment":
        pos = set(corpus.metadata["pos_ids"])
        neg = set(corpus.metadata["neg_ids"])
        rule = corpus.metadata.get("rule", "xor")
        scores = []
        for row in tokens.tolist():
            labels = [1 if i in pos else 0 if i in neg else -1 for i in row]
            if rule == "xor":
                scores.append(float(sum(labels) == 1))
            elif rule == "and":
                scores.append(float(all(x == 1 for x in labels)))
            elif rule == "or":
                scores.append(float(any(x == 1 for x in labels)))
            else:
                scores.append(0.0)
        return {"positive_rate": sum(scores) / max(1, len(scores))}
    return {}
