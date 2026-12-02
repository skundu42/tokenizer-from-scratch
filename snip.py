import regex as re
from collections import Counter

# GPT-2 style pre-split (simplified)
SPLIT = re.compile(r" ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+")


def count_pairs(words):
    pairs = Counter()
    for word, freq in words.items():
        for pair in zip(word, word[1:]):
            pairs[pair] += freq
    return pairs


def merge(word, pair, new_id):
    out, i = [], 0
    while i < len(word):
        if word[i:i + 2] == pair:
            out.append(new_id)
            i += 2
        else:
            out.append(word[i])
            i += 1
    return tuple(out)


def train(text, vocab_size):
    chunks = Counter(SPLIT.findall(text))
    words = {tuple(c.encode("utf-8")): n for c, n in chunks.items()}
    merges = {}
    for new_id in range(256, vocab_size):
        pairs = count_pairs(words)
        best = max(pairs, key=pairs.get)
        merges[best] = new_id
        words = {merge(w, best, new_id): n for w, n in words.items()}
    return merges


def encode(text, merges):
    ids = []
    for chunk in SPLIT.findall(text):
        word = tuple(chunk.encode("utf-8"))
        while len(word) > 1:
            pair = min(zip(word, word[1:]), key=lambda p: merges.get(p, 1e9))
            if pair not in merges:
                break
            word = merge(word, pair, merges[pair])
        ids.extend(word)
    return ids


def decode(ids, merges):
    vocab = {i: bytes([i]) for i in range(256)}
    for (a, b), i in merges.items():
        vocab[i] = vocab[a] + vocab[b]
    return b"".join(vocab[i] for i in ids).decode("utf-8", errors="replace")
