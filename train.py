"""Train Snip on Tiny Shakespeare and look at what it learned.

    python train.py            # vocab 1,000 = 256 bytes + 744 merges (~25 s on a laptop CPU)
    python train.py 2000       # a bigger vocabulary
"""
import sys
import time
import urllib.request
from pathlib import Path

import snip

DATA = Path(__file__).with_name("input.txt")
URL = "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"

if not DATA.exists():
    print("downloading Tiny Shakespeare ...")
    urllib.request.urlretrieve(URL, DATA)
text = DATA.read_text(encoding="utf-8")
vocab_size = int(sys.argv[1]) if len(sys.argv) > 1 else 1000

t0 = time.time()
merges = snip.train(text, vocab_size)
print(f"trained {len(merges)} merges on {len(text):,} characters in {time.time() - t0:.1f} s")

vocab = {i: bytes([i]) for i in range(256)}
for (a, b), i in merges.items():
    vocab[i] = vocab[a] + vocab[b]
show = lambda i: repr(vocab[i].decode("utf-8", errors="replace"))
order = sorted(merges.values())
print("first merges:", " ".join(show(i) for i in order[:12]))
print("last merges: ", " ".join(show(i) for i in order[-12:]))

ids = snip.encode(text, merges)
print(f"{len(text):,} characters -> {len(ids):,} tokens ({len(text) / len(ids):.2f} characters per token)")
assert snip.decode(ids, merges) == text, "round trip failed"
print("decode(encode(text)) == text: True")

for s in ["To be, or not to be", "Tokenizers are weird.", "I love my cat 🐈"]:
    e = snip.encode(s, merges)
    print(f"{s!r}: {len(e)} tokens {[vocab[i].decode('utf-8', errors='replace') for i in e]} {e}")

try:
    import tiktoken
    o200k = tiktoken.get_encoding("o200k_base")
    n = len(o200k.encode(text))
    print(f"GPT-4o's tokenizer (o200k_base) on the same text: {n:,} tokens ({len(text) / n:.2f} characters per token)")
except ImportError:
    pass
