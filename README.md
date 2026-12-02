# Tokenizer From Scratch

Companion code for the Forward Pass video **How LLM Tokenizers Work, and How to Build One From Scratch**.

It contains **Snip**, a byte-level BPE (byte pair encoding) tokenizer in 46 lines of plain Python, plus the short
scripts used in the video to look at real LLM tokenizers (OpenAI's tiktoken and Qwen3.8's tokenizer on Hugging Face).

## Files

| file | what it does |
| --- | --- |
| `snip.py` | the tokenizer: a GPT-2 style split rule plus `count_pairs`, `merge`, `train`, `encode` and `decode` |
| `train.py` | downloads Tiny Shakespeare, trains Snip, prints the learned merges, compression and a few test sentences |
| `tiktoken_demo.py` | encode and decode with GPT-4o's tokenizer (`o200k_base`) |
| `qwen_demo.py` | Hugging Face `AutoTokenizer` with Qwen3.8: input IDs, attention mask, the `Ġ` space marker, the chat template |
| `compare_languages.py` | the same sentence in five languages, counted with GPT-4's and GPT-4o's tokenizers |

## Quick start

```bash
pip install -r requirements.txt
python train.py              # vocab 1,000 = 256 bytes + 744 merges
python tiktoken_demo.py
python qwen_demo.py          # downloads only the tokenizer files, not the model
python compare_languages.py
```

`snip.py` itself needs only the `regex` package. `train.py` uses `tiktoken` for an optional comparison with GPT-4o.

## Using Snip

```python
import snip

text = open("input.txt").read()
merges = snip.train(text, vocab_size=1000)

ids = snip.encode("To be, or not to be", merges)
print(ids)                       # [397, 305, 44, 521, 321, 288, 305]
print(snip.decode(ids, merges))  # To be, or not to be
```

## How it works

1. **Split** the text into chunks (a space plus letters, a space plus digits, a space plus punctuation, or whitespace),
   so merges never cross a word and its punctuation.
2. **Start from bytes.** Every chunk becomes its UTF-8 bytes, IDs 0 to 255, so no text is ever unknown.
3. **Train:** count every pair of neighbouring IDs (weighted by how often each chunk appears), merge the most common
   pair into a new ID (256, 257, ...), and repeat until the vocabulary is full. The ordered list of merges is the
   tokenizer.
4. **Encode** new text by replaying the merges in the order they were learned. **Decode** by expanding each ID back
   into its bytes.

## Results from the video (Tiny Shakespeare, 1,115,394 characters, vocab 1,000)

| | tokens | characters per token |
| --- | --- | --- |
| raw bytes | 1,115,394 | 1.00 |
| Snip (744 merges) | 459,285 | 2.43 |
| GPT-4o's tokenizer (`o200k_base`) | 297,606 | 3.75 |

- The first merge is a space followed by `t`. Later merges are whole words and names from the plays, such as
  ` thought`, ` house`, `ISABELLA` and ` Warwick`.
- `"To be, or not to be"` becomes 7 tokens, split exactly where GPT-4o splits it.
- `"Tokenizers are weird."` takes 10 tokens (GPT-4o: 5), because "token" is too rare in Shakespeare to earn a merge.
- Training takes roughly 15 to 30 seconds on a laptop CPU in pure Python.

## Data

Tiny Shakespeare from [karpathy/char-rnn](https://github.com/karpathy/char-rnn/tree/master/data/tinyshakespeare),
downloaded by `train.py` on first run.

## References

- Sennrich, Haddow and Birch, *Neural Machine Translation of Rare Words with Subword Units* (2015): https://arxiv.org/abs/1508.07909
- Radford et al., *Language Models are Unsupervised Multitask Learners* (GPT-2, byte-level BPE, 2019)
- tiktoken: https://github.com/openai/tiktoken
