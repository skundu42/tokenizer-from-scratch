"""The same sentence in five languages, counted with GPT-4's and GPT-4o's tokenizers."""
import tiktoken

gpt4, gpt4o = tiktoken.get_encoding("cl100k_base"), tiktoken.get_encoding("o200k_base")
sentences = {
    "English": "The weather is nice today.",
    "Spanish": "Hoy hace buen tiempo.",
    "Japanese": "今日はいい天気です。",
    "Hindi": "आज मौसम अच्छा है।",
    "Telugu": "ఈ రోజు వాతావరణం బాగుంది.",
}
print(f"{'language':10} {'GPT-4':>6} {'GPT-4o':>7}")
for lang, s in sentences.items():
    print(f"{lang:10} {len(gpt4.encode(s)):6} {len(gpt4o.encode(s)):7}")
