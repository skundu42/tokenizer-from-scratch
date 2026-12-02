from transformers import AutoTokenizer

tok = AutoTokenizer.from_pretrained("Qwen/Qwen3.8-27B")   # downloads only the tokenizer files
print(tok("Hello world"))
# {'input_ids': [9419, 1814], 'attention_mask': [1, 1]}
print(tok.tokenize("Hello world"))
# ['Hello', 'Ġworld']

msgs = [{"role": "user", "content": "Hi!"}]
print(repr(tok.apply_chat_template(msgs, add_generation_prompt=True,
                                   tokenize=False, enable_thinking=False)))
# '<|im_start|>user\nHi!<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n'
