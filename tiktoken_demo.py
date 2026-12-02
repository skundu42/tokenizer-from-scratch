import tiktoken

enc = tiktoken.get_encoding("o200k_base")
ids = enc.encode("Hello world")
print(ids)             # [13225, 2375]
print(enc.decode(ids))  # Hello world
print(len(ids))        # 2
