from transformers import AutoTokenizer

tokenizer = AutoTokenizer.from_pretrained("gpt2")

tokens = tokenizer(
    "This is a long prompt...",
    truncation=True,
    max_length=20
)

print(len(tokens["input_ids"]))
print(tokens["input_ids"])