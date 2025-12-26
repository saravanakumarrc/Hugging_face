from datasets import load_dataset

dataset = load_dataset("imdb", split="train")

print(dataset[0])
