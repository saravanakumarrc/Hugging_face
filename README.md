# Hugging Face Learning Materials

This repository contains learning materials and code samples for getting started with the Hugging Face ecosystem, focusing on the `transformers` library for natural language processing tasks.

## Prerequisites

- Python 3.13 or higher
- uv package manager (recommended)

## Installation

### Step 0: Install Dependencies

```bash
uv add transformers datasets torch accelerate huggingface_hub
```

This command installs the core Hugging Face libraries:
- `transformers`: The main library for NLP models
- `datasets`: For loading and processing datasets
- `torch`: PyTorch, the underlying deep learning framework
- `accelerate`: For distributed training and inference
- `huggingface_hub`: For interacting with the Hugging Face Hub

## Code Samples

### 1. Tokenizer Sample (`tokenizer_sample.py`)

Demonstrates basic tokenization using GPT-2's tokenizer:

```python
from transformers import AutoTokenizer

tokenizer = AutoTokenizer.from_pretrained("gpt2")

tokens = tokenizer(
    "This is a long prompt...",
    truncation=True,
    max_length=20
)

print(len(tokens["input_ids"]))
```

**What it teaches:**
- Loading pre-trained tokenizers
- Tokenizing text with truncation
- Understanding token counts

### 2. Sentiment Analysis Classifier (`classifier_inference_sample.py`)

Shows how to use a pre-trained sentiment analysis model:

```python
from transformers import pipeline

classifier = pipeline(
    task="sentiment-analysis",
    model="distilbert-base-uncased-finetuned-sst-2-english"
)

result = classifier("I love Hugging Face")
print(result)
```

**What it teaches:**
- Using the `pipeline` API for easy inference
- Sentiment analysis with DistilBERT
- Interpreting classification results

### 3. LLM Inference Sample (`llm_inference_sample.py`)

Demonstrates text generation with GPT-2:

```python
from transformers import AutoTokenizer, AutoModelForCausalLM

tokenizer = AutoTokenizer.from_pretrained("gpt2")
model = AutoModelForCausalLM.from_pretrained("gpt2")

prompt = "Explain AI like I'm 5"

inputs = tokenizer(prompt, return_tensors="pt")
outputs = model.generate(
    **inputs,
    max_new_tokens=50,
    do_sample=True,
    temperature=0.7
)

print(tokenizer.decode(outputs[0], skip_special_tokens=True))
```

**What it teaches:**
- Loading pre-trained language models
- Text generation with sampling
- Controlling generation parameters (temperature, max tokens)
- Decoding generated tokens back to text

## Running the Samples

1. Ensure dependencies are installed (Step 0)
2. Run any of the sample files:

```bash
python tokenizer_sample.py
python classifier_inference_sample.py
python llm_inference_sample.py
```

## Next Steps

After exploring these samples, you can:

- Experiment with different models from the [Hugging Face Hub](https://huggingface.co/models)
- Learn about fine-tuning models on custom datasets
- Explore other tasks like translation, summarization, and question answering
- Dive into the `datasets` library for data loading and preprocessing

## Resources

- [Hugging Face Documentation](https://huggingface.co/docs)
- [Transformers Course](https://huggingface.co/learn/nlp-course)
- [Hugging Face Hub](https://huggingface.co/)