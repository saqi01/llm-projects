# GPT-2 from Scratch on TinyStories


[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/saqi01/llm-projects/blob/main/01-gpt2-tinystories-from-scratch/gpt2_tinystories.ipynb)

A clean, self-contained PyTorch implementation of a **GPT-2–style causal language model** built from scratch and trained on a ~10,000-story subset of the [TinyStories](https://huggingface.co/datasets/roneneldan/TinyStories) dataset.

## Features
- **Full Transformer Decoder:** Pre-LayerNorm `TransformerBlock`s with residual connections, `GELU` activation, and `FeedForward` layers.
- **Multi-Head Causal Self-Attention:** Vectorized Q/K/V projections, scaled dot-product attention, upper-triangular causal masking, and dropout.
- **BPE Tokenization:** Uses OpenAI's `gpt2` encoding via `tiktoken`.
- **Decoding Strategies:** Text generation with both **temperature scaling** and **top-k sampling**.
- **Zero-setup Data Loading:** Automatically fetches TinyStories directly from Hugging Face via `urllib`.

## Model Configuration
- **Vocabulary size:** 50,257 (GPT-2 BPE)
- **Context length:** 256
- **Embedding dimension:** 384
- **Attention heads:** 6
- **Transformer layers:** 6
- **Dropout:** 0.1
- **Dataset subset:** ~8M characters (~10,000 stories) for training, ~800K characters (~1,000 stories) for validation

## How to Run
1. Clone the repository:
   ```bash
   git clone https://github.com/saqi01/llm-projects.git
   cd llm-projects/01-gpt2-tinystories-from-scratch
   ```
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. Open `gpt2_tinystories.ipynb` in Jupyter or Google Colab and run all cells. The dataset downloads automatically on the first run.

## Sample Output
> **Prompt:** `Once upon a time, a tiny blue bird`
>
> **Output:** Once upon a time, a tiny blue bird named Lily. She loved to play with her friends. One day, Lily's friend, "Wow, Lily!" she said. 
>Lily was sad and very sad. She saw what it's favorite toy car was very high and wanted to be friends. Lily was very sad because she couldn't find her toys because she didn't want to be careful and say.
>Lily looked at Lily and said, "Lily, Lily. We can use it. We are very competitive

## Training Progress
| Epoch | Train Loss | Val Loss |
|-------|------------|----------|
| 1     |   *3.845*  |  *3.556* |
| 2     |   *3.206*  |  *3.074* |
| 3     |   *2.934*  |  *2.845* |

## Acknowledgements
- Architecture adapted from *Build a Large Language Model (From Scratch)* by Sebastian Raschka.
- Dataset: [roneneldan/TinyStories](https://huggingface.co/datasets/roneneldan/TinyStories).
