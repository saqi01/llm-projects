# GPT-2 from Scratch with Pretrained Weights

The GPT-2 architecture implemented in PyTorch and loaded with OpenAI’s pretrained `gpt2` weights (via Hugging Face). The model is not trained in this project.

## What’s inside
- `tiktoken` BPE tokenization and a sliding-window dataset
- Multi-head causal self-attention, LayerNorm, GELU, feed-forward and transformer blocks
- Weight loading, including splitting and transposing Hugging Face’s `Conv1D` weights
- Text generation: greedy, temperature and top-k
- Experiments with generation settings and model size
- Checkpoint saving and reloading

## Step-by-step walkthrough
1. **Setup:** installs `tiktoken` and `transformers` only if missing, imports the libraries, picks GPU or CPU and sets a random seed.
2. **Tokenization and data pipeline:** text is split into BPE token IDs (vocabulary of 50,257). A sliding window makes input and target pairs, where the target is the input shifted by one token.
3. **Architecture:**
   - Token and position embeddings turn IDs into vectors that carry meaning and order.
   - Causal self-attention lets each token look only at itself and earlier tokens.
   - The feed-forward network, with GELU, processes each position separately.
   - LayerNorm and residual (shortcut) connections keep deep networks stable.
   - The output head shares its weights with the token embedding (weight tying).
4. **Loading pretrained weights:** Hugging Face stores query, key and value as one matrix, so it is split into three. `Conv1D` weights are transposed to match `nn.Linear`, and every shape is checked before copying.
5. **Verification:** the same prompt goes through this model and Hugging Face’s, and their output scores (logits) must differ by less than 0.01.
6. **Text generation:** the model predicts one token at a time and appends it. Greedy picks the most likely token, temperature controls randomness, top-k limits the choices, and generation stops at `<|endoftext|>`.
7. **Experiment A:** runs one prompt with four temperature and top-k settings to compare the output.
8. **Experiment B:** builds untrained variants to see how configuration changes affect parameter count and size.
9. **Checkpointing:** saves the weights and config, reloads them and checks that the outputs match.

## Verification
| Check | Result |
|---|---|
| Unique parameters (with weight tying) | 124,439,808 |
| Max logit difference vs. Hugging Face (one test prompt) | 0.000061 |

## Sample output
Prompt: *“In the future, artificial intelligence will”*

| Setting | Start of the continuation |
|---|---|
| Greedy | “be able to do things like search for information about people…” |
| temp 0.7, top-k 25 | “enable you to build things that are really useful to you.” |
| temp 1.8, no top-k | “blend geographically separated environments protagonist…” |

Higher temperature without top-k quickly loses coherence.

## Model size comparison
The smaller variants are built untrained, to compare size only.

| Config | Parameters | FP32 size (MB) |
|---|---|---|
| Tiny | 16,087,808 | 61.4 |
| Mini | 44,899,840 | 171.3 |
| GPT-2 Small | 124,439,808 | 474.7 |

## How to run
**Kaggle:** upload the notebook, turn Internet on, optionally select a GPU, then click **Run All**.

**Locally:**
```bash
pip install -r requirements.txt jupyter
jupyter notebook gpt2_pretrained_weights.ipynb
```

## Credits
- Implementation follows *Build a Large Language Model (From Scratch)* by Sebastian Raschka ([code](https://github.com/rasbt/LLMs-from-scratch)).
- Pretrained GPT-2 weights by OpenAI, loaded through Hugging Face `transformers`.
