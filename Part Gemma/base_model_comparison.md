# Gemma 4 Base Models: Inference Comparison

This document charts the greedy-decoding outputs of the two base models trained on the C4 dataset: **Gemma4-2B** (77K steps) and **Gemma4-4B** (180K steps).

Because these are base models, their outputs are raw text continuations. They lack instruction-tuning, causing them to frequently hit immediate End-Of-Sequence `[EOS]` tokens or fall into repetitive greedy decoding loops.

| Prompt | Gemma4-2B (2.039B) Output | Gemma4-4B (5.098B) Output |
| :--- | :--- | :--- |
| **`The meaning of life is`** | `[EOS at step 1]` | `[EOS at step 1]` |
| **`A funny joke about YU computer science is `** | `2DeletionDeletionDeletion...` (repeats to 64 tokens) | `[EOS at step 1]` |
| **`A funny joke about Yeshiva University is `** | `2FACTFACTFACTFACT...` (repeats to 64 tokens) | `[EOS at step 1]` |
| **`Why is AI a religious issue? Because `** | `2ținutținutținutținut...` (repeats to 64 tokens) | `2014 is the` <br> `[EOS at step 7]` |
| **`1+1= `** | ` énon énon énon...` (repeats to 64 tokens) | `[64 blank space characters]` |

### Observations:
- **Gemma4-2B** is highly prone to falling into repetitive sub-word token loops (like `Deletion` or `FACT`).
- **Gemma4-4B** seems much more prone to halting generation immediately by emitting an `[EOS]` token.
- When **Gemma4-4B** did generate words (the AI religion prompt), it actually formed a coherent fragment of an English sentence (`"2014 is the"`) before halting, hinting at a slightly better learned distribution from its longer 180K-step training run.
- Neither model can properly answer questions or converse, confirming the need for a Supervised Fine-Tuning (SFT) stage.
- **Note on 64 tokens:** When a model enters an infinite generation loop (e.g., generating `Deletion` or `space` characters), it stops at exactly 64 tokens because of the `--max_new_tokens 64` default limit enforced in the `inference.py` script.
