# Sequence-to-Sequence Date Converter

Demo project for the report **"Sequence-to-Sequence Models and Attention"**. It converts dates written in words into ISO format:

```
25 November 2026   →   2026-11-25
```

The task itself is easy. It was picked because it is small enough that every number inside the network can be shown and checked. The project trains two neural models on the same task: a plain GRU encoder-decoder and one with dot-product attention. A Streamlit app then shows how both models work inside: hidden states, context vectors, probabilities, losses, attention weights, beam search and training curves. It also has a separate demo of vanishing and exploding gradients, which is why gated RNNs and attention are needed in the first place.

## Run

    pip install -r requirements.txt
    streamlit run app.py

The trained models are already in `checkpoints/`, so the app opens immediately.
To train again (about 35 seconds on a CPU, same seed, same numbers as the report):

    python train.py

## The task as a sequence problem

Each date becomes two short token sequences:

| | Tokens | Length |
|---|---|---|
| **Source** (encoder input) | `25` · `November` · `2026` · `<eos>` | 4 |
| **Target** (decoder output) | `2026` · `-` · `11` · `-` · `25` · `<eos>` | 6 |

- **Source vocabulary (86 tokens):** `<pad>`, days 1–31, the 12 month names, years 1990–2030, `<eos>`.
- **Target vocabulary (75 tokens):** `<start>`, years 1990–2030, `-`, two-digit numbers `01`–`31`, `<eos>`.

Years are single tokens, not digits. Each output step therefore picks one whole word, which keeps the step-by-step tables short and easy to read.

**Data:** every calendar day from 1 Jan 1990 to 31 Dec 2030, which is 14,975 dates. With seed 0, 400 dates are held out for testing and the other **14,575** are used for training. The running example, 25 November 2026, is always in the test set, so the model never sees it during training.

## The models (`core.py`)

Both models use the same encoder. They differ only in the decoder.

**Encoder:** an embedding (32 dimensions) feeds a **GRU** (hidden size 64). It reads the 4 source tokens and produces the states h1…h4. The last state, h4, is the **context vector** *c*.

**1. Basic decoder** (Sutskever et al., 2014)
The decoder GRU starts from *c* and then works only from its own hidden state. At each step: embed the previous output token, update the GRU, and apply a linear layer that gives logits over the 75 target tokens. The whole input has to pass through one 64-number vector.
→ **47,659 parameters**

**2. Attention decoder** (Luong et al., 2015, dot-product)
At each step, after the GRU update gives the decoder state *s*:

1. **Scores:** the dot product of *s* with every encoder state, `score_i = h_i · s`
2. **Weights:** `α = softmax(scores)`, which sums to 1 over the 4 source tokens
3. **Context:** `c_t = Σ α_i · h_i`
4. **Combine:** `tanh(W [c_t ; s])` goes into the output layer

The decoder can look back at whichever input token it needs. For example, it can attend to `November` while it writes `11`.
→ **55,915 parameters**

A `Seq2Seq` wrapper runs the decoder loop for up to 6 steps. It supports teacher forcing, where the correct previous token is fed in, and free-running decoding, where the model's own prediction is fed in.

## Training

| Setting | Value |
|---|---|
| Steps | 1,500 |
| Batch size | 64 random dates |
| Optimizer | Adam, learning rate 0.003 |
| Loss | Cross-entropy per output token |
| Teacher forcing | ratio 1.0 during training |
| Gradient clipping | global norm 5.0 |
| Seed | 0 (fully reproducible) |
| Hardware | CPU only, about 35 s for both models |

**Results** (from `checkpoints/history.json`):

| Step | Basic loss | Attention loss |
|---|---|---|
| 100 | 1.2989 | 1.2347 |
| 500 | 0.0589 | **0.0091** |
| 1500 | 0.0028 | **0.0011** |
| **Exact-match accuracy (400 unseen dates)** | **100%** | **100%** |

Both models end up getting every test date right. The attention model learns much faster: at step 500 its loss is about 6× lower. That fits the report's argument. Attention removes the single-vector bottleneck even on short sequences, and the benefit grows as inputs get longer.

## The interactive app (`app.py`)

### Sidebar

- **Date input.** The parser accepts `25 November 2026`, `Nov 25, 2026`, `3 mar 1999`, `25/11/2026` (day first), and day, month and year in any order. It rejects dates that don't exist and years outside 1990–2030. A badge says whether the date was **in the training data** or **never seen in training**.
- **Experiment panel.** You can retrain both models live with your own settings:
  - training set size, from 20 dates up to all available dates (a fixed 400-date test set and 400-date validation set are always kept apart);
  - maximum training steps, from 100 to 3,000;
  - optional **early stopping** with adjustable patience: validation loss is checked every 25 steps, and both models stop when either one fails to improve by 1%.

  Both models train side by side on the same batches, so the comparison is fair. A button switches back to the report's models.

### Tabs

| Tab | What it shows | Report section |
|---|---|---|
| **Overview** | A diagram of the encoder-decoder that fills in step by step (slider or Play): encoder states h1–h4, the context vector, then decoder states s1–s6. With attention on, arcs from each encoder state to the current decoder step have thickness proportional to the attention weight. | 3.1, 3.2 |
| **Gradient problem** | Vanishing and exploding gradients measured with real autograd, not simulated. A plain tanh RNN has its recurrent matrix set to a scaled orthogonal matrix: scale < 1 makes gradients vanish, scale > 1 makes them explode. An LSTM with a larger forget-gate bias keeps them alive. Also shows the gradient norm before and after clipping. | 2 |
| **Convert a date** | Both models convert the chosen date with greedy decoding. The attention model's 6×4 attention heatmap shows which input token each output token used. | 3.1, 5 |
| **Calculations** | The numbers inside the models: the encoder states h1…h4 and context vector; at each decoder step the input token, target, probability of the target, its loss (−log p), the chosen token and the top 3 candidates, in teacher-forcing or inference mode; and for attention, the raw scores, softmax weights and resulting context vector for any output token. | 3.2, 3.3, 5 |
| **Beam search** | Beam search with k = 1 to 4, drawn as a tree, with the cumulative probability of each kept candidate at each step. k = 1 is greedy decoding. | 3.4 |
| **Training** | Training loss curves for both models, plus dashed validation curves for custom experiments; losses at steps 1, 100, 500 and 1500; steps needed to reach given loss levels; best validation loss; test and training accuracy; early-stopping details; a button to retrain the report models. | Implementation |

## Files

| File | Role |
|---|---|
| `core.py` | Everything except the GUI: vocabularies, tokenization, date parsing, data splits, the `Encoder`, `Decoder`, `AttentionDecoder` and `Seq2Seq` classes, training (`train_all`, `train_experiment`), evaluation (`exact_match`, `eval_loss`), and the inspection helpers `convert`, `trace` and `beam_search`. It has no GUI code, so it can be tested on its own. |
| `gradients.py` | The gradient experiments: `rnn_profile`, `lstm_profile`, `clipping_demo`, and `verdict`, which labels a profile as vanishing, exploding or stable. |
| `diagram.py` | The matplotlib drawing of the encoder-decoder diagram, including the attention arcs. |
| `app.py` | The Streamlit interface: sidebar, six tabs, heatmaps, beam tree, metric cards. |
| `train.py` | Command-line script that trains both models, prints losses and accuracy, and saves the checkpoints. |
| `checkpoints/` | `basic.pt`, `attention.pt` and `history.json` (settings, loss per step, accuracy, parameter counts). |
| `requirements.txt` | `torch` (CPU wheel), `streamlit`, `matplotlib`, `pandas`. |

## Design choices

- **Tiny on purpose.** With 4 input tokens, 6 output tokens and 64 hidden units, every vector and probability fits on screen, so the report's equations can be checked against real numbers.
- **Controlled comparison.** Both models use the same encoder, data, seed and hyperparameters, and in experiments the same batches. The only difference is attention.
- **Reproducible.** Fixed seeds and a deterministic split mean the GUI, the training script and the report all show the same figures.
- **Measured, not simulated.** Even the gradient demo uses real backpropagation through real RNN and LSTM layers.
