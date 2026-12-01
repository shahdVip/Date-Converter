# Sequence-to-sequence date converter

Demo project for the report "Sequence-to-Sequence Models and Attention".
It converts a date such as `25 November 2026` into `2026-11-25` with a GRU encoder-decoder,
once without attention and once with dot-product attention, and shows the calculations in a GUI.

## Run

    pip install -r requirements.txt
    streamlit run app.py

The trained models are already in `checkpoints/`, so the app opens immediately.
To train again (about 35 seconds on a CPU, same seed, same numbers as the report):

    python train.py

## What the GUI shows

| Tab | Content | Report section |
|---|---|---|
| Overview | The encoder-decoder diagram filling in step by step (slider or Play), with or without attention arcs. | 3.1, 3.2 |
| Gradient problem | Vanishing and exploding gradients measured with real autograd on a plain RNN and an LSTM, and the effect of gradient clipping. | 2 |
| Convert a date | Type any date from 1990 to 2030. Both models answer, and the attention heatmap is drawn. | 3.1, 5 |
| Step-by-step calculations | Encoder hidden states h1 to h4 and the context vector, the probability and loss at every decoder step (teacher forcing or inference), and the scores, softmax weights and context vector of attention for any output token. | 3.2, 3.3, 5 |
| Greedy vs beam search | Beam search with k from 1 to 4, with the cumulative probability of the kept candidates. | 3.4 |
| Training and results | Loss curves of both models, loss at steps 1, 100, 500 and 1500, and accuracy on 400 unseen dates. | Implementation |

## Files

- `diagram.py`: the step-by-step encoder-decoder diagram.
- `gradients.py`: the vanishing and exploding gradient measurements.
- `core.py`: data, the two models, training, evaluation, beam search and the helpers behind the GUI.
- `train.py`: trains both models and saves them in `checkpoints/`.
- `app.py`: the Streamlit GUI.
- `checkpoints/`: trained weights and the loss history (`history.json`).

## Setup used for the results

Embedding size 32, hidden size 64, 1,500 steps, batch of 64 dates, Adam (learning rate 0.003),
teacher forcing in training, gradient clipping at 5.0. Training uses every date from 1990 to 2030
except 400 held out for testing, which include 25 November 2026.
