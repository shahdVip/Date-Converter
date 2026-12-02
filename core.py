"""
Date conversion with a sequence-to-sequence model: "25 November 2026" -> "2026-11-25".

Two models share the same encoder and differ only in the decoder:
  * "basic"     : the decoder only receives the context vector (Sutskever et al., 2014)
  * "attention" : the decoder also looks at every encoder state (Luong et al., 2015, dot-product)

This file holds the data, the models, training, evaluation and the helpers the GUI uses to
show the calculations (trace, beam search). It has no GUI code, so it can be tested alone.
"""
import datetime
import json
import math
import os
import random
import re

import torch
import torch.nn as nn
import torch.nn.functional as F

device = torch.device("cpu")          # the models are tiny, a GPU gives no benefit

HERE = os.path.dirname(os.path.abspath(__file__))
CHECKPOINTS = os.path.join(HERE, "checkpoints")

# ===========================================================================
# 1. Vocabulary and data
# ===========================================================================
MONTHS = ["January", "February", "March", "April", "May", "June", "July",
          "August", "September", "October", "November", "December"]
FIRST_YEAR, LAST_YEAR = 1990, 2030
DEMO = datetime.date(2026, 11, 25)          # the report's running example (never used for training)
EMB_DIM, HID_DIM, MAX_LEN = 32, 64, 6
STEPS, BATCH, LR, CLIP = 1500, 64, 3e-3, 5.0

src_words = ["<pad>"] + [str(d) for d in range(1, 32)] + MONTHS + \
            [str(y) for y in range(FIRST_YEAR, LAST_YEAR + 1)] + ["<eos>"]
trg_words = ["<start>"] + [str(y) for y in range(FIRST_YEAR, LAST_YEAR + 1)] + ["-"] + \
            [f"{n:02d}" for n in range(1, 32)] + ["<eos>"]
stoi = {w: i for i, w in enumerate(src_words)}
ttoi = {w: i for i, w in enumerate(trg_words)}
titos = {i: w for w, i in ttoi.items()}
EOS_ID = ttoi["<eos>"]


def src_tokens(date):
    return [str(date.day), MONTHS[date.month - 1], str(date.year), "<eos>"]


def trg_tokens(date):
    return [str(date.year), "-", f"{date.month:02d}", "-", f"{date.day:02d}", "<eos>"]


def to_tensors(dates):
    """Time-major tensors: source (4, batch) and target (6, batch)."""
    src = [[stoi[t] for t in src_tokens(d)] for d in dates]
    trg = [[ttoi[t] for t in trg_tokens(d)] for d in dates]
    return torch.tensor(src).T.to(device), torch.tensor(trg).T.to(device)


def all_days():
    n = (datetime.date(LAST_YEAR, 12, 31) - datetime.date(FIRST_YEAR, 1, 1)).days + 1
    return [datetime.date(FIRST_YEAR, 1, 1) + datetime.timedelta(days=i) for i in range(n)]


def split_days(days):
    """Shuffle (the caller seeds python's random first), keep 400 dates for testing."""
    random.shuffle(days)
    test = [d for d in days[:400] if d != DEMO] + [DEMO]
    train = [d for d in days[400:] if d != DEMO]
    return train, test


def test_dates():
    """The 400 dates kept out of training (same split as train_all)."""
    random.seed(0)
    return split_days(all_days())[1]


def parse_date(text):
    """'25 November 2026', 'Nov 25, 2026' or '25/11/2026' (day first) -> datetime.date."""
    text = text.strip().replace(",", " ")
    m = re.fullmatch(r"(\d{1,2})[/\-.](\d{1,2})[/\-.](\d{4})", text)
    try:
        if m:
            return datetime.date(int(m[3]), int(m[2]), int(m[1]))
        return _parse_words(text)
    except ValueError as error:
        if "out of range" in str(error) or "must be in" in str(error):
            raise ValueError("That date does not exist in the calendar.") from None
        raise


def _parse_words(text):
    """Day, month name and year in any order."""
    month = day = year = None
    for part in text.split():
        if part.isdigit() and len(part) == 4:
            year = int(part)
        elif part.isdigit():
            day = int(part)
        else:
            hits = [i + 1 for i, name in enumerate(MONTHS)
                    if len(part) >= 3 and name.lower().startswith(part.lower())]
            if hits:
                month = hits[0]
    if None in (day, month, year):
        raise ValueError("Could not find a day, a month name and a four-digit year.")
    return datetime.date(year, month, day)


# ===========================================================================
# 2. Models
# ===========================================================================
class Encoder(nn.Module):
    def __init__(self, input_dim, emb_dim, hidden_dim):
        super().__init__()
        self.embedding = nn.Embedding(input_dim, emb_dim)
        self.rnn = nn.GRU(emb_dim, hidden_dim)

    def forward(self, src):
        outputs, hidden = self.rnn(self.embedding(src))
        return outputs, hidden            # outputs: h1..h4, hidden: the last one = context vector


class Decoder(nn.Module):
    """Basic decoder: only sees the context vector (through its initial hidden state)."""

    def __init__(self, output_dim, emb_dim, hidden_dim):
        super().__init__()
        self.embedding = nn.Embedding(output_dim, emb_dim)
        self.rnn = nn.GRU(emb_dim, hidden_dim)
        self.fc = nn.Linear(hidden_dim, output_dim)

    def forward(self, input, hidden, encoder_outputs=None):
        output, hidden = self.rnn(self.embedding(input.unsqueeze(0)), hidden)
        return self.fc(output.squeeze(0)), hidden, None


class AttentionDecoder(nn.Module):
    """Same decoder plus dot-product attention over all encoder states."""

    def __init__(self, output_dim, emb_dim, hidden_dim):
        super().__init__()
        self.embedding = nn.Embedding(output_dim, emb_dim)
        self.rnn = nn.GRU(emb_dim, hidden_dim)
        self.combine = nn.Linear(2 * hidden_dim, hidden_dim)
        self.fc = nn.Linear(hidden_dim, output_dim)

    def forward(self, input, hidden, encoder_outputs):
        output, hidden = self.rnn(self.embedding(input.unsqueeze(0)), hidden)   # decoder state
        scores = (encoder_outputs * output).sum(dim=2)                          # dot-product scores
        weights = F.softmax(scores, dim=0)                                      # attention weights
        context = (weights.unsqueeze(2) * encoder_outputs).sum(dim=0)           # weighted sum
        combined = torch.tanh(self.combine(torch.cat([context, output.squeeze(0)], dim=1)))
        self.last_scores = scores.detach()                                      # kept for the GUI
        return self.fc(combined), hidden, weights


class Seq2Seq(nn.Module):
    def __init__(self, encoder, decoder, device):
        super().__init__()
        self.encoder, self.decoder, self.device = encoder, decoder, device

    def forward(self, src, trg=None, max_len=10, teacher_forcing_ratio=0.5):
        encoder_outputs, hidden = self.encoder(src)
        input = torch.zeros(src.shape[1], dtype=torch.long).to(self.device)     # start token
        logits_all, attention = [], []
        for t in range(max_len):
            logits, hidden, weights = self.decoder(input, hidden, encoder_outputs)
            logits_all.append(logits)
            attention.append(weights)
            top1 = logits.argmax(1)
            use_teacher = trg is not None and torch.rand(1).item() < teacher_forcing_ratio
            input = trg[t] if use_teacher else top1
        self.attention = torch.stack(attention) if attention[0] is not None else None
        return torch.stack(logits_all)    # (max_len, batch, vocab)


def build_models():
    """Both models are built in this order so the random initial weights are reproducible."""
    VS, VT = len(src_words), len(trg_words)
    basic = Seq2Seq(Encoder(VS, EMB_DIM, HID_DIM), Decoder(VT, EMB_DIM, HID_DIM), device).to(device)
    attn = Seq2Seq(Encoder(VS, EMB_DIM, HID_DIM), AttentionDecoder(VT, EMB_DIM, HID_DIM), device).to(device)
    return {"basic": basic, "attention": attn}


# ===========================================================================
# 3. Training and evaluation
# ===========================================================================
def train_model(model, train_days, steps=STEPS, batch=BATCH, progress=None):
    """Teacher forcing (ratio 1.0), Adam, gradient clipping. Returns the loss of every step."""
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    history = []
    for step in range(1, steps + 1):
        src, trg = to_tensors(random.sample(train_days, batch))
        logits = model(src, trg, max_len=MAX_LEN, teacher_forcing_ratio=1.0)
        loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), trg.reshape(-1))
        optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), CLIP)
        optimizer.step()
        history.append(loss.item())
        if progress and (step == 1 or step % 25 == 0 or step == steps):
            progress(step, steps, loss.item())
    return history


@torch.no_grad()
def exact_match(model, dates):
    """Share of dates where all six output tokens are right (no ground truth given)."""
    model.eval()
    src, trg = to_tensors(dates)
    pred = model(src, max_len=MAX_LEN, teacher_forcing_ratio=0.0).argmax(-1)
    return (pred == trg).all(dim=0).float().mean().item()


def train_all(progress=None):
    """Trains both models exactly as in the report (seed 0) and saves checkpoints + history."""
    random.seed(0)
    torch.manual_seed(0)
    train_days, test_days = split_days(all_days())
    models = build_models()
    results = {"settings": dict(steps=STEPS, batch=BATCH, lr=LR, clip=CLIP, emb_dim=EMB_DIM,
                                hid_dim=HID_DIM, train_dates=len(train_days), test_dates=len(test_days))}
    os.makedirs(CHECKPOINTS, exist_ok=True)
    for name, model in models.items():
        history = train_model(model, train_days,
                              progress=(lambda s, n, l, name=name: progress(name, s, n, l)) if progress else None)
        model.eval()
        results[name] = {"loss": history, "accuracy": exact_match(model, test_days),
                         "parameters": sum(p.numel() for p in model.parameters())}
        torch.save(model.state_dict(), os.path.join(CHECKPOINTS, f"{name}.pt"))
    with open(os.path.join(CHECKPOINTS, "history.json"), "w") as f:
        json.dump(results, f)
    return results


def train_custom(steps, progress=None):
    """Trains both models from scratch for `steps` steps (used by the GUI's step selector).
    The random generators are re-seeded before each model, so a run of N steps is the first N steps
    of a longer run with the same seed. Nothing is written to disk."""
    train_days, test_days = split_days(all_days())
    random.seed(0)
    torch.manual_seed(0)
    models = build_models()
    results = {"settings": dict(steps=steps, batch=BATCH, lr=LR, clip=CLIP, emb_dim=EMB_DIM,
                                hid_dim=HID_DIM, train_dates=len(train_days), test_dates=len(test_days))}
    for name, model in models.items():
        random.seed(0)
        torch.manual_seed(0)
        history = train_model(model, train_days, steps=steps,
                              progress=(lambda s, n, l, name=name: progress(name, s, n, l)) if progress else None)
        model.eval()
        results[name] = {"loss": history, "accuracy": exact_match(model, test_days),
                         "parameters": sum(p.numel() for p in model.parameters())}
    return models, results


TRAIN_SHARE = 0.70       # 7 : 3 split -> 70% of all dates for training, 30% for testing
VAL_SHARE = 0.10         # part of the training share kept aside to watch the loss (early stopping)


def make_split(seed=0):
    """Fixed 3:7 train/test split of all dates. Ten percent of the training share is held out as a
    validation set (used for early stopping, never trained on). The report's example is a test date."""
    random.seed(seed)
    days = [d for d in all_days() if d != DEMO]
    random.shuffle(days)
    total = len(days) + 1
    n_train_all = round(TRAIN_SHARE * total)
    n_val = round(VAL_SHARE * n_train_all)
    train_all, test = days[:n_train_all], days[n_train_all:] + [DEMO]
    return train_all[n_val:], train_all[:n_val], test


@torch.no_grad()
def eval_loss(model, dates):
    """Loss per token on `dates` with the correct previous token given (teacher forcing)."""
    model.eval()
    src, trg = to_tensors(dates)
    logits = model(src, trg, max_len=MAX_LEN, teacher_forcing_ratio=1.0)
    return F.cross_entropy(logits.reshape(-1, logits.size(-1)), trg.reshape(-1)).item()


def train_experiment(max_steps=STEPS, early_stop=False, patience=4, min_gain=0.20,
                     eval_every=25, progress=None):
    """Trains both models side by side on the same batches (same step count, fair comparison).
    Every `eval_every` steps the validation loss of each model is measured. With early stopping on,
    training stops for BOTH models as soon as one of them has improved its validation loss by less than
    `min_gain` (relative) over the last `patience` checks, i.e. over `patience * eval_every` steps."""
    train, val, test = make_split()
    random.seed(0)
    torch.manual_seed(0)
    models = build_models()
    opts = {k: torch.optim.Adam(m.parameters(), lr=LR) for k, m in models.items()}
    rng = random.Random(1)
    batch = min(BATCH, len(train))
    hist = {k: [] for k in models}
    val_hist = {k: [] for k in models}
    best = {k: float("inf") for k in models}
    bad = {k: 0 for k in models}
    stopped_at, reason, stopper = max_steps, None, None
    for step in range(1, max_steps + 1):
        src, trg = to_tensors(rng.sample(train, batch))
        for k, model in models.items():
            model.train()
            logits = model(src, trg, max_len=MAX_LEN, teacher_forcing_ratio=1.0)
            loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), trg.reshape(-1))
            opts[k].zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), CLIP)
            opts[k].step()
            hist[k].append(loss.item())
        if step % eval_every == 0 or step == max_steps:
            for k, model in models.items():
                val_hist[k].append([step, eval_loss(model, val)])
                vals = val_hist[k]
                # gain over the last `patience` checks (patience * eval_every steps)
                gain = 1 - vals[-1][1] / vals[-patience - 1][1] if len(vals) > patience else 1.0
                bad[k] = patience if gain < min_gain else 0
            if early_stop and any(b >= patience for b in bad.values()):
                stopped_at = step
                stopper = [k for k, b in bad.items() if b >= patience]
                break
        if progress and (step == 1 or step % 25 == 0):
            progress(step, max_steps)
    train_sample = train[:400]
    results = {"settings": dict(steps=stopped_at, max_steps=max_steps, batch=batch, lr=LR, clip=CLIP,
                                emb_dim=EMB_DIM, hid_dim=HID_DIM, train_dates=len(train),
                                val_dates=len(val), test_dates=len(test), early_stop=early_stop,
                                patience=patience, min_gain=min_gain, eval_every=eval_every,
                                stopped_early=stopper is not None, stopper=stopper)}
    for k, model in models.items():
        model.eval()
        results[k] = {"loss": hist[k], "val": val_hist[k], "accuracy": exact_match(model, test),
                      "train_accuracy": exact_match(model, train_sample),
                      "parameters": sum(p.numel() for p in model.parameters())}
    results["train_set"] = set(train)
    return models, results


def checkpoints_exist():
    return all(os.path.exists(os.path.join(CHECKPOINTS, n)) for n in ("basic.pt", "attention.pt", "history.json"))


def load_models():
    models = build_models()
    for name, model in models.items():
        model.load_state_dict(torch.load(os.path.join(CHECKPOINTS, f"{name}.pt"), map_location=device))
        model.eval()
    with open(os.path.join(CHECKPOINTS, "history.json")) as f:
        results = json.load(f)
    return models, results


# ===========================================================================
# 4. Helpers that expose the calculations (used by the GUI)
# ===========================================================================
@torch.no_grad()
def convert(model, date):
    """Greedy decoding without ground truth. Returns (text, token list, attention matrix or None)."""
    src, _ = to_tensors([date])
    pred = model(src, max_len=MAX_LEN, teacher_forcing_ratio=0.0).argmax(-1)
    tokens = [titos[int(i)] for i in pred[:, 0]]
    attention = None if model.attention is None else model.attention[:, :, 0].numpy()   # (6, 4)
    return "".join(t for t in tokens if t != "<eos>"), tokens, attention


@torch.no_grad()
def trace(model, date, teacher_forcing=True):
    """Runs the decoder one step at a time and records every number the report talks about."""
    src, trg = to_tensors([date])
    enc_out, hidden = model.encoder(src)
    token = torch.zeros(1, dtype=torch.long)                   # start token
    rows, attention, scores = [], [], []
    for t in range(MAX_LEN):
        logits, hidden, weights = model.decoder(token, hidden, enc_out)
        probs = F.softmax(logits[0], dim=-1)
        target = int(trg[t, 0])
        p_target = max(probs[target].item(), 1e-12)
        top = probs.topk(3)
        choice = int(probs.argmax())
        rows.append({
            "step": t + 1,
            "decoder_input": titos[int(token[0])],
            "target": titos[target],
            "p_target": p_target,
            "nll": -math.log(p_target),
            "choice": titos[choice],
            "p_choice": probs[choice].item(),
            "top3": [(titos[int(i)], p.item()) for p, i in zip(top.values, top.indices)],
        })
        if weights is not None:
            attention.append(weights[:, 0].numpy())
            scores.append(model.decoder.last_scores[:, 0].numpy())
        token = trg[t] if teacher_forcing else torch.tensor([choice])
    return {
        "src_tokens": src_tokens(date),
        "trg_tokens": trg_tokens(date),
        "encoder_states": enc_out[:, 0, :].numpy(),            # (4, 64): h1..h4, the last row is c
        "rows": rows,
        "attention": attention or None,                        # list of 6 arrays of 4 weights
        "scores": scores or None,
    }


@torch.no_grad()
def beam_search(model, date, k=2):
    """Beam search with k candidates. Returns the kept candidates after every step, best first."""
    src, _ = to_tensors([date])
    enc_out, hidden = model.encoder(src)
    beams = [(0.0, [], hidden, 0)]                              # (log prob, tokens, hidden, last token id)
    steps = []
    for _ in range(MAX_LEN):
        candidates = []
        for score, toks, h, last in beams:
            if toks and toks[-1] == EOS_ID:                     # finished sequences are kept as they are
                candidates.append((score, toks, h, last))
                continue
            logits, h2, _ = model.decoder(torch.tensor([last]), h, enc_out)
            logp = F.log_softmax(logits[0], dim=-1)
            top = logp.topk(k)
            for lp, idx in zip(top.values, top.indices):
                candidates.append((score + lp.item(), toks + [int(idx)], h2, int(idx)))
        beams = sorted(candidates, key=lambda c: c[0], reverse=True)[:k]
        steps.append([(" ".join(titos[i] for i in toks), math.exp(score)) for score, toks, _, _ in beams])
    return steps
