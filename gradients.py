"""
Vanishing and exploding gradients, measured with real autograd (no simulation).

For a sequence of length T we ask: how large is the gradient of the last output with respect to
the input at step t? A plain tanh RNN multiplies the gradient by about the size of its recurrent
weight matrix at every step, so it shrinks (scale < 1) or grows (scale > 1) exponentially.
An LSTM can keep the gradient alive when its forget gate is close to 1.
"""
import torch
import torch.nn as nn

HIDDEN, INPUT, INPUT_SCALE = 32, 8, 0.3


def _inputs(T, seed):
    torch.manual_seed(seed)
    return (torch.randn(T, 1, INPUT) * INPUT_SCALE).requires_grad_(True)


def _plain_rnn(scale):
    rnn = nn.RNN(INPUT, HIDDEN, nonlinearity="tanh")
    with torch.no_grad():
        q, _ = torch.linalg.qr(torch.randn(HIDDEN, HIDDEN))      # orthogonal: all singular values = 1
        rnn.weight_hh_l0.copy_(q * scale)                         # ...so the matrix has norm = scale
        rnn.bias_hh_l0.zero_()
        rnn.bias_ih_l0.zero_()
    return rnn


def rnn_profile(T, scale, seed=0):
    """Gradient size at every input step for a plain RNN. Returns a list of T numbers."""
    x = _inputs(T, seed)
    out, _ = _plain_rnn(scale)(x)
    out[-1].pow(2).sum().backward()
    return [x.grad[t].norm().item() for t in range(T)]


def lstm_profile(T, forget_bias, seed=0):
    """Same measurement for an LSTM whose forget gate has the given bias (larger = remembers more)."""
    x = _inputs(T, seed)
    lstm = nn.LSTM(INPUT, HIDDEN)
    with torch.no_grad():
        lstm.bias_ih_l0.zero_()
        lstm.bias_hh_l0.zero_()
        lstm.bias_hh_l0[HIDDEN:2 * HIDDEN] = forget_bias          # the forget-gate block
    out, _ = lstm(x)
    out[-1].pow(2).sum().backward()
    return [x.grad[t].norm().item() for t in range(T)]


def clipping_demo(T, scale, max_norm=5.0, seed=0):
    """Norm of the weight gradient of a plain RNN before and after clipping (as in training)."""
    x = _inputs(T, seed)
    rnn = _plain_rnn(scale)
    out, _ = rnn(x)
    out[-1].pow(2).sum().backward()
    before = nn.utils.clip_grad_norm_(rnn.parameters(), float("inf")).item()   # only measures
    nn.utils.clip_grad_norm_(rnn.parameters(), max_norm)
    after = torch.sqrt(sum(p.grad.pow(2).sum() for p in rnn.parameters())).item()
    return before, after


def verdict(profile):
    """Label a profile by comparing the gradient at the first step with the one at the last step."""
    ratio = profile[0] / max(profile[-1], 1e-30)
    if ratio < 1e-2:
        return "vanishing", ratio
    if ratio > 1e2:
        return "exploding", ratio
    return "stable", ratio
