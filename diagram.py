"""Encoder-decoder diagram that fills in step by step (matplotlib)."""
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
import matplotlib.pyplot as plt

BLUE, BLUE_FILL = "#2b5c8a", "#dbe7f5"
GOLD, GOLD_FILL = "#8a6d00", "#fdf0b0"
ORANGE, ORANGE_FILL = "#c8692f", "#fbe0d0"
INK = "#1f2933"

ENC_X = [0.0, 1.35, 2.7, 4.05]
CTX_X = 5.6
DEC_X = [7.2 + 1.35 * i for i in range(6)]
BOX_W, BOX_H = 1.0, 0.9
Y = 0.0


def _box(ax, cx, cy, w, h, label, edge, fill, active, current, size=13, mono=False):
    alpha = 1.0 if active else 0.22
    patch = FancyBboxPatch((cx - w / 2, cy - h / 2), w, h, boxstyle="round,pad=0.02,rounding_size=0.1",
                           linewidth=3.2 if current else 1.8, edgecolor=edge, facecolor=fill, alpha=alpha)
    ax.add_patch(patch)
    ax.text(cx, cy, label, ha="center", va="center", fontsize=size, color=INK, alpha=alpha,
            family="monospace" if mono else None)


def _arrow(ax, p, q, color, active, width=1.6, rad=0.0, style="-|>"):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle=style, mutation_scale=12, linewidth=width, color=color,
                                 alpha=1.0 if active else 0.2, connectionstyle=f"arc3,rad={rad}",
                                 shrinkA=0, shrinkB=0))


def draw(src, trg, step, attention=None):
    """
    src: 4 input tokens, trg: 6 output tokens.
    step 0: nothing computed; 1-4: encoder reads token k; 5: context vector; 6-11: decoder step k-5.
    attention: weights (4 numbers) of the current decoder step, or None for the model without attention.
    """
    fig, ax = plt.subplots(figsize=(12, 3.7), dpi=110)
    ax.set_xlim(-0.8, DEC_X[-1] + 0.8)
    ax.set_ylim(-2.0, 2.95)
    ax.axis("off")
    dec_in = ["<BOS>"] + trg[:-1]
    n_enc = min(step, 4)
    n_dec = max(step - 5, 0)

    for i, cx in enumerate(ENC_X):
        active = i < n_enc
        _box(ax, cx, Y, BOX_W, BOX_H, f"h{i + 1}", BLUE, BLUE_FILL, active, current=(step == i + 1), size=15)
        _box(ax, cx, -1.45, 1.2, 0.5, src[i], BLUE, "white", active, current=False, size=10.5, mono=True)
        _arrow(ax, (cx, -1.2), (cx, -0.47), INK, active)
        if i < 3:
            _arrow(ax, (cx + 0.5, Y), (ENC_X[i + 1] - 0.5, Y), INK, i + 1 < n_enc)

    ctx_on = step >= 5
    _arrow(ax, (ENC_X[-1] + 0.5, Y), (CTX_X - 0.5, Y), GOLD, ctx_on, width=2.4)
    _box(ax, CTX_X, Y, 1.0, BOX_H, "c = h4", GOLD, GOLD_FILL, ctx_on, current=(step == 5), size=12)
    ax.text(CTX_X, 0.82, "context vector", ha="center", fontsize=10.5, color=GOLD, style="italic",
            alpha=1.0 if ctx_on else 0.25, weight="bold")
    _arrow(ax, (CTX_X + 0.5, Y), (DEC_X[0] - 0.5, Y), GOLD, ctx_on, width=2.4)

    for j, cx in enumerate(DEC_X):
        active = j < n_dec
        _box(ax, cx, Y, BOX_W, BOX_H, f"s{j + 1}", ORANGE, ORANGE_FILL, active, current=(step == j + 6), size=15)
        _box(ax, cx, -1.45, 1.2, 0.5, dec_in[j], ORANGE, "white", active, current=False, size=10.5, mono=True)
        _arrow(ax, (cx, -1.2), (cx, -0.47), INK, active)
        _box(ax, cx, 2.45, 1.2, 0.5, trg[j], ORANGE, "white", active, current=False, size=10.5, mono=True)
        _arrow(ax, (cx, 0.47), (cx, 2.17), INK, active)
        if j < 5:
            _arrow(ax, (cx + 0.5, Y), (DEC_X[j + 1] - 0.5, Y), INK, j + 1 < n_dec)

    # attention: arcs from every encoder state to the decoder step being computed
    if attention is not None and step >= 6:
        j = step - 6
        for i, w in enumerate(attention):
            if w < 0.01:
                continue
            dist = DEC_X[j] - 0.25 - ENC_X[i]
            rad = min(0.45, 2.0 / dist)
            ax.add_patch(FancyArrowPatch((ENC_X[i], 0.5), (DEC_X[j] - 0.25, 0.5), arrowstyle="-|>",
                                         mutation_scale=10, linewidth=0.8 + 5.5 * w, color=GOLD,
                                         alpha=0.35 + 0.6 * w, connectionstyle=f"arc3,rad={-rad}",
                                         shrinkA=2, shrinkB=2))
            if w > 0.2:
                ax.text((ENC_X[i] + DEC_X[j] - 0.25) / 2, 0.5 + rad * dist / 2 + 0.2, f"{w:.2f}",
                        ha="center", fontsize=9, color=GOLD, weight="bold")

    ax.plot([ENC_X[0] - 0.5, ENC_X[-1] + 0.5], [-2.0, -2.0], color=BLUE, linewidth=2)
    ax.text((ENC_X[0] + ENC_X[-1]) / 2, -2.35, "ENCODER", ha="center", fontsize=12, color=BLUE, weight="bold")
    ax.plot([DEC_X[0] - 0.5, DEC_X[-1] + 0.5], [-2.0, -2.0], color=ORANGE, linewidth=2)
    ax.text((DEC_X[0] + DEC_X[-1]) / 2, -2.35, "DECODER", ha="center", fontsize=12, color=ORANGE, weight="bold")
    ax.set_ylim(-2.6, 2.95)
    fig.tight_layout()
    return fig
