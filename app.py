"""
Interactive demo for the report "Sequence-to-Sequence Models and Attention".
Run with:  streamlit run app.py
"""
import html
import time

import matplotlib
import matplotlib.ticker
import pandas as pd
import streamlit as st

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

import core
import diagram
import gradients

BLUE, GREY, ORANGE, GOLD = "#2b5c8a", "#8a8a8a", "#c8692f", "#8a6d00"
FILLS = {"blue": ("#dbe7f5", BLUE), "orange": ("#fbe0d0", ORANGE), "gold": ("#fdf0b0", GOLD),
         "green": ("#dff0e4", "#3b8a5a"), "red": ("#fbdcd8", "#c0392b")}
NAMES = {"basic": "Without attention", "attention": "With attention"}

st.set_page_config(page_title="Seq2Seq date converter", layout="wide")
st.markdown("""
<style>
.chip {display:inline-block; padding:4px 12px; margin:2px 4px 2px 0; border-radius:8px; border:2px solid;
       font-family:monospace; font-size:0.95rem;}
.arrow {font-size:1.4rem; color:#8a8a8a; margin:0 8px;}
.card {border-radius:12px; padding:14px 18px; border-left:6px solid;}
.card .small {font-size:0.85rem; color:#52606d;}
.card .big {font-size:2rem; font-weight:700; line-height:1.2;}
.card .sub {font-size:0.85rem; color:#52606d;}
.good {background:#e8f4ec; border-color:#3b8a5a;} .bad {background:#fbe9e7; border-color:#c0392b;}
.neutral {background:#eef2f7; border-color:#2b5c8a;}
.legend {display:flex; gap:10px; flex-wrap:wrap; margin-top:6px;}
.legend span {padding:5px 14px; border-radius:20px; border:2px solid; font-size:0.9rem;}
</style>
""", unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner="Loading the trained models...")
def get_models():
    return core.load_models()


@st.cache_resource
def get_test_dates():
    return set(core.test_dates())


def clean(ax):
    ax.spines[["top", "right"]].set_visible(False)


def chips(tokens, kind):
    bg, fg = FILLS[kind]
    return "".join(f'<span class="chip" style="background:{bg};border-color:{fg}">{html.escape(t)}</span>'
                   for t in tokens)


def card(small, big, sub, kind):
    st.markdown(f'<div class="card {kind}"><div class="small">{small}</div><div class="big">{big}</div>'
                f'<div class="sub">{sub}</div></div>', unsafe_allow_html=True)


def heatmap(W, rows, cols, size=(4.4, 3.6)):
    """Attention heatmap: one row per output token, one column per input token."""
    fig, ax = plt.subplots(figsize=size, dpi=110)
    ax.imshow(W, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(cols)), cols, rotation=25)
    ax.set_yticks(range(len(rows)), rows)
    ax.xaxis.tick_top()
    for i in range(len(rows)):
        for j in range(len(cols)):
            ax.text(j, i, f"{W[i][j]:.2f}", ha="center", va="center",
                    color="white" if W[i][j] > 0.55 else "black", fontsize=9)
    ax.set_xlabel("Input tokens")
    ax.set_ylabel("Output tokens")
    fig.tight_layout()
    return fig


def show(fig, fixed=False):
    st.pyplot(fig, width="content" if fixed else "stretch")
    plt.close(fig)


def beam_tree(steps, k):
    """Beam search as a tree: one column per step, the k kept candidates as boxes."""
    n = len(steps)
    fig, ax = plt.subplots(figsize=(1.9 * n, 0.95 * k + 0.9), dpi=110)
    ax.set_xlim(-0.6, n - 0.4)
    ax.set_ylim(-k + 0.3, 1.0)
    ax.axis("off")
    pos = {}
    for t, cands in enumerate(steps):
        ax.text(t, 0.78, f"step {t + 1}", ha="center", fontsize=9, color=GREY)
        for r, (seq, prob) in enumerate(cands):
            y = -r
            pos[(t, r)] = (t, y, seq)
            best = r == 0
            ax.add_patch(FancyBboxPatch((t - 0.4, y - 0.32), 0.8, 0.64, boxstyle="round,pad=0.02,rounding_size=0.08",
                                        linewidth=2.2 if best else 1.2, edgecolor=BLUE if best else GREY,
                                        facecolor="#dbe7f5" if best else "#f3f3f3", zorder=3))
            ax.text(t, y + 0.08, seq.split(" ")[-1], ha="center", va="center", fontsize=11, family="monospace", zorder=4)
            ax.text(t, y - 0.17, f"{prob:.3f}", ha="center", va="center", fontsize=8, color="#52606d", zorder=4)
            if t > 0:
                for (pt, pr), (px, py, pseq) in list(pos.items()):
                    if pt == t - 1 and seq.startswith(pseq + " "):
                        ax.plot([px + 0.4, t - 0.4], [py, y], color=BLUE if best else GREY, linewidth=1.6, zorder=1)
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# training the models, if no saved weights are found
# ---------------------------------------------------------------------------
def retrain():
    bar = st.progress(0.0, text="Training...")

    def progress(name, step, steps, loss):
        done = (0 if name == "basic" else steps) + step
        bar.progress(done / (2 * steps), text=f"{NAMES[name]}: step {step}/{steps}, loss {loss:.4f}")

    core.train_all(progress=progress)
    st.cache_resource.clear()
    st.rerun()


if not core.checkpoints_exist():
    st.title("Sequence-to-sequence date converter")
    st.warning("No trained models found yet. Training both models takes under a minute on a CPU.")
    if st.button("Train the models now", type="primary"):
        retrain()
    st.stop()

models, results = get_models()
SAVED_STEPS = results["settings"]["steps"]
if st.session_state.get("custom"):
    models, results = st.session_state["custom"]

# ---------------------------------------------------------------------------
# header and sidebar
# ---------------------------------------------------------------------------
st.title("Sequence-to-Sequence Models and Attention")
st.caption("Running example: 25 November 2026  →  2026-11-25")

with st.sidebar:
    st.header("Input")
    text = st.text_input("Type a date", value="25 November 2026",
                         help="Examples: 3 mar 1999, 25/11/2026 (day first), Nov 25, 2026. Years 1990 to 2030.")
    try:
        date = core.parse_date(text)
        if not core.FIRST_YEAR <= date.year <= core.LAST_YEAR:
            raise ValueError(f"The model only knows the years {core.FIRST_YEAR} to {core.LAST_YEAR}.")
    except ValueError as error:
        st.error(str(error))
        st.stop()
    st.markdown(chips(core.src_tokens(date)[:3], "blue") + '<span class="arrow">→</span>'
                + chips([date.isoformat()], "orange"), unsafe_allow_html=True)
    if date in get_test_dates():
        st.success("Never seen in training")
    else:
        st.info("Part of the training data")
    st.divider()
    st.header("Training steps")
    n_steps = st.slider("Stop training after", 10, SAVED_STEPS, results["settings"]["steps"], step=10,
                        help="Retrains both models from scratch and stops after this many steps. "
                             "Every tab then uses the models as they were at that point.")
    cur = results["settings"]["steps"]
    if n_steps != cur:
        if st.button(f"Train both models for {n_steps} steps", type="primary", width="stretch"):
            bar = st.progress(0.0, text="Training...")

            def _progress(name, step, steps, loss):
                done = (0 if name == "basic" else steps) + step
                bar.progress(done / (2 * steps), text=f"{NAMES[name]}: step {step}/{steps}")

            if n_steps == SAVED_STEPS:
                st.session_state.pop("custom", None)
            else:
                st.session_state["custom"] = core.train_custom(n_steps, progress=_progress)
            st.rerun()
    if st.session_state.get("custom"):
        st.info(f"Models trained for {cur} steps only.")
    with st.expander("About the models"):
        s = results["settings"]
        st.write(f"GRU encoder-decoder, embedding {s['emb_dim']}, hidden size {s['hid_dim']}.  \n"
                 f"{s['steps']} steps, batch {s['batch']}, Adam, teacher forcing, clipping at {s['clip']}.  \n"
                 f"Trained on {s['train_dates']:,} dates, tested on {s['test_dates']} unseen dates.")

tab_overview, tab_grad, tab_convert, tab_calc, tab_decode, tab_train = st.tabs(
    ["Overview", "Gradient problem", "Convert a date", "Calculations", "Beam search", "Training"])

# ---------------------------------------------------------------------------
# Overview: diagram that fills in step by step
# ---------------------------------------------------------------------------
with tab_overview:
    c1, c2, c3 = st.columns([2, 3, 1], gap="large", vertical_alignment="bottom")
    variant = c1.radio("Model", list(NAMES.values()), horizontal=True, key="ov_model")
    step = c2.slider("Step", 0, 11, 11, key="ov_step")
    play = c3.button("▶ Play")
    key = "attention" if variant == NAMES["attention"] else "basic"
    tr = core.trace(models[key], date, teacher_forcing=False)
    src_toks = tr["src_tokens"]
    out_toks = [r["choice"] for r in tr["rows"]]

    def explain(s):
        if s == 0:
            return "Move the slider or press Play."
        if s <= 4:
            return f"The encoder reads `{src_toks[s - 1]}` and updates its state to h{s}."
        if s == 5:
            return "h4 becomes the context vector." + (" The decoder can also look back at h1 to h4."
                                                       if key == "attention" else "")
        j = s - 6
        r = tr["rows"][j]
        text = f"The decoder gets `{r['decoder_input']}` and writes `{r['choice']}` (probability {r['p_choice']:.3f})."
        if key == "attention":
            w = tr["attention"][j]
            best = int(w.argmax())
            text += f" It looks mostly at h{best + 1} (`{src_toks[best]}`)."
        return text

    def render(s):
        weights = tr["attention"][s - 6] if key == "attention" and s >= 6 else None
        return diagram.draw(src_toks, out_toks, s, weights)

    holder, caption_box = st.empty(), st.empty()
    if play:
        for s in range(12):
            fig = render(s)
            holder.pyplot(fig)
            plt.close(fig)
            caption_box.markdown(f"**Step {s}.** {explain(s)}")
            time.sleep(0.9)
    else:
        fig = render(step)
        holder.pyplot(fig)
        plt.close(fig)
        caption_box.markdown(f"**Step {step}.** {explain(step)}")

    legend = ('<div class="legend">'
              f'<span style="background:#dbe7f5;border-color:{BLUE}">Encoder: reads the input</span>'
              f'<span style="background:#fdf0b0;border-color:{GOLD}">Context vector: the summary</span>'
              f'<span style="background:#fbe0d0;border-color:{ORANGE}">Decoder: writes the output</span>')
    if key == "attention":
        legend += f'<span style="background:#fff;border-color:{GOLD}">Arc thickness = attention weight</span>'
    st.markdown(legend + "</div>", unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# Gradient problem
# ---------------------------------------------------------------------------
with tab_grad:
    g1, g2, g3 = st.columns(3, gap="large")
    T = g1.slider("Sequence length", 5, 60, 30)
    scale = g2.slider("Recurrent weight size (plain RNN)", 0.3, 3.0, 0.5, 0.05)
    fbias = g3.slider("LSTM forget-gate bias", 0.0, 6.0, 4.0, 0.5,
                      help="A larger bias keeps the forget gate close to 1, so the cell state is kept.")
    rnn_g = gradients.rnn_profile(T, scale)
    lstm_g = gradients.lstm_profile(T, fbias)

    fig, ax = plt.subplots(figsize=(9, 3.7), dpi=130)
    xs = list(range(1, T + 1))
    ax.axhspan(1e-14, 1e-4, color="#f3d9d9", alpha=0.6, linewidth=0)
    ax.axhspan(1e1, 1e9, color="#f3d9d9", alpha=0.6, linewidth=0)
    ax.text(T, 2e-5, "vanished", ha="right", va="top", fontsize=9, color="#9b3d3d")
    ax.text(T, 2e1, "exploded", ha="right", va="bottom", fontsize=9, color="#9b3d3d")
    ax.plot(xs, [max(v, 1e-14) for v in rnn_g], color=ORANGE, linewidth=2.4, marker="o", markersize=3,
            label=f"Plain RNN (weight size {scale})")
    ax.plot(xs, [max(v, 1e-14) for v in lstm_g], color=BLUE, linewidth=2.4, marker="o", markersize=3,
            label=f"LSTM (forget bias {fbias})")
    ax.set_yscale("log")
    ax.set_ylim(1e-12, 1e6)
    ax.set_xlim(0.5, T + 0.5)
    ax.set_xlabel(f"Input step t   (the loss is computed at step {T})")
    ax.set_ylabel("Gradient reaching step t")
    ax.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2)
    clean(ax)
    fig.tight_layout()
    show(fig)

    m1, m2 = st.columns(2, gap="large")
    for col, name, prof in ((m1, "Plain RNN", rnn_g), (m2, f"LSTM, forget bias {fbias}", lstm_g)):
        label, ratio = gradients.verdict(prof)
        kind = {"stable": "good", "vanishing": "bad", "exploding": "bad"}[label]
        with col:
            card(name, label.upper(), f"first step gets {ratio:.1e} × the signal of the last step", kind)

    before, after = gradients.clipping_demo(T, scale)
    st.markdown("##### Gradient clipping")
    fig, ax = plt.subplots(figsize=(9, 1.5), dpi=130)
    ax.barh([1, 0], [before, after], color=[ORANGE, BLUE], height=0.55)
    ax.axvline(5.0, color=GREY, linestyle="--", linewidth=1.2)
    ax.text(5.0, 1.55, " limit 5.0", color=GREY, fontsize=9, va="center")
    ax.set_xscale("log")
    ax.set_xlim(0.1, max(1e3, before * 3))
    ax.set_yticks([1, 0], ["before", "after clipping"])
    for y, v in ((1, before), (0, after)):
        ax.text(v * 1.15, y, f"{v:,.1f}", va="center", fontsize=9)
    ax.set_xlabel("Gradient norm of the weights (log scale)")
    clean(ax)
    fig.tight_layout()
    show(fig)
    st.caption("Clipping shrinks an exploding gradient. It cannot bring back one that vanished. "
               "Raise the weight size above 1.5 to see it act.")

    with st.expander("Details"):
        st.write(
            f"Each step multiplies the gradient by at most about the weight size, so over {T - 1} steps it can change "
            f"by up to {scale}^{T - 1} = {scale ** (T - 1):.1e}. When it shrinks this is close to the measured value; "
            f"when it grows, tanh saturates and the real growth is smaller. The values are real PyTorch gradients "
            f"of small untrained networks.\n\n"
            f"The LSTM keeps a cell state and a forget gate. When the gate stays near 1 the gradient flows through "
            f"the cell state almost unchanged. With a bias of 0 the LSTM loses the signal too, so what helps is "
            f"the gate learning to remember. The GRU does the same with its update gate.\n\n"
            f"In this project's date task T is only 4 ({scale}^3 = {scale ** 3:.2f}), so neither problem matters there.")

# ---------------------------------------------------------------------------
# Convert a date
# ---------------------------------------------------------------------------
with tab_convert:
    cols = st.columns(2, gap="large")
    for col, key in zip(cols, ("basic", "attention")):
        text_out, tokens, attention = core.convert(models[key], date)
        ok = text_out == date.isoformat()
        with col:
            st.markdown(f"#### {NAMES[key]}")
            st.markdown("**Input** &nbsp;" + chips(core.src_tokens(date), "blue"), unsafe_allow_html=True)
            st.markdown("**Output** " + chips(tokens, "orange"), unsafe_allow_html=True)
            card("Output", text_out, "correct" if ok else f"expected {date.isoformat()}", "good" if ok else "bad")
            if attention is not None:
                show(heatmap(attention, tokens, core.src_tokens(date)), fixed=True)
            else:
                card("No attention weights", "c = h4", "the only thing the decoder receives about the input", "neutral")
    with st.expander("How to read the heatmap"):
        st.write("Each row is one output token and sums to 1. \"11\" looks at \"November\" and \"25\" at the input "
                 "\"25\", which is the reordering the task needs. The year and the separators mostly look at the "
                 "end-of-sequence token, because the recurrent encoder has already read the whole input by then.")

# ---------------------------------------------------------------------------
# Calculations
# ---------------------------------------------------------------------------
with tab_calc:
    c1, c2 = st.columns(2)
    key = c1.radio("Model", list(NAMES), format_func=NAMES.get, horizontal=True, key="calc_model")
    mode = c2.radio("Decoder input", ["Ground truth (training)", "Own prediction (inference)"], horizontal=True,
                    key="calc_mode")
    tr = core.trace(models[key], date, teacher_forcing=mode.startswith("Ground"))
    rows = tr["rows"]

    st.markdown("##### 1. Encoder")
    left, right = st.columns([3, 1], gap="large")
    with left:
        H = tr["encoder_states"]
        fig, ax = plt.subplots(figsize=(7, 2.1), dpi=130)
        im = ax.imshow(H, cmap="RdBu_r", vmin=-1, vmax=1, aspect="auto")
        ax.set_yticks(range(4), [f"h{i + 1}  ({t})" for i, t in enumerate(tr["src_tokens"])])
        ax.set_xlabel("The 64 numbers of each hidden state")
        fig.colorbar(im, ax=ax, fraction=0.025, pad=0.02)
        fig.tight_layout()
        show(fig)
    with right:
        card("Context vector", "c = h4", "the last row", "neutral")

    st.markdown("##### 2. Decoder: probability and loss at each step")
    fig, ax = plt.subplots(figsize=(9, 2.3), dpi=130)
    ax.bar(range(6), [r["nll"] for r in rows], color=ORANGE, width=0.55)
    ax.set_xticks(range(6), [f"{r['target']}" for r in rows], family="monospace")
    for i, r in enumerate(rows):
        ax.text(i, r["nll"], f"P = {r['p_target']:.3f}", ha="center", va="bottom", fontsize=8.5, color="#52606d")
    ax.set_ylabel("-ln P(target)")
    ax.set_xlabel("Target token at each step")
    # one fixed scale for both models and both decoder-input modes, so the bars can be compared
    top = max(r["nll"]
              for m in models.values()
              for tf in (True, False)
              for r in core.trace(m, date, teacher_forcing=tf)["rows"])
    ax.set_ylim(0, top * 1.35 + 1e-6)
    ax.ticklabel_format(axis="y", style="plain", useOffset=False)
    ax.yaxis.set_major_formatter(matplotlib.ticker.FormatStrFormatter("%.3f" if top < 0.1 else "%.2f"))
    clean(ax)
    fig.tight_layout()
    show(fig)
    product = 1.0
    for r in rows:
        product *= r["p_target"]
    total = sum(r["nll"] for r in rows)
    m1, m2, m3 = st.columns(3)
    with m1:
        card("Probability of the whole target", f"{product:.4f}", "product of the six P values", "neutral")
    with m2:
        card("Loss", f"{total:.4f}", "sum of -ln P", "neutral")
    with m3:
        card("Loss per token", f"{total / len(rows):.4f}", "what training minimizes", "neutral")

    with st.expander("Show the full table (Table 1 of the report, with real values)"):
        st.dataframe(pd.DataFrame({
            "Step": [r["step"] for r in rows],
            "Decoder input": [r["decoder_input"] for r in rows],
            "Target": [r["target"] for r in rows],
            "P(target)": [f"{r['p_target']:.4f}" for r in rows],
            "-ln P(target)": [f"{r['nll']:.4f}" for r in rows],
            "Model's choice": [r["choice"] for r in rows],
            "Top 3": ["   ".join(f"{t} ({p:.3f})" for t, p in r["top3"]) for r in rows],
        }), hide_index=True, width="stretch")
        st.latex(r"L = -\sum_t \log p(y_t \mid y_{<t}, x)")

    if key == "attention":
        st.markdown("##### 3. Attention at one output step")
        labels = [f"{r['step']}: {r['target']}" for r in rows]
        pick = st.select_slider("Output token", options=labels, value=labels[2])
        t = labels.index(pick)
        weights, scores = tr["attention"][t], tr["scores"][t]
        fig, ax = plt.subplots(figsize=(7, 2.3), dpi=130)
        ax.bar(range(4), weights, color=BLUE, width=0.55)
        ax.set_xticks(range(4), [f"h{i + 1}\n{t_}" for i, t_ in enumerate(tr["src_tokens"])])
        for i in range(4):
            ax.text(i, weights[i] + 0.02, f"{weights[i]:.2f}", ha="center", fontsize=9)
            ax.text(i, -0.42, f"score {scores[i]:.1f}", ha="center", fontsize=8, color=GREY)
        ax.set_ylim(0, 1.15)
        ax.set_ylabel("Attention weight")
        clean(ax)
        fig.tight_layout()
        show(fig)
        st.caption("score (dot product with each encoder state) → softmax → weight → weighted sum = context vector")

# ---------------------------------------------------------------------------
# Beam search
# ---------------------------------------------------------------------------
with tab_decode:
    c1, c2 = st.columns(2)
    key = c1.radio("Model", list(NAMES), format_func=NAMES.get, horizontal=True, key="beam_model")
    k = c2.slider("Beam size k", 1, 4, 2)
    steps = core.beam_search(models[key], date, k)
    show(beam_tree(steps, k), fixed=True)
    greedy = core.convert(models[key], date)[0]
    best = steps[-1][0][0].replace(" <eos>", "").replace(" ", "")
    g1, g2 = st.columns(2)
    with g1:
        card("Greedy decoding", greedy, "", "neutral")
    with g2:
        card(f"Beam search, k = {k}", best, "best candidate", "neutral")
    st.caption("Boxes show the last token of each kept candidate and its cumulative probability. "
               "This model is so sure of each token that both methods agree.")
    with st.expander("Show the numbers"):
        st.dataframe(pd.DataFrame([{"Step": i, "Rank": r, "Candidate": seq, "Probability": f"{p:.4f}"}
                                   for i, cands in enumerate(steps, 1) for r, (seq, p) in enumerate(cands, 1)]),
                     hide_index=True, width="stretch")

# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------
with tab_train:
    n = results["settings"]["steps"]
    L = {k: results[k]["loss"] for k in NAMES}

    def smooth(v, w):
        return [sum(v[max(0, i - w + 1):i + 1]) / len(v[max(0, i - w + 1):i + 1]) for i in range(len(v))]

    def first_below(v, thr):
        return next((i + 1 for i, x in enumerate(v) if x <= thr), None)

    a, b = st.columns(2, gap="large")
    for col, key in ((a, "basic"), (b, "attention")):
        with col:
            card(NAMES[key], f"{100 * results[key]['accuracy']:.0f}%",
                 f"exact match on {results['settings']['test_dates']} unseen dates  ·  "
                 f"loss after {n} steps: {L[key][-1]:.4f}", "good" if results[key]["accuracy"] >= 0.95 else "neutral")

    c1, c2, c3 = st.columns([2, 1, 1])
    upto = c1.slider("Show the curve up to step", min(10, n), n, n, key="upto")
    window = c2.select_slider("Smoothing (steps)", [1, 5, 10, 20, 50], value=20,
                              help="Average of the last N steps. 1 shows the raw loss of every batch.")
    yscale = c3.radio("Loss axis", ["log", "linear"], horizontal=True)
    mark = st.slider("Inspect step", 1, upto, upto, key="mark")

    fig, ax = plt.subplots(figsize=(9, 4.2), dpi=130)
    for key, color in (("basic", GREY), ("attention", BLUE)):
        v = L[key][:upto]
        xs = range(1, upto + 1)
        ax.plot(xs, v, color=color, linewidth=0.8, alpha=0.25)
        ax.plot(xs, smooth(v, window), color=color, linewidth=2.4, label=NAMES[key])
        ax.scatter([mark], [smooth(L[key], window)[mark - 1]], color=color, s=36, zorder=5)
        ax.annotate(f"{smooth(L[key], window)[mark - 1]:.4f}", (mark, smooth(L[key], window)[mark - 1]),
                    textcoords="offset points", xytext=(-8, -16 if key == "attention" else 9), ha="right",
                    fontsize=9, color=color, fontweight="bold",
                    bbox=dict(boxstyle="round,pad=0.2", fc="white", ec=color, lw=0.6))
    ax.axvline(mark, color="#9aa5b1", linestyle=":", linewidth=1.2)
    ax.set_yscale(yscale)
    ax.set_xlim(0, upto + max(1, upto * 0.02))
    ax.grid(True, which="major", color="#e4e7eb", linewidth=0.8)
    if yscale == "log":
        ax.grid(True, which="minor", color="#f0f2f4", linewidth=0.5)
    ax.set_xlabel("Training step (one step = one batch of 64 dates)")
    ax.set_ylabel("Loss per token" + (" (log scale)" if yscale == "log" else ""))
    ax.set_title(f"Loss per token over the first {upto} training steps", fontsize=11, loc="left")
    ax.legend(frameon=False, loc="upper right")
    clean(ax)
    fig.tight_layout()
    show(fig)

    lb, la = smooth(L["basic"], window)[mark - 1], smooth(L["attention"], window)[mark - 1]
    d1, d2, d3 = st.columns(3)
    with d1:
        card(f"Step {mark}: without attention", f"{lb:.4f}", f"loss per token (average of {window})", "neutral")
    with d2:
        card(f"Step {mark}: with attention", f"{la:.4f}", f"loss per token (average of {window})", "neutral")
    with d3:
        ratio = lb / la if la > 0 else float("inf")
        card("Attention vs no attention", f"{ratio:.1f}x lower" if ratio >= 1 else f"{1 / ratio:.1f}x higher",
             f"at step {mark}", "good" if ratio >= 1 else "bad")

    thr_rows = []
    for thr in (1.0, 0.1, 0.01):
        sb, sa = first_below(smooth(L["basic"], 20), thr), first_below(smooth(L["attention"], 20), thr)
        thr_rows.append({"Loss falls below": thr,
                         "Without attention (step)": sb if sb else "not reached",
                         "With attention (step)": sa if sa else "not reached"})
    st.markdown("##### How fast does each model learn?")
    st.dataframe(pd.DataFrame(thr_rows), hide_index=True, width="stretch")
    st.caption("Steps needed before the smoothed loss (20 steps) first drops below each value. "
               "Both models can reach 100% on unseen dates; attention mainly gets there in fewer steps.")

    with st.expander("Show the numbers"):
        marks = sorted({m for m in (1, 100, 500, n) if m <= n})
        st.dataframe(pd.DataFrame([{
            "Model": NAMES[key],
            **{f"Loss, step {m}": f"{L[key][m - 1]:.4f}" for m in marks},
            "Exact match": f"{100 * results[key]['accuracy']:.0f}%",
            "Parameters": f"{results[key]['parameters']:,}",
        } for key in ("basic", "attention")]), hide_index=True, width="stretch")
    with st.expander("Train again from scratch"):
        st.write("Retrains both models (seed 0, under a minute) and gives the same numbers.")
        if st.button("Retrain both models"):
            st.session_state.pop("custom", None)
            retrain()
