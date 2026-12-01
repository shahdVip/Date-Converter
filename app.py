"""
Interactive demo for the report "Sequence-to-Sequence Models and Attention".
Run with:  streamlit run app.py
"""
import matplotlib
import pandas as pd
import streamlit as st

matplotlib.use("Agg")
import matplotlib.pyplot as plt

import core

BLUE, GREY, ORANGE = "#2b5c8a", "#8a8a8a", "#c8692f"
NAMES = {"basic": "Without attention", "attention": "With attention"}

st.set_page_config(page_title="Seq2Seq date converter", layout="wide")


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

# ---------------------------------------------------------------------------
# header and sidebar
# ---------------------------------------------------------------------------
st.title("Sequence-to-Sequence Models and Attention")
st.caption("Running example of the report: converting \"25 November 2026\" into \"2026-11-25\" "
           "with a GRU encoder-decoder, with and without attention.")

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
    st.write(f"**Understood as:** {date.day} {core.MONTHS[date.month - 1]} {date.year}")
    st.write(f"**Expected output:** `{date.isoformat()}`")
    if date in get_test_dates():
        st.success("This date was never seen during training.")
    else:
        st.info("This date was part of the training data.")

    st.divider()
    st.header("About")
    s = results["settings"]
    st.write(
        f"Both models are GRU encoder-decoders (embedding {s['emb_dim']}, hidden size {s['hid_dim']}). "
        f"They were trained for {s['steps']} steps (batch {s['batch']}, Adam, teacher forcing, gradient "
        f"clipping at {s['clip']}) on {s['train_dates']:,} dates and tested on {s['test_dates']} unseen dates.")
    st.caption("Report sections: encoder-decoder and context vector (3.1, 3.2), teacher forcing (3.3), "
               "greedy and beam search (3.4), attention (5).")

basic, attn = models["basic"], models["attention"]

tab_convert, tab_calc, tab_decode, tab_train = st.tabs(
    ["Convert a date", "Step-by-step calculations", "Greedy vs beam search", "Training and results"])

# ---------------------------------------------------------------------------
# Tab 1: convert
# ---------------------------------------------------------------------------
with tab_convert:
    st.subheader("Both models, same input")
    cols = st.columns(2, gap="large")
    for col, key in zip(cols, ("basic", "attention")):
        text_out, tokens, attention = core.convert(models[key], date)
        with col:
            st.markdown(f"#### {NAMES[key]}")
            st.markdown("**Input tokens:** " + " ".join(f"`{t}`" for t in core.src_tokens(date)))
            st.markdown("**Output tokens:** " + " ".join(f"`{t}`" for t in tokens))
            if text_out == date.isoformat():
                st.success(f"Output: **{text_out}**  (correct)")
            else:
                st.error(f"Output: **{text_out}**  (expected {date.isoformat()})")
            if attention is not None:
                st.caption("Attention weights: each row is one output token and sums to 1.")
                show(heatmap(attention, tokens, core.src_tokens(date)), fixed=True)
            else:
                st.info("The decoder only receives the context vector c = h4 (the last encoder state), "
                        "so there are no attention weights to show.")
    st.markdown(
        "**How to read the heatmap.** For the output token \"11\" the model puts its weight on \"November\", "
        "and for \"25\" on the input \"25\", which is the reordering the task needs. The year and the "
        "separators mostly look at the end-of-sequence token, because the recurrent encoder has already "
        "read the whole input by then.")

# ---------------------------------------------------------------------------
# Tab 2: calculations
# ---------------------------------------------------------------------------
with tab_calc:
    c1, c2 = st.columns(2)
    key = c1.radio("Model", list(NAMES), format_func=NAMES.get, horizontal=True, key="calc_model")
    mode = c2.radio("Decoder input", ["Ground truth (teacher forcing, training)",
                                      "Its own previous prediction (inference)"], key="calc_mode")
    teacher = mode.startswith("Ground")
    tr = core.trace(models[key], date, teacher_forcing=teacher)

    # --- encoder -----------------------------------------------------------
    st.subheader("1. Encoder: hidden states and the context vector")
    left, right = st.columns([3, 2], gap="large")
    with left:
        H = tr["encoder_states"]
        fig, ax = plt.subplots(figsize=(7, 2.2), dpi=150)
        im = ax.imshow(H, cmap="RdBu_r", vmin=-1, vmax=1, aspect="auto")
        ax.set_yticks(range(4), [f"h{i + 1}  ({t})" for i, t in enumerate(tr["src_tokens"])])
        ax.set_xlabel("The 64 numbers of each hidden state")
        fig.colorbar(im, ax=ax, fraction=0.025, pad=0.02)
        fig.tight_layout()
        show(fig)
    with right:
        st.write("The encoder reads the four input tokens one at a time and updates its hidden state "
                 "after each one, which gives h1 to h4.")
        st.write("**Context vector:** c = h4, the last row. First values: "
                 + ", ".join(f"{v:.2f}" for v in H[-1][:6]) + ", ...")
        if key == "basic":
            st.write("This single vector is everything the decoder is told about the date.")
        else:
            st.write("With attention the decoder can also look at h1 to h4 at every step.")

    # --- decoder -----------------------------------------------------------
    st.subheader("2. Decoder: probabilities and loss at each step")
    rows = tr["rows"]
    table = pd.DataFrame({
        "Step": [r["step"] for r in rows],
        "Decoder input": [r["decoder_input"] for r in rows],
        "Target": [r["target"] for r in rows],
        "P(target)": [f"{r['p_target']:.4f}" for r in rows],
        "-ln P(target)": [f"{r['nll']:.4f}" for r in rows],
        "Model's choice": [r["choice"] for r in rows],
        "P(choice)": [f"{r['p_choice']:.4f}" for r in rows],
        "Top 3 candidates": ["   ".join(f"{t} ({p:.3f})" for t, p in r["top3"]) for r in rows],
    })
    st.dataframe(table, hide_index=True, width="stretch")
    product = 1.0
    for r in rows:
        product *= r["p_target"]
    total = sum(r["nll"] for r in rows)
    m1, m2, m3 = st.columns(3)
    m1.metric("Probability of the whole target", f"{product:.4f}")
    m2.metric("Loss (sum of -ln P)", f"{total:.4f}")
    m3.metric("Loss per token", f"{total / len(rows):.4f}")
    st.latex(r"L = -\sum_t \log p(y_t \mid y_{<t}, x)")
    st.caption("This is the same calculation as Table 1 of the report, with the real probabilities of the "
               "trained model instead of illustrative ones. A trained model is very sure of every token, "
               "so the loss is close to zero.")

    # --- attention detail --------------------------------------------------
    if key == "attention":
        st.subheader("3. Attention at one output step")
        labels = [f"{r['step']}: {r['target']}" for r in rows]
        pick = st.select_slider("Output token", options=labels, value=labels[2])
        t = labels.index(pick)
        weights, scores = tr["attention"][t], tr["scores"][t]
        a, b = st.columns([2, 3], gap="large")
        with a:
            st.dataframe(pd.DataFrame({
                "Input token": tr["src_tokens"],
                "Score (h_i . s_t)": [f"{v:.2f}" for v in scores],
                "Weight (softmax)": [f"{v:.4f}" for v in weights],
            }), hide_index=True, width="stretch")
        with b:
            fig, ax = plt.subplots(figsize=(5, 2.2), dpi=150)
            ax.bar(range(4), weights, color=BLUE)
            ax.set_xticks(range(4), [f"h{i + 1}\n{t_}" for i, t_ in enumerate(tr["src_tokens"])])
            ax.set_ylim(0, 1.05)
            ax.set_ylabel("Attention weight")
            clean(ax)
            fig.tight_layout()
            show(fig)
        terms = " + ".join(f"{w:.2f}·h{i + 1}" for i, w in enumerate(weights))
        st.markdown(f"**Context vector for this step:** c = {terms}")
        st.caption("Steps: dot-product scores of the decoder state with every encoder state, softmax to get "
                   "the weights, weighted sum of the encoder states (Luong et al., 2015).")

# ---------------------------------------------------------------------------
# Tab 3: greedy vs beam search
# ---------------------------------------------------------------------------
with tab_decode:
    c1, c2 = st.columns(2)
    key = c1.radio("Model", list(NAMES), format_func=NAMES.get, horizontal=True, key="beam_model")
    k = c2.slider("Beam size k", 1, 4, 2)
    steps = core.beam_search(models[key], date, k)
    records = []
    for i, cands in enumerate(steps, start=1):
        for rank, (seq, prob) in enumerate(cands, start=1):
            records.append({"Step": i, "Rank": rank, "Candidate sequence": seq,
                            "Cumulative probability": f"{prob:.4f}"})
    st.dataframe(pd.DataFrame(records), hide_index=True, width="stretch", height=35 * (len(records) + 1) + 3)
    greedy = core.convert(models[key], date)[0]
    best = steps[-1][0][0].replace(" <eos>", "").replace(" ", "")
    st.write(f"**Greedy decoding:** `{greedy}`      **Beam search (k={k}), best candidate:** `{best}`")
    st.caption("At every step the beam keeps the k most probable partial sequences. The trained model puts "
               "almost all of its probability on one token at each step, so beam search and greedy "
               "decoding agree here. The report's Section 3.4 table uses illustrative probabilities to show "
               "a case where they differ.")

# ---------------------------------------------------------------------------
# Tab 4: training and results
# ---------------------------------------------------------------------------
with tab_train:
    st.subheader("Training loss")
    fig, ax = plt.subplots(figsize=(8, 3.8), dpi=150)
    for key, color in (("basic", GREY), ("attention", BLUE)):
        v = results[key]["loss"]
        smooth = [sum(v[max(0, i - 19):i + 1]) / len(v[max(0, i - 19):i + 1]) for i in range(len(v))]
        ax.plot(range(1, len(v) + 1), smooth, color=color, linewidth=2, label=NAMES[key])
    ax.set_yscale("log")
    ax.set_xlabel("Training step")
    ax.set_ylabel("Loss per token (log scale)")
    ax.legend(frameon=False)
    clean(ax)
    fig.tight_layout()
    show(fig)
    st.caption("Smoothed over 20 steps.")

    st.subheader("Results")
    marks = (1, 100, 500, results["settings"]["steps"])
    table = pd.DataFrame([{
        "Model": NAMES[key],
        **{f"Loss, step {m}": f"{results[key]['loss'][m - 1]:.4f}" for m in marks},
        f"Exact match on {results['settings']['test_dates']} unseen dates": f"{100 * results[key]['accuracy']:.0f}%",
        "Parameters": f"{results[key]['parameters']:,}",
    } for key in ("basic", "attention")])
    st.dataframe(table, hide_index=True, width="stretch")
    st.markdown(
        "Both models convert every unseen date correctly, so on a task this short attention does not "
        "improve the final answer. It makes the model learn faster, because the decoder can reach the "
        "right input token directly. A date has only four input tokens, so one context vector can still "
        "hold all of the information; the bottleneck only becomes a limit for longer inputs.")

    with st.expander("Train again from scratch"):
        st.write("Retrains both models with the settings above (seed 0), which takes under a minute "
                 "and reproduces the same numbers.")
        if st.button("Retrain both models"):
            retrain()
