import streamlit as st
import json
from pathlib import Path
from collections import Counter, defaultdict
import re

# ---------------- Tokenizer ----------------
_WORD_RE = re.compile(r"[A-Za-z0-9']+|[.!?]")

def tokenize(text):
    tokens = _WORD_RE.findall(text)
    return [t.lower() for t in tokens]

def sentences_from_tokens(tokens):
    sents, current = [], []
    for t in tokens:
        if t in (".", "!", "?"):
            if current:
                sents.append(current)
                current = []
        else:
            current.append(t)
    if current:
        sents.append(current)
    return sents


# ---------------- NGram Model ----------------
class NGramModel:
    def __init__(self, n=3):
        self.n = n
        self.vocab = Counter()
        self.ngram_counts = [Counter() for _ in range(n)]
        self.context_counts = [Counter() for _ in range(n)]
        self.total_tokens = 0

    def _add_sentence(self, sent):
        padded = (["<s>"] * (self.n - 1)) + sent + ["</s>"]
        for w in padded:
            if w not in ("<s>", "</s>"):
                self.vocab[w] += 1
                self.total_tokens += 1

        L = len(padded)
        for k in range(1, self.n + 1):
            for i in range(L - k + 1):
                gram = tuple(padded[i:i+k])
                self.ngram_counts[k-1][gram] += 1
                if k > 1:
                    context = gram[:-1]
                    self.context_counts[k-1][context] += 1

    def fit_texts(self, texts):
        for text in texts:
            tokens = tokenize(text)
            for sent in sentences_from_tokens(tokens):
                if sent:
                    self._add_sentence(sent)

    # Prediction
    def _stupid_backoff_scores(self, prefix):
        alpha = 0.4
        prefix_tokens = ["<s>"] * (self.n - 1) + [t.lower() for t in prefix]
        prefix_tokens = prefix_tokens[-(self.n - 1):]

        candidates = set(self.vocab.keys())
        scores = defaultdict(float)

        for backoff_k in range(self.n, 0, -1):
            ctx_len = backoff_k - 1
            if ctx_len == 0:
                total = sum(self.ngram_counts[0].values())
                for w in candidates:
                    scores[w] += (alpha ** (self.n - 1)) * (self.ngram_counts[0][(w,)] / total)
                continue

            context = tuple(prefix_tokens[-ctx_len:])
            context_count = self.context_counts[ctx_len][context]
            if context_count == 0:
                continue

            for w in candidates:
                gram = context + (w,)
                c = self.ngram_counts[ctx_len][gram]
                if c > 0:
                    scores[w] += (alpha ** (self.n - 1 - ctx_len)) * (c / context_count)

        return dict(scores)

    def predict(self, prefix, k=5):
        scores = self._stupid_backoff_scores(prefix)
        items = [(w, s) for w, s in scores.items()]
        items.sort(key=lambda x: x[1], reverse=True)
        return items[:k]


# ---------------- Streamlit UI ----------------
st.set_page_config(page_title="Predictive Text Generator", layout="centered")
st.title("🔮 Predictive Text Generator")
st.write("Type some text and get next-word predictions based on an n-gram model.")

# Upload training file
uploaded_file = st.file_uploader("Upload a text file for training", type=["txt"])

if "model" not in st.session_state:
    st.session_state.model = None

if uploaded_file:
    text = uploaded_file.read().decode("utf-8")
    model = NGramModel(n=3)
    model.fit_texts([text])
    st.session_state.model = model
    st.success("✅ Model trained on uploaded file!")

# Input box
user_input = st.text_input("Enter a sentence:", "")

if st.session_state.model and user_input:
    prefix = tokenize(user_input)
    preds = st.session_state.model.predict(prefix, k=5)
    if preds:
        st.subheader("Predicted Next Words:")
        for i, (w, s) in enumerate(preds, 1):
            st.write(f"**{i}. {w}**  (score: {round(s,4)})")
    else:
        st.warning("No suggestions. Try uploading a bigger training file.")
elif not st.session_state.model:
    st.info("Upload a text file to train the model first.")
