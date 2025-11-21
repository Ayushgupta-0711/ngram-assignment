import random
from collections import defaultdict, Counter
import re


class TrigramLanguageModel:
    def __init__(self, unk_threshold=2):
        self.unk_threshold = unk_threshold
        self.vocab = set()
        self.counts = defaultdict(lambda: defaultdict(Counter))
        self.probs = defaultdict(lambda: defaultdict(dict))

    # -------------------------------------------------------
    # 1. CLEANING + TOKENIZATION
    # -------------------------------------------------------
    def clean_text(self, text):
        text = text.lower()
        text = re.sub(r"[^a-zA-Z0-9\s\.!?]", " ", text)
        text = re.sub(r"\s+", " ", text)

        # Split into sentences
        sentences = re.split(r"[.!?]", text)
        cleaned = []

        for s in sentences:
            s = s.strip()
            if not s:
                continue
            tokens = s.split()
            cleaned.append(tokens)

        return cleaned

    # -------------------------------------------------------
    # 2. BUILD VOCAB + HANDLE UNKNOWN WORDS
    # -------------------------------------------------------
    def build_vocab(self, sentences):
        freq = Counter(word for sent in sentences for word in sent)
        self.vocab = {w for w, c in freq.items() if c >= self.unk_threshold}
        self.vocab.add("<UNK>")

    def replace_unk(self, sentences):
        new_sents = []
        for sent in sentences:
            new_sents.append([w if w in self.vocab else "<UNK>" for w in sent])
        return new_sents

    # -------------------------------------------------------
    # 3. TRAIN / FIT MODEL
    # -------------------------------------------------------
    def fit(self, raw_text):

        # Clean text
        sentences = self.clean_text(raw_text)

        # Build vocab
        self.build_vocab(sentences)

        # Replace unknowns
        sentences = self.replace_unk(sentences)

        # Pad sentences
        padded = []
        for s in sentences:
            padded.append(["<s>", "<s>"] + s + ["</s>"])

        # Count trigrams
        for sent in padded:
            for i in range(len(sent) - 2):
                w1, w2, w3 = sent[i], sent[i+1], sent[i+2]
                self.counts[w1][w2][w3] += 1

        # Convert counts to probabilities
        for w1 in self.counts:
            for w2 in self.counts[w1]:
                total = sum(self.counts[w1][w2].values())
                for w3, c in self.counts[w1][w2].items():
                    self.probs[w1][w2][w3] = c / total

    # -------------------------------------------------------
    # 4. PROBABILISTIC SAMPLING
    # -------------------------------------------------------
    def sample_next(self, w1, w2):
        """Sample next word from trigram distribution P(w3 | w1, w2)."""

        if w1 not in self.probs or w2 not in self.probs[w1]:
            return "<UNK>"

        words = list(self.probs[w1][w2].keys())
        weights = list(self.probs[w1][w2].values())

        return random.choices(words, weights=weights)[0]

    # -------------------------------------------------------
    # 5. GENERATE TEXT
    # -------------------------------------------------------
    def generate(self, max_words=50):
        w1, w2 = "<s>", "<s>"
        output = []

        for _ in range(max_words):
            w3 = self.sample_next(w1, w2)
            if w3 == "</s>":
                break
            output.append(w3)
            w1, w2 = w2, w3

        return " ".join(output)
