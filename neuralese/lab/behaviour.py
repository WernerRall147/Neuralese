"""Behavioural tests for neuralese vectors.

A vector is put into sentences in place of a placeholder token, and the model's next-token
distribution at the end of each sentence is compared with two references: the same sentence
with the placeholder (no information about the slot) and with a word written in the slot.
A vector that makes the model behave as the word does carries that word in a form the
model itself reads, whatever static readouts say about it.

* lift: how much the vector raises words related to its meaning (target words), in bits;
* fidelity: how close its behaviour comes to the written word's, on a 0 (placeholder) to
  1 (indistinguishable) scale;
* behavioural decoding: the candidate word whose written form behaves most like the vector.

Each comparison is a next-token distribution at the end of a fixed template, so results are
deterministic. A template's text before the slot runs once and is reused from its KV cache.
"""

import math

import numpy as np

from .engine import Cache, log_softmax

LN2 = math.log(2)
PLACEHOLDER = " x"
MAX_TEMPLATE_CHARS = 2000


def split_template(template):
    """Split ``"text before {} text after"`` at its one slot, which must follow a space."""
    if (not isinstance(template, str) or len(template) > MAX_TEMPLATE_CHARS
            or template.count("{}") != 1 or " {}" not in template):
        raise ValueError("A template needs exactly one {} slot, written after a space")
    prefix, suffix = template.split(" {}")
    if not prefix.strip():
        raise ValueError("A template needs text before its slot")
    return prefix, suffix


def single_token(engine, word, what="word"):
    """The one token for ``word`` written after a space. Words that split are refused,
    because one vector stands for one position."""
    if not isinstance(word, str) or not word.strip() or len(word) > 100:
        raise ValueError(f"The {what} must be nonempty text")
    ids = engine.tokenizer.encode(word if word.startswith(" ") else " " + word, special=False)
    if len(ids) != 1:
        raise ValueError(f"The {what} {word.strip()!r} is {len(ids)} tokens for {engine.name}; "
                         "use a word that is a single token")
    return ids[0]


class Templates:
    """Sentences with one ``' {}'`` slot, tokenized, with each prefix computed once."""

    def __init__(self, engine, templates, placeholder=PLACEHOLDER):
        self.engine = engine
        self.templates = list(templates)
        if not self.templates:
            raise ValueError("At least one template is needed")
        self.placeholder = single_token(engine, placeholder, "placeholder")
        self._prepared = []
        for template in self.templates:
            prefix, suffix = split_template(template)
            cache = Cache(engine.n_layers)
            engine.forward(engine.encode(prefix), cache=cache, logits=None)
            self._prepared.append((cache, engine.tokenizer.encode(suffix, special=False) if suffix else []))
        self._baseline = None

    def __len__(self):
        return len(self._prepared)

    def _run(self, index, token, vector=None, layer=None):
        cache, suffix = self._prepared[index]
        branch = Cache(self.engine.n_layers)  # Forward replaces cache entries; never mutates them.
        branch.keys, branch.values, branch.length = list(cache.keys), list(cache.values), cache.length
        patches = None
        if vector is not None:
            patches = {layer: {branch.length: (np.asarray(vector, dtype=np.float32), "replace")}}
        logits = self.engine.forward([token, *suffix], cache=branch, patches=patches).logits
        return log_softmax(logits.astype(np.float64))

    def written(self, token):
        """Next-token log-probabilities (templates x vocabulary) with ``token`` in the slot."""
        return np.stack([self._run(i, token) for i in range(len(self))])

    def baseline(self):
        """The same with the placeholder: the sentences without information about the slot."""
        if self._baseline is None:
            self._baseline = self.written(self.placeholder)
        return self._baseline

    def injected(self, vector, layer):
        """The same with ``vector`` replacing the placeholder's residual state at ``layer``."""
        if isinstance(layer, bool) or not isinstance(layer, int) or not 0 <= layer <= self.engine.n_layers:
            raise ValueError(f"layer must be between 0 and {self.engine.n_layers}")
        vector = np.asarray(vector, dtype=np.float32)
        if vector.shape != (self.engine.d_model,) or not np.all(np.isfinite(vector)):
            raise ValueError(f"A vector for {self.engine.name} has {self.engine.d_model} finite values")
        return np.stack([self._run(i, self.placeholder, vector, layer) for i in range(len(self))])


def context_states(engine, token, carriers):
    """The token's residual state at every layer (layers + 1, d_model), averaged over contexts.

    Each carrier is a left context with the token appended. Averaging keeps what the states
    share, the word, and dilutes what each context adds. At layer 0 every carrier gives the
    token embedding, so the average is exactly that embedding.
    """
    if not carriers:
        raise ValueError("At least one carrier context is needed")
    states = [engine.forward(engine.encode(carrier) + [token], collect=True, logits=None).states[:, -1]
              for carrier in carriers]
    return np.mean(states, axis=0, dtype=np.float64).astype(np.float32)


def kl_bits(p, q):
    """KL(P || Q) per template, in bits, from log-probabilities."""
    return np.sum(np.exp(p) * (p - q), axis=-1) / LN2


def set_logprob_bits(logprobs, tokens):
    """log2 of the probability that the next token is any of ``tokens``, per template."""
    return np.logaddexp.reduce(logprobs[..., list(tokens)], axis=-1) / LN2


def lift_bits(logprobs, baseline, tokens):
    """Mean change over templates, in bits, of the probability of ``tokens`` against the
    baseline. +1 bit means the target words became twice as likely."""
    return float(np.mean(set_logprob_bits(logprobs, tokens) - set_logprob_bits(baseline, tokens)))


def fidelity(written, injected, baseline):
    """1 - KL(written || injected) / KL(written || baseline), each averaged over templates.

    1 means the vector behaves exactly like the written word, 0 no better than the
    placeholder, and below 0 worse than saying nothing.
    """
    reference = float(np.mean(kl_bits(written, baseline)))
    if reference <= 0:
        return float("nan")
    return 1.0 - float(np.mean(kl_bits(written, injected))) / reference


def random_vectors(vector, count, seed):
    """``count`` random directions scaled to the norm of ``vector``: a matched-norm control."""
    vector = np.asarray(vector, dtype=np.float64)
    directions = np.random.default_rng(seed).standard_normal((count, vector.size))
    directions /= np.linalg.norm(directions, axis=1, keepdims=True)
    return (directions * np.linalg.norm(vector)).astype(np.float32)


def specificity_rank(lifts, word):
    """1 + the number of other meanings whose lift is at least ``word``'s: rank 1 means its own
    target words rise strictly more than any other's. Ties count against it, so a vector that
    changes nothing (every lift 0) is never called specific."""
    own = lifts[word]
    return 1 + sum(value >= own for name, value in lifts.items() if name != word)


def most_lifted(lifts):
    """The meaning whose target words rise most, or None when several tie for first."""
    best = max(lifts.values())
    leaders = [name for name, value in lifts.items() if value == best]
    return leaders[0] if len(leaders) == 1 else None


class Vocabulary:
    """Written references for behavioural decoding.

    For every candidate word it keeps the next-token distribution of every template with the
    word written in the slot, so that any vector's behaviour can be matched against all of
    them. Memory: templates x candidates x vocabulary float32 values (about 390 MB for 20
    templates, 100 candidates and SmolLM2's 49,152 tokens).
    """

    def __init__(self, words, probs, plogp):
        self.words = list(words)
        self.probs = probs  # (templates, words, vocab) float32 probabilities
        self.plogp = np.asarray(plogp, dtype=np.float64)  # (templates, words): sum p log p, nats
        if (len(self.words) != len(set(self.words)) or self.probs.shape[:2] != self.plogp.shape
                or self.probs.shape[1] != len(self.words)):
            raise ValueError("Vocabulary words, probabilities and entropies do not match")

    @staticmethod
    def reference(written):
        """The stored form of one word's written log-probabilities: (probs, sum p log p)."""
        probs = np.exp(written)
        return probs.astype(np.float32), np.sum(probs * written, axis=-1)

    @classmethod
    def compute(cls, templates, words, tokens=None):
        tokens = tokens if tokens is not None else [single_token(templates.engine, w) for w in words]
        references = [cls.reference(templates.written(token)) for token in tokens]
        return cls(words, np.stack([r[0] for r in references], axis=1),
                   np.stack([r[1] for r in references], axis=1))

    def kl_bits(self, logprobs):
        """Mean KL(written word || behaviour) over templates for every candidate, in bits."""
        logprobs = np.asarray(logprobs, dtype=np.float32)
        cross = np.stack([self.probs[t] @ logprobs[t] for t in range(len(logprobs))]).astype(np.float64)
        return ((self.plogp - cross) / LN2).mean(axis=0)

    def decode(self, logprobs, top=5):
        """The candidates whose written form behaves most like ``logprobs``, closest first."""
        kl = self.kl_bits(logprobs)
        order = np.argsort(kl, kind="stable")
        return [{"word": self.words[i], "kl_bits": float(kl[i])} for i in order[:top]], kl

    def rank(self, logprobs, word):
        """1-based rank of ``word`` among the candidates (1 = behaves most like it)."""
        kl = self.kl_bits(logprobs)
        own = kl[self.words.index(word)]
        return 1 + int(np.sum(kl < own))


def evaluate(templates, vector, layer, token, targets, *, controls=10, seed=0, word=None,
             others=None, vocabulary=None, verbal=True):
    """All behavioural evidence that ``vector`` at ``layer`` stands for the word ``token``.

    targets: token ids of words its meaning predicts, for the steering lift (P-011).
    controls: random vectors of the same norm, run through the same templates.
    others: {word: target token ids} for every competing meaning, including ``word``
        itself; the vector should raise its own targets most (specificity).
    vocabulary: candidates for behavioural decoding; it should include ``word``.
    """
    from .communicate import verbalize

    if not targets:
        raise ValueError("At least one target word is needed")
    if isinstance(controls, bool) or not isinstance(controls, int) or controls < 2:
        raise ValueError("At least two random controls are needed")
    vector = np.asarray(vector, dtype=np.float32)
    baseline = templates.baseline()
    written = templates.written(token)
    injected = templates.injected(vector, layer)
    lift = lift_bits(injected, baseline, targets)
    control_lifts, control_fidelity = [], []
    for control in random_vectors(vector, controls, seed):
        run = templates.injected(control, layer)
        control_lifts.append(lift_bits(run, baseline, targets))
        control_fidelity.append(fidelity(written, run, baseline))
    mean, sd = float(np.mean(control_lifts)), float(np.std(control_lifts, ddof=1))
    evidence = {
        "lift_bits": lift,
        "written_lift_bits": lift_bits(written, baseline, targets),
        "z": (lift - mean) / sd if sd > 0 else None,
        "beats_all_controls": bool(lift > max(control_lifts)),
        "controls": {"count": controls, "seed": seed, "lift_mean_bits": mean, "lift_sd_bits": sd,
                     "lift_max_bits": float(max(control_lifts)),
                     "fidelity_mean": float(np.mean(control_fidelity))},
        "fidelity": fidelity(written, injected, baseline),
        "specificity_rank": None, "competitors": None, "most_lifted": None,
        "decoded_as": [], "decoded_rank": None,
    }
    if others:
        lifts = {name: lift_bits(injected, baseline, ids) for name, ids in others.items()}
        evidence.update(specificity_rank=specificity_rank(lifts, word), competitors=len(lifts) - 1,
                        most_lifted=most_lifted(lifts))
    if vocabulary is not None:
        decoded, kl = vocabulary.decode(injected, top=3)
        evidence.update(decoded_as=decoded,
                        decoded_rank=1 + int(np.sum(kl < kl[vocabulary.words.index(word)])))
    engine = templates.engine
    cosine = engine.unit_embeddings() @ (vector / max(float(np.linalg.norm(vector)), 1e-12))
    evidence["nearest_tokens"] = [engine.token_text(int(t)) for t in np.argsort(-cosine)[:3]]
    evidence["verbalized"] = verbalize(engine, vector, layer) if verbal else None
    return evidence
