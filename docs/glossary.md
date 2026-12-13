# Glossary

**Neuralese.** The continuous "language" of neural networks. Originally, the learned
vector messages of reinforcement-learning agents
([Andreas et al., 2017](https://aclanthology.org/P17-1022/)). Here, also the hidden
states that language models compute internally, and vectors they may exchange instead of
words.

**Residual stream / hidden state.** The vector a transformer carries for each token
position from layer to layer. "State `l`" is the residual stream after block `l`; state
`0` is the input embedding. SmolLM2-135M has 31 states of 576 numbers per token.

**Layer transcript.** A layer-by-layer reading of the residual stream, here mostly with
the logit lens.

**Logit lens.** Applying the model's final normalization and unembedding to an
intermediate state, to ask "what would the model predict if it stopped here?". It needs no
training, but it is biased in early layers
([F-002](../findings/F-002-logit-lens-reads-late.md)).

**Tuned lens / linear shortcut.** Trained per-layer maps that translate an intermediate
state into the final layer's space before applying the unembedding. A linear shortcut is
fitted in closed form by least squares
([F-012](../findings/F-012-linear-shortcut-reads-early.md)); a tuned lens is trained to
match the final distribution ([P-001](../problems/P-001-tuned-lenses.md)).

**Linear probe / control probe.** A linear map trained to read one property, such as the
current token, from a layer's states. A control probe is trained on a deliberately
meaningless version of the same task, such as randomly reassigned tokens, to show how much a
probe of that size can achieve by memorization alone
([F-013](../findings/F-013-identity-linearly-decodable-in-illegible-band.md)).

**Probability transcript.** The per-token log-probabilities ("logprobs") of a generation
and its top alternatives. This is all that hosted APIs expose.

**Entropy lower bound.** The uncertainty of a token's distribution computed from only the
visible top-k alternatives, with the unseen probability mass treated as a single outcome.

**Branch point.** A generated token whose top alternative had probability below 0.5, or
where the chosen token was not the top one: a place where the model was torn.

**Superposition text.** A rendering of a probability transcript that writes
`{chosen|alternative|alternative}` at each branch point.

**Patchscope / verbalization.** Patching a vector into a different prompt, such as
`cat -> cat`, `1135 -> 1135`, `hello -> hello`, `x ->`, so that the model itself says what
the vector is ([Patchscopes](https://arxiv.org/abs/2401.06102)). The answer is
*self-reported* behaviour.

**Illegible band.** The layers where neither the logit lens nor self-verbalization
recovers much: about 18–23 in SmolLM2-135M
([F-005](../findings/F-005-self-verbalization-outlasts-projection.md)), and from 0.56–0.67
of the depth in all four atlas models
([F-011](../findings/F-011-atlas-patterns-generalize.md)). Linear probes still read it
([F-013](../findings/F-013-identity-linearly-decodable-in-illegible-band.md)).

**Relative depth.** A layer's index divided by the model's number of layers, used to
compare models of different depths.

**Packet.** The lab's wire format for neuralese (`neuralese-packet/1`). It holds residual
vectors plus the model name, layer and SHA-256 fingerprint of the weights, as JSON or as a
compact `NL1:` string.

**Weights fingerprint.** A SHA-256 over the hashes of the model's weight files. Vectors are
only comparable between identical weights, so the lab refuses packets whose fingerprint
does not match.

**Concept algebra / composition.** Building a vector by adding and subtracting concept
vectors, for example `king - man + woman`. The expressions are parsed, never evaluated as
code.

**Injection.** Replacing (or adding to) the residual state at one position of a prompt
with a chosen vector, then comparing the model's continuation with a placeholder-only
baseline.

**Neuralese Dictionary / entry.** A versioned list of neuralese words
([`dictionary/`](../dictionary/README.md)). An entry is one headword's vector at one layer
of one model, with a gloss, target words and behavioural evidence. Its status is
*validated*, *partial* or *failed* ([F-014](../findings/F-014-dictionary-words-steer-like-the-word.md)).

**Carrier context / context mean.** A carrier is a short left context, such as "I saw the",
that a word is appended to. The dictionary's vector for a word is its residual state
averaged over 8 carriers, which keeps the word and dilutes each context.

**Lift.** How much a vector raises the probability of its target words, against the
placeholder, in bits. +1 bit means twice as likely. It is compared with random vectors of
the same norm.

**Fidelity.** How close a vector's behaviour comes to the written word's: 1 −
KL(written ‖ vector) / KL(written ‖ placeholder). 1 means identical; 0 means no better than
the placeholder.

**Behavioural decoding.** Reading a vector by what it does: the candidate word whose written
form gives the next-token distributions closest to the vector's (lowest mean KL). It is a
single-model, next-token version of belief matching
([F-015](../findings/F-015-word-vectors-stop-working-in-the-band.md)).

**Attention sink / massive activations.** A position, often the first, that collects
attention and carries a few extremely large activations
([F-004](../findings/F-004-position-zero-attention-sink.md)).

**Anisotropy.** The tendency of hidden states to point in similar directions, so that
cosine similarity between unrelated tokens is high
([F-003](../findings/F-003-projection-fails-after-layer-0.md)).

**Belief matching.** Andreas et al.'s criterion for translation: two messages mean the same
thing if they induce the same beliefs in a listener
([P-003](../problems/P-003-belief-matching-benchmark.md)).

**Latent communication.** Agents exchanging vectors such as embeddings, hidden states or
KV caches instead of text ([P-005](../problems/P-005-latent-agent-messages.md)).

**Evidence level.** How strongly a claim is supported, from 0 (observation) to 4 (causal).
See the [evidence standard](evidence-standard.md).
