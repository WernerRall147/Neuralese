# Research background: what neuralese is, and how this project reads it

Reviewed 2026-12-10; references 51–54 added and checked 2026-12-11. Citations were opened
and checked during that review. Venues marked "per arXiv" come from the arXiv comment field
only. Our own measurements are in [`findings/`](../findings/README.md), and the methods'
claim boundaries are in the [evidence standard](evidence-standard.md).

## 1. What "neuralese" means

### The original sense

Reinforcement-learning agents that communicate through continuous, differentiable channels
develop vector "messages" that nobody designed. Examples are DIAL/RIAL [2] and CommNet [3];
the CommNet authors note these are only "in some cases" interpretable. Andreas, Dragan and
Klein named such messages *neuralese* and translated them without parallel data [1]:

- **Criterion:** a vector message *z* and a sentence *z′* mean the same thing if they induce
  the same beliefs about the world in a listener.
- **Rule:** choose tr(z) = argmin over z′ of E[KL(β(z) ‖ β(z′))], where β is the listener's
  posterior over the speaker's hidden state.
- **Requirement:** a grounded world and a listener model. No such benchmark exists yet for
  language-model neuralese; see [P-003](../problems/P-003-belief-matching-benchmark.md).

### The modern sense

The word now also covers continuous computation inside and between large language models:

- **Neuralese recurrence.** The AI 2027 scenario describes feeding the residual stream back
  into the model as a high-dimensional chain of thought [6].
- **Latent reasoning.** Coconut implements this by using the last hidden state as the next
  input embedding [7], and recurrent-depth models iterate a block at test time [11].
- **Latent communication.** Agents can exchange:
  - probability-weighted token embeddings (CIPHER [8]);
  - raw activations [9];
  - KV caches (Cache-to-Cache [12]);
  - shared latent working memory (LatentMAS [13]);
  - compressed hidden states (Interlat [14]).

  For surveys see [42].

### Why it matters

The chain-of-thought monitorability position paper warns that latent reasoning models
"might not need to verbalize any of their thoughts". They would then lose the safety
visibility that text reasoning provides [16]. Even meaningless filler tokens can carry
hidden computation [15]. Tools that read continuous representations, even imperfectly, are
one way to keep some visibility. They are also the first step toward agents and people
understanding each other's ways of communicating.

## 2. What can be observed, and from where

| Source | What it exposes | Lab feature |
|---|---|---|
| Hosted APIs (OpenAI, Azure OpenAI) | Per-token `logprobs` plus at most 20 `top_logprobs`; none for reasoning models; no hidden states [43, 44] | Probability transcripts |
| Local servers (Ollama ≥ 0.12.11, llama.cpp, Docker Model Runner, vLLM) | The same logprobs, capped at 20. llama.cpp also offers final-layer embeddings [45–48] | Probability transcripts |
| Open weights run by the lab's engine (SmolLM2, Qwen2.5, Qwen3) | Every residual-stream state, which can also be patched | Layer transcripts, profiles, packets, injection |
| Internals of closed models | Not observable from outside. Published work on them is done by their developers [28, 31] | None |

For the question "can I see what an assistant is thinking?", the answer for hosted models
is no. The project measures what is measurable:

- the logprobs that APIs expose ([F-009](../findings/F-009-no-runtime-exposes-hidden-states.md));
- the complete internal state of small open models of the same kind (decoder-only
  transformers).

## 3. Methods and their scientific basis

### 3.1 Probability transcripts (API mode)

For each generated token the transcript reports:

- **p**, the probability of the chosen token;
- **surprisal**, −log₂ p;
- **visible mass**, the total probability of the top-k alternatives;
- **an entropy lower bound**, H ≥ −Σ pᵢ log pᵢ − r log r, where r is the unseen mass;
- **branch points**, where the top alternative had p < 0.5 or the chosen token was not the
  top one.

The superposition text writes `{chosen|alternative|…}` at each branch point.

This is the distribution that CIPHER turns into a message, the expectation Σ p(v)·E[v] over
token embeddings [8], and that Soft Thinking uses as a "concept token" [10]. Models fed such
mixtures largely follow the top-1 token [10b]. So logprobs are evidence about the output
distribution, not hidden thoughts.

OpenAI reports a sentinel log-probability of −9999 when a sampled token falls outside the
top 20 [43]. The lab flags those tokens and excludes them from perplexity. Logprobs also
depend on the serving backend
([F-008](../findings/F-008-runtime-backend-changes-transcripts.md)).

### 3.2 Layer transcripts: the logit lens

The logit lens applies the model's final norm and unembedding to an intermediate residual
state [17]: "if the model stopped here, what would it say next?". It needs no training, but
it is a biased probe:

- Belrose et al. document failures on BLOOM, GPT-Neo and OPT-125M, and representational
  drift across layers. They propose trained "tuned lenses" [18].
- Wendler et al. use the logit lens to find input-space, concept-space and output-space
  phases in Llama-2 [22].
- Feed-forward layers promote concepts in vocabulary space [23], which is why projecting
  through the unembedding works at all.

In SmolLM2-135M the logit lens is uninformative until about layer 24 of 30
([F-002](../findings/F-002-logit-lens-reads-late.md)). It reads equally late, from 0.79–0.88
of the depth, in three more models from two families
([F-011](../findings/F-011-atlas-patterns-generalize.md)).

Linear shortcuts [51], one affine map per layer fitted in closed form, close most of the
gap in KL divergence. Yet the final decision still forms late, in the last third of the
network ([F-012](../findings/F-012-linear-shortcut-reads-early.md)).

### 3.3 Layer profiles

`neuralese-lab profile` measures, per layer:

- the median cosine rank of the *current* token among input embeddings;
- the median logit-lens rank of the *actual next* token;
- agreement with the final layer, entropy and KL;
- residual norms;
- anisotropy.

Two published phenomena appear directly in SmolLM2:

- **Anisotropy** [24, 25] makes nearest-embedding decoding fail from the first layer on
  ([F-003](../findings/F-003-projection-fails-after-layer-0.md)).
- **Massive activations and attention sinks** [26, 27] appear on the first token
  ([F-004](../findings/F-004-position-zero-attention-sink.md)).

### 3.4 Reading vectors back

`neuralese-lab decode` gives three readings of every vector:

1. **Nearest input embedding**, by cosine. This is lossy. Learned soft prompts project to
   tight per-token clusters but to little interpretable text overall [29]. Continuous
   prompts can solve a task while projecting to arbitrary text ("prompt waywardness") [30].
2. **Logit lens**: what the vector predicts next.
3. **Verbalization by the model itself**, a Patchscope [19] with a few-shot token-identity
   target prompt of the form "tok₁ → tok₁; tok₂ → tok₂; …". The lab uses `cat -> cat`,
   `1135 -> 1135`, `hello -> hello`, then a placeholder whose residual state is replaced by
   the vector at its own layer. SelfIE uses the same placeholder idea [20].

The model reads its own neuralese far better than projection does, until an "illegible
band" in the last third of the network
([F-005](../findings/F-005-self-verbalization-outlasts-projection.md)). The band appears in
all four atlas models ([F-011](../findings/F-011-atlas-patterns-generalize.md)).

The band is not empty. Linear probes [52], checked against a control task [53], still
decode the current token there for familiar token types, though not for types the probe
never saw ([F-013](../findings/F-013-identity-linearly-decodable-in-illegible-band.md)). That
partly resembles the early "token erasure" reported for multi-token words [54].

Generative readouts can confabulate, or reflect the reader's knowledge rather than the
target's internals [33, 34], so treat verbalizations as hypotheses.

A fourth reader uses the model without asking it anything: **behavioural decoding**
(`neuralese.lab.behaviour`). The vector replaces a placeholder in 20 sentences, and the
reading is the written word whose next-token distributions are closest to the vector's
(lowest mean KL). It is a single-model, next-token version of the belief-matching idea
behind "translating neuralese" [1]. It names context-averaged word vectors through layer 16
of SmolLM2-135M, and a little deeper than verbalization, but it also fails in the band
([F-015](../findings/F-015-word-vectors-stop-working-in-the-band.md)).

#### What the hidden-card experiments measure

The [hidden-card task](../experiments/EXP-007-hidden-card/README.md) separates three questions:

1. **Recovery:** does an observer name the target from the message and the three cards?
2. **Choice:** does the listener rank the target above the other two cards?
3. **Substitution:** if we replace the packet with the observer's English guess, how much
  does the listener's distribution over the cards change? We measure KL from the packet
  distribution to the English distribution in bits. Even a wrong guess can score well
  if it reproduces the listener's mistake.

*Measured.* In [F-016](../findings/F-016-reading-is-not-listening.md), the dictionary
reader recovered 660/660 layer-8 targets, but the SmolLM2 listener chose 242/660. With
the literal English label it chose just 118/660. [EXP-008](../experiments/EXP-008-listener-calibration/README.md)
selected a copy prompt on separate words, checked it on fresh labels and replayed the
same scenes. English rose to 658/660 on SmolLM2 and 660/660 on Qwen2.5. Both scored
660/660 with the layer-8 packet.

*Measured, exploratory.* With the copy prompt on the fresh labels, SmolLM2 ranked the
target first among the three cards in 180/180 trials, but first in the entire vocabulary
in only 56/180. All 124 other top tokens were the last example's answer, `blue`.
Qwen2.5 scored 179/180 and 170/180 respectively. See [F-017](../findings/F-017-listener-prompt.md)
for the order controls and [raw diagnostics](../experiments/EXP-008-listener-calibration/order.json).

*Interpreted.* The listener prompt accounts for much of the apparent channel difference
on this task. The trials reuse the same labels and messages. Neither a three-way choice
nor an exact next-token match establishes unrestricted translation.

#### Removing the answer list

*Measured.* [EXP-009](../experiments/EXP-009-open-reconstruction/README.md) used a
separate English-only calibration to select one listener for both checkpoints.
It compared five channels on held-out single-token words, scoring the exact next
token, the first complete word and KL to the English response across the full
vocabulary. The expected embedding also used the full sender vocabulary. Nothing
was normalized over an answer list. A layer-8 residual recovered the exact token
in 21 to 23 of 24 cases per model and context with the selected listener. Both
controls scored zero. See [F-018](../findings/F-018-open-reconstruction.md).

*Interpreted.* Matching the English distribution and recovering the target can
diverge. With the alternate `red`, `blue` examples, SmolLM2 often matched a
wrong English output. The separate historical example swaps did not support
the prediction that both changes would redirect most errors to the last answer.

### 3.5 Writing neuralese: concept algebra and injection

`neuralese-lab compose` parses expressions such as `king - man + woman` without evaluating
code. It builds the vector:

- **at layer 0**, from input embeddings, averaging multi-token phrases;
- **at deeper layers**, from the last-token residual of "The word …".

The result is read back as in §3.4, or *injected*: it replaces the residual state at a
prompt's `{}` position, and the continuation is compared with a placeholder-only baseline.

- **Analogies.** "King − Man + Woman ≈ Queen" is the classic word-vector result [32].
  Standard analogy code silently excludes the inputs, which flatters results [35]; the lab
  reports both ([F-006](../findings/F-006-analogy-exclusion-effect.md)).
- **Injection** reveals content that every static readout misses, at depths where the
  vector no longer resembles any token
  ([F-007](../findings/F-007-injection-reveals-hidden-content.md)).
- **A dictionary of words.** Averaging a word's residual state over 8 carrier contexts gives
  a better vector than "The word …" alone. Such vectors make the model behave like the word
  in new sentences through layer 16 of SmolLM2-135M, against random vectors of the same
  norm. The first 90 entries are the Neuralese Dictionary
  ([F-014](../findings/F-014-dictionary-words-steer-like-the-word.md),
  [`dictionary/`](../dictionary/README.md)).

**Why the lab measures behaviour instead of asking the model what it "noticed".**

- In Anthropic's concept-injection study, Claude Opus 4.1 named an injected concept on only
  about 20% of trials at the best settings [28].
- In small models, yes/no self-reports are confounded by steering-induced "yes" bias, and
  Llama-3.2-1B is at or below chance [36].
- Controlled tests are an open problem
  ([P-006](../problems/P-006-honest-introspection.md)).

Related steering work includes activation addition [37] and representation engineering
[38]. Trained activation verbalizers (LatentQA [21], Activation Oracles [39] and natural
language autoencoders [31]) go further, but need training and, so far, models of 7B
parameters or more.

### 3.6 Packets: a wire format for neuralese

A `neuralese-packet/1` holds residual vectors plus the model name, layer and a SHA-256
fingerprint of the weights. Vectors are float16, or float32 when values exceed the float16
range. A packet travels as JSON or as a compact `NL1:` string of about 1.5 kB per token for
a 576-dimensional model.

Decoding refuses packets from different weights. Same-family activation exchange improves
multi-agent tasks [9], but crossing models needs learned or derived maps, such as C2C's
projector [12] or LatentMAS's W_a ≈ W_out⁺W_in [13]
([P-004](../problems/P-004-cross-model-packets.md)).

## 4. The engine and the runtimes

All layer-level findings depend on the lab's numpy engine (about 300 lines for the
`llama`, `qwen2` and `qwen3` architectures). It is validated against the official ONNX
export and against Ollama
([F-001](../findings/F-001-engine-matches-reference-runtimes.md)).

What other runtimes expose, and how they behave on the reference laptop, is recorded in:

- [F-008](../findings/F-008-runtime-backend-changes-transcripts.md): backends change
  logprobs;
- [F-009](../findings/F-009-no-runtime-exposes-hidden-states.md): no runtime exposes
  hidden states;
- [F-010](../findings/F-010-blas-threads.md): CPU threading.

## References

1. J. Andreas, A. Dragan, D. Klein. *Translating Neuralese.* ACL 2017, pp. 232–242. arXiv:1704.06960. https://aclanthology.org/P17-1022/
2. J. Foerster, I. A. Assael, N. de Freitas, S. Whiteson. *Learning to Communicate with Deep Multi-Agent Reinforcement Learning.* NeurIPS 2016. arXiv:1605.06676.
3. S. Sukhbaatar, A. Szlam, R. Fergus. *Learning Multiagent Communication with Backpropagation.* NeurIPS 2016. arXiv:1605.07736.
4. A. Lazaridou, A. Peysakhovich, M. Baroni. *Multi-Agent Cooperation and the Emergence of (Natural) Language.* ICLR 2017 (per arXiv). arXiv:1612.07182.
5. A. Lazaridou, M. Baroni. *Emergent Multi-Agent Communication in the Deep Learning Era.* arXiv:2006.02419 (2020).
6. D. Kokotajlo, S. Alexander, T. Larsen, E. Lifland, R. Dean. *AI 2027.* 2025. https://ai-2027.com/
7. S. Hao et al. *Training Large Language Models to Reason in a Continuous Latent Space (Coconut).* COLM 2025 (per arXiv). arXiv:2412.06769.
8. C. Pham et al. *Let Models Speak Ciphers: Multiagent Debate through Embeddings.* ICLR 2024. arXiv:2310.06272.
9. V. Ramesh, K. Li. *Communicating Activations Between Language Model Agents.* ICML 2025, PMLR 267. arXiv:2501.14082.
10. Z. Zhang et al. *Soft Thinking: Unlocking the Reasoning Potential of LLMs in Continuous Concept Space.* arXiv:2505.15778 (2025). [10b] J. Wu et al. *LLMs are Single-threaded Reasoners: Demystifying the Working Mechanism of Soft Thinking.* arXiv:2508.03440 (2025).
11. J. Geiping et al. *Scaling up Test-Time Compute with Latent Reasoning: A Recurrent Depth Approach.* NeurIPS 2025. arXiv:2502.05171.
12. T. Fu et al. *Cache-to-Cache: Direct Semantic Communication Between Large Language Models.* ICLR 2026. arXiv:2510.03215.
13. J. Zou et al. *Latent Collaboration in Multi-Agent Systems (LatentMAS).* ICML 2026 (per arXiv). arXiv:2511.20639.
14. Z. Du et al. *Enabling Agents to Communicate Entirely in Latent Space.* ACL 2026 (per arXiv). arXiv:2511.09149.
15. J. Pfau, W. Merrill, S. R. Bowman. *Let's Think Dot by Dot: Hidden Computation in Transformer Language Models.* arXiv:2404.15758 (2024).
16. T. Korbak et al. *Chain of Thought Monitorability: A New and Fragile Opportunity for AI Safety.* arXiv:2507.11473 (2025).
17. nostalgebraist. *interpreting GPT: the logit lens.* LessWrong, 2020. https://www.lesswrong.com/posts/AcKRB8wDpdaN6v6ru/interpreting-gpt-the-logit-lens
18. N. Belrose et al. *Eliciting Latent Predictions from Transformers with the Tuned Lens.* arXiv:2303.08112.
19. A. Ghandeharioun et al. *Patchscopes: A Unifying Framework for Inspecting Hidden Representations of Language Models.* ICML 2024. arXiv:2401.06102.
20. H. Chen, C. Vondrick, C. Mao. *SelfIE: Self-Interpretation of Large Language Model Embeddings.* ICML 2024. arXiv:2403.10949.
21. A. Pan, L. Chen, J. Steinhardt. *LatentQA: Teaching LLMs to Decode Activations Into Natural Language.* ICLR 2026. arXiv:2412.08686.
22. C. Wendler et al. *Do Llamas Work in English? On the Latent Language of Multilingual Transformers.* ACL 2024. arXiv:2402.10588.
23. M. Geva et al. *Transformer Feed-Forward Layers Build Predictions by Promoting Concepts in the Vocabulary Space.* EMNLP 2022. arXiv:2203.14680.
24. K. Ethayarajh. *How Contextual are Contextualized Word Representations?* EMNLP 2019. arXiv:1909.00512.
25. W. Timkey, M. van Schijndel. *All Bark and No Bite: Rogue Dimensions in Transformer Language Models Obscure Representational Quality.* EMNLP 2021 (per arXiv). arXiv:2109.04404.
26. M. Sun, X. Chen, J. Z. Kolter, Z. Liu. *Massive Activations in Large Language Models.* arXiv:2402.17762 (2024).
27. G. Xiao, Y. Tian, B. Chen, S. Han, M. Lewis. *Efficient Streaming Language Models with Attention Sinks.* arXiv:2309.17453 (2023).
28. J. Lindsey. *Emergent Introspective Awareness in Large Language Models.* Anthropic, 2025. https://transformer-circuits.pub/2025/introspection/index.html
29. B. Lester, R. Al-Rfou, N. Constant. *The Power of Scale for Parameter-Efficient Prompt Tuning.* EMNLP 2021. arXiv:2104.08691.
30. D. Khashabi et al. *Prompt Waywardness: The Curious Case of Discretized Interpretation of Continuous Prompts.* NAACL 2022. arXiv:2112.08348.
31. K. Fraser-Taliente et al. *Natural Language Autoencoders.* Anthropic, 2026. https://transformer-circuits.pub/2026/nla/
32. T. Mikolov, W. Yih, G. Zweig. *Linguistic Regularities in Continuous Space Word Representations.* NAACL 2013. https://aclanthology.org/N13-1090/
33. M. Li et al. *Do Activation Verbalization Methods Convey Privileged Information?* ICML 2026 (per arXiv). arXiv:2509.13316.
34. J. Bauer et al. *Building Better Activation Oracles.* arXiv:2606.02609 (2026).
35. M. Nissim, R. van Noord, R. van der Goot. *Fair is Better than Sensational: Man is to Doctor as Woman is to Doctor.* Computational Linguistics 46(2), 2020. arXiv:1905.09866.
36. E. Hahami et al. *Introspection Fine-Tuning (IFT): Training Small LLMs to Introspect.* arXiv:2607.14111 (2026).
37. A. M. Turner et al. *Steering Language Models With Activation Engineering (ActAdd).* arXiv:2308.10248.
38. A. Zou et al. *Representation Engineering: A Top-Down Approach to AI Transparency.* arXiv:2310.01405.
39. A. Karvonen et al. *Activation Oracles: Training and Evaluating LLMs as General-Purpose Activation Explainers.* arXiv:2512.15674 (2025).
40. H. Cunningham et al. *Sparse Autoencoders Find Highly Interpretable Features in Language Models.* ICLR 2024. arXiv:2309.08600.
41. T. Bricken et al. *Towards Monosemanticity.* Anthropic, 2023; A. Templeton et al. *Scaling Monosemanticity.* Anthropic, 2024; N. Elhage et al. *Toy Models of Superposition.* arXiv:2209.10652.
42. Y. Liu. *Beyond Tokens: A Unified Framework for Latent Communication in LLM-Based Multi-Agent Systems.* arXiv:2606.05711 (2026). R.-J. Zhu et al. *A Survey on Latent Reasoning.* arXiv:2507.06203 (2025).
43. OpenAI API specification: `logprobs`, `top_logprobs` (0–20) and response shape. https://github.com/openai/openai-openapi ; reasoning models omit logprobs: https://developers.openai.com/api/docs/guides/latest-model.md
44. Azure OpenAI reasoning models (no `logprobs`/`top_logprobs`). https://learn.microsoft.com/en-us/azure/ai-foundry/openai/how-to/reasoning
45. Ollama v0.12.11 release notes (logprobs). https://github.com/ollama/ollama/releases/tag/v0.12.11 ; https://docs.ollama.com/api/generate
46. llama.cpp server documentation (`n_probs`, OpenAI-compatible logprobs, embeddings). https://github.com/ggml-org/llama.cpp/tree/master/tools/server
47. Docker Model Runner documentation. https://docs.docker.com/ai/model-runner/
48. vLLM OpenAI-compatible server (logprobs, `max_logprobs` = 20, `--enable-prompt-embeds`). https://docs.vllm.ai/
49. Foundry Local REST reference. https://learn.microsoft.com/en-us/azure/foundry-local/reference/reference-rest
50. Lemonade Server OpenAI API documentation. https://github.com/lemonade-sdk/lemonade/blob/main/docs/api/openai.md ; AMD Ryzen AI LLM overview: https://ryzenai.docs.amd.com/en/latest/llm/overview.html
51. A. Yom Din, T. Karidi, L. Choshen, M. Geva. *Jump to Conclusions: Short-Cutting Transformers With Linear Transformations.* LREC-COLING 2024. arXiv:2303.09435.
52. G. Alain, Y. Bengio. *Understanding intermediate layers using linear classifier probes.* arXiv:1610.01644 (2016).
53. J. Hewitt, P. Liang. *Designing and Interpreting Probes with Control Tasks.* arXiv:1909.03368 (2019).
54. S. Feucht, D. Atkinson, B. Wallace, D. Bau. *Token Erasure as a Footprint of Implicit Vocabulary Items in LLMs.* arXiv:2406.20086 (2024).
