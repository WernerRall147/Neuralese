"""Neuralese Lab: capture, transcribe, and communicate with model representations.

Two evidence sources are supported, and they are never presented interchangeably:

* Probability transcripts (``transcript``, ``client``): per-token log-probabilities
  returned by OpenAI-compatible or Ollama endpoints. Standard library only.
* Layer transcripts (``engine``, ``lens``, ``communicate``): residual-stream hidden
  states of a small open-weight model run locally with numpy. Requires the
  optional ``local`` extra (numpy and tokenizers).

All readouts are model-specific measurements, not literal thoughts or intent.
"""
