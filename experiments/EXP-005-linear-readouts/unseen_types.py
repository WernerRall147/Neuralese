"""EXP-005 supplement: which held-out tokens have a type that never occurs in training?

    python experiments/EXP-005-linear-readouts/unseen_types.py > experiments/EXP-005-linear-readouts/unseen-types.md

Uses the same text, chunks and split as run.py, and only the tokenizer's output. A token
begins a word if its text starts with a non-letter (usually a space) or follows a token
that ends in one; it ends a word if the next token begins one.
"""

import collections
import importlib.util
import sys
from pathlib import Path

spec = importlib.util.spec_from_file_location("exp005", Path(__file__).with_name("run.py"))
exp = importlib.util.module_from_spec(spec)
spec.loader.exec_module(exp)


def main():
    sys.stdout.reconfigure(encoding="utf-8", errors="backslashreplace")
    engine = exp.load_engine(exp.DEFAULT_MODEL, exp.DEFAULT_REVISION)
    _, body = exp.book("alice")
    _, chunks = exp.split_chunks(engine, body)
    n_test = max(1, round(len(chunks) * exp.TEST_FRACTION))
    train, test = chunks[:-n_test], chunks[-n_test:]
    seen = {token for chunk in train for token in chunk[1:]}
    text = engine.token_text

    def starts_word(chunk, position):
        return not text(chunk[position])[:1].isalpha() or not text(chunk[position - 1])[-1:].isalpha()

    kinds, types = collections.Counter(), collections.Counter()
    for chunk in test:
        for position in range(1, len(chunk)):
            token = chunk[position]
            if token in seen:
                continue
            types[token] += 1
            ends = position + 1 == len(chunk) or not text(chunk[position + 1])[:1].isalpha()
            if starts_word(chunk, position):
                kinds["single-token word" if ends else "first piece of a longer word"] += 1
            else:
                kinds["later piece of a word"] += 1
    total = sum(types.values())
    print(f"# EXP-005 supplement: unseen token types in held-out Alice ({engine.name})\n")
    print(f"{len(test) * (exp.CHUNK - 1)} held-out positions; {total} of them ({len(types)} types) "
          "hold a token type that never occurs in the training chunks.\n")
    print("| kind | positions | share |\n|---|---:|---:|")
    for kind in ("single-token word", "first piece of a longer word", "later piece of a word"):
        print(f"| {kind} | {kinds[kind]} | {kinds[kind] / total:.0%} |")
    print("\nMost frequent unseen types:\n")
    print("| token | positions |\n|---|---:|")
    for token, count in types.most_common(20):
        shown = text(token).replace("|", "\\|")
        print(f"| `{shown}` | {count} |")
    print()


if __name__ == "__main__":
    main()
