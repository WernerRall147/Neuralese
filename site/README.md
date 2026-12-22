# The Neuralese website

The source of [wernerrall147.github.io/Neuralese](https://wernerrall147.github.io/Neuralese/).
It is plain HTML, CSS and JavaScript: no framework, no package manager and no build tools.
Every chart and table is drawn from data committed to this repository, so the site cannot
say anything the evidence does not.

## Preview it

```sh
python site/build.py --serve      # http://127.0.0.1:8000/
```

The script needs only the Python standard library. It copies `site/` to `_site/`, adds the
screenshots from `docs/assets/` and the experiment data, and writes `data/site.json`.
Edit a file, rerun the command and reload. Opening `index.html` straight from disk does
not work, because browsers block `fetch` from `file://` pages.

Pushing to `main` runs [`.github/workflows/pages.yml`](../.github/workflows/pages.yml),
which builds the same folder and publishes it with GitHub Pages. Pull requests are
checked by the tests workflow, which also builds the site.

## How it fits together

| Path | What it does |
|---|---|
| `index.html`, `assets/js/home.js` | Home page: screenshots, a live example, the EXP-007 hidden-card replay, findings, atlas and EXP-005 charts, open problems |
| `reconstruction.html`, `assets/js/reconstruction.js` | EXP-009 to EXP-013: written-word, clue-only, object-use, calibrated-use and injection-control replays with packet downloads |
| `playground.html`, `assets/js/playground.js` | Paste and see: examples, paste or upload JSON, or call an API from the browser |
| `dictionary.html`, `assets/js/dictionary.js` | The Neuralese Dictionary: every entry with its evidence and packet, searchable, and EXP-006's depth charts |
| `assets/js/neuralese.js` | The core, with no DOM: a strict JSON parser, transcript analysis and request building, ported from the Python package |
| `assets/js/views.js` | Rendering: token streams, layer heatmaps, layer profiles and SVG charts |
| `assets/css/site.css` | Styles, with the same palette as the lab's web UI |
| `examples/` | Real outputs of the toolkit, with the commands that produced them in `index.json` |
| `build.py` | Builds `_site/` and generates `data/site.json` from `findings/README.md`, `problems/README.md` and `experiments/` |

Data flows in one direction:

- **Findings and problems** come from the index tables in `findings/README.md` and
  `problems/README.md`, with each problem's status read from its header table. Add a row
  there and the site shows it.
- **Charts** read the raw JSON of [EXP-004](../experiments/EXP-004-atlas/README.md) (every
  `*.json` in its folder, so a new atlas model appears automatically),
  [EXP-005](../experiments/EXP-005-linear-readouts/README.md) and
  [EXP-006](../experiments/EXP-006-dictionary/README.md).
- **Dictionary entries** come from every `dictionary/*.json` file. A new word added with
  `neuralese-lab dictionary add` appears on the next build.
- **Hidden-card replay** (`#hidden-card`) reads the committed [EXP-007](../experiments/EXP-007-hidden-card/README.md)
  trial probabilities and messages. The message download wraps the unchanged text or
  `NL1:` packet in a trace-labelled JSON envelope without the answer key. The blank
  control has nothing to download. No model runs in the browser.
- **Listener comparison** (`#listener-calibration`) uses only the prompt protocol and
  summary extracted from the [EXP-008](../experiments/EXP-008-listener-calibration/README.md)
  run by `build.py`. The page keeps calibration and validation separate, with links to
  the full report and raw trials. Those trial arrays are not in the home page manifest.
- **Word recovery** loads the [EXP-009](../experiments/EXP-009-open-reconstruction/README.md)
  results only on the replay page. Model, sender context and target identify a packet;
  changing the listener changes the recorded response, not those bytes. The downloaded
  envelope is assembled in the browser and the target word is not included as metadata.
- **Clue only** (`reconstruction.html?study=clues`) loads [EXP-010](../experiments/EXP-010-derived-concepts/README.md)
  instead. It pairs both descriptions of the same object and compares first words,
  direct-clue successes and controls. Swapped responses and packets use the recorded
  donor index. Downloads have neutral sender and receiver names and no trial metadata.
- **Object use** (`reconstruction.html?study=reuse`) loads only the [EXP-011](../experiments/EXP-011-packet-reuse/README.md)
  replay. The old name, compact wire and wire hash come from the archived EXP-010
  trial. The use answer and the offline use-token ranking are separate. The main
  comparison excludes clues that contain the canonical use word. The earlier
  intervention and literal-key cases are diagnostics. Wire hashes cover the ASCII
  packet string, not the downloaded envelope or the weights.
- **Calibrated use** (`reconstruction.html?study=calibrated`) compares the [EXP-012](../experiments/EXP-012-use-calibration/README.md)
  written-name control with the original packet. The written checkpoint selector
  covers both models, including failed validation. The packet selector contains
  only eligible models. The page fetches the written freeze and the replay on
  demand; changing the written checkpoint cannot change the replayed receiver.
- **Injection** (`reconstruction.html?study=injection`) reads only the [EXP-013](../experiments/EXP-013-injection-control/README.md)
  run. It compares the first words from two capture points at one receiver site.
  Both sites reuse the same source wires. Real, self, random and swapped downloads
  preserve the recorded compact bytes, without the object, use key or trial ID.
  The unrounded compass readouts are diagnostics and have no packet to download.
- **Links** to files point at the exact commit the site was built from.

## Rules

- **Measured, not invented.** Never type a number into the page. Draw it from committed
  data, and link the experiment and finding it came from.
- **Real examples only.** An example must be unedited output of a command, listed with that
  command and its source in `examples/index.json`. Re-serializing to save space is fine.
  Changing values is not.
- **One core, two languages.** `assets/js/neuralese.js` mirrors
  `neuralese/analysis.py` (`parse_json`), `neuralese/lab/transcript.py` and
  `neuralese/lab/client.py`. Change both together. [`tests/test_site.py`](../tests/test_site.py)
  runs the JavaScript in Node and fails on any difference. Python keeps key order, exact
  integers and the difference between `65` and `65.0`, so write parsed JSON back out with
  `NeuraleseCore.stringify`, never `JSON.stringify`.
- **Nothing from third parties.** Every script, style, font and image is served from the
  site itself. There are no analytics, trackers or CDNs. The only outside requests are the
  API calls a visitor starts in the playground, to the endpoint they choose.
- **Keys stay in memory.** Never store an API key: no `localStorage`, cookies or URLs, and
  never put one in the commands or the downloaded evidence. Do not prefill endpoints from
  the URL; that would let a link send someone's key to a stranger.
- **Untrusted text is text.** Render pasted data with `textContent`, never `innerHTML`.
  The Content-Security-Policy in each page forbids inline scripts and styles, so set
  styles through classes or `element.style`.
- **Accessible by default.** Real buttons and tables, labels on every input, keyboard
  access to anything you can click, and a data table behind every chart.

## Common changes

- **A new chart:** add a function in `home.js` that loads data through `data/site.json`
  and calls `NeuraleseViews.lineChart` or `rangeStrip`. If it needs a new data file, add
  the path pattern to `DATA` in `build.py`.
- **A new example:** run the command, save its output in `examples/`, and add an entry to
  `examples/index.json` with the command, the source (runtime, model and revision) and a
  one-sentence description.
- **A new response format:** support it in `neuralese/lab/transcript.py` first, with a
  Python test, then port it to `neuralese.js` and add a case to the parity tests.
- **A new page:** copy the `<head>` of an existing page, including its
  Content-Security-Policy. The build tests check that every local link and asset
  resolves.

## Ideas for contributors

- Render the output of `neuralese-lab decode` and `compose` (packets and concept
  injection) in the playground.
- Compare two transcripts side by side, for example the same prompt on two backends
  ([F-008](../findings/F-008-runtime-backend-changes-transcripts.md)).
- A light theme that follows `prefers-color-scheme`.
- Charts of the position-0 sink from the atlas layer profiles
  ([F-004](../findings/F-004-position-zero-attention-sink.md)).
- Layer transcripts computed in the browser, by porting the numpy engine to WebGPU or
  WebAssembly. This is a hard one; it is related to
  [P-010](../problems/P-010-accelerated-hidden-states.md).

Run `python -m unittest discover -s tests -v` before opening a pull request.
