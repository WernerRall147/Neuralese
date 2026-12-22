"""Build the Neuralese website into a static folder for GitHub Pages.

    python site/build.py              # writes _site/
    python site/build.py --serve      # builds, then serves http://127.0.0.1:8000/

Standard library only. The site itself is plain HTML, CSS and JavaScript in site/. This
script copies it, adds the screenshots from docs/assets/ and the committed experiment
data, and writes data/site.json: the findings and open problems (read from their index
tables), the data manifest and build provenance. Every number on the site therefore comes
from the repository, and adding a finding or an atlas model updates the site.
"""

import argparse
import functools
import http.server
import json
import os
import posixpath
import re
import shutil
import subprocess
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SITE = ROOT / "site"
SCREENSHOTS = ROOT / "docs" / "assets"
CALIBRATION = ROOT / "experiments" / "EXP-008-listener-calibration" / "results.json"
MARKER = ".neuralese-site"
SKIP = ("build.py", "README.md", "__pycache__")
DATA = {
    "atlas": "experiments/EXP-004-atlas/*.json",
    "linear_readouts": "experiments/EXP-005-linear-readouts/results.json",
    "dictionary": "dictionary/*.json",
    "dictionary_experiment": "experiments/EXP-006-dictionary/results.json",
    "hidden_card": "experiments/EXP-007-hidden-card/results.json",
    "open_reconstruction": "experiments/EXP-009-open-reconstruction/results.json",
    "derived_concepts": "experiments/EXP-010-derived-concepts/results.json",
    "packet_reuse": "experiments/EXP-011-packet-reuse/results.json",
    "use_calibration": "experiments/EXP-012-use-calibration/results.json",
    "written_calibration": "experiments/EXP-012-use-calibration/calibration.json",
    "injection_control": "experiments/EXP-013-injection-control/results.json",
}
DEFAULT_REPOSITORY = "WernerRall147/Neuralese"
REPOSITORY = re.compile(r"^[A-Za-z0-9][\w.-]*/[\w.-]+$")
LINK = re.compile(r"\[([^\]]+)\]\(([^)\s]+)\)")
CELL = re.compile(r"(?<!\\)\|")


def table_rows(path):
    """The cells of each body row of the first Markdown table in ``path``."""
    rows, started = [], False
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.startswith("|"):
            cells = [cell.strip().replace("\\|", "|") for cell in CELL.split(line.strip())[1:-1]]
            if started and not set("".join(cells)) <= set("-: "):
                rows.append(cells)
            started = True
        elif rows:
            break
    return rows


def resolve(base, target):
    return posixpath.normpath(posixpath.join(base, target))


def plain(markdown):
    return LINK.sub(r"\1", markdown).replace("`", "").replace("**", "")


def findings():
    items = []
    for cells in table_rows(ROOT / "findings" / "README.md"):
        match = LINK.search(cells[0]) if len(cells) == 4 else None
        if not match or not cells[2].isdigit():
            raise SystemExit(f"Unexpected row in findings/README.md: {cells}")
        items.append({
            "id": match.group(1), "path": resolve("findings", match.group(2)),
            "title": plain(cells[1]), "level": int(cells[2]),
            "experiments": [{"id": text, "path": resolve("findings", target)}
                            for text, target in LINK.findall(cells[3])],
        })
    return items


def problem_status(path):
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.startswith("| **Status** |"):
            return plain(line.split("|")[2].strip())
    return ""


def problems():
    items = []
    for cells in table_rows(ROOT / "problems" / "README.md"):
        match = LINK.search(cells[0]) if len(cells) == 4 else None
        if not match:
            raise SystemExit(f"Unexpected row in problems/README.md: {cells}")
        path = resolve("problems", match.group(2))
        status = problem_status(ROOT / path)
        items.append({
            "id": match.group(1), "path": path, "title": plain(cells[1]),
            "difficulty": cells[2], "compute": cells[3],
            "status": re.split(r"[:·(]", status)[0].strip() or "Open",
            "good_first": "good first" in status.lower(),
        })
    return items


def git(*args):
    try:
        result = subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True,
                                timeout=10, check=True)
    except (OSError, subprocess.SubprocessError):
        return None
    return result.stdout.strip()


def provenance():
    repository = os.environ.get("GITHUB_REPOSITORY", "")
    if not REPOSITORY.match(repository):
        repository = DEFAULT_REPOSITORY
    commit = os.environ.get("GITHUB_SHA") or git("rev-parse", "HEAD")
    return {
        "repository": repository,
        "commit": commit if commit and re.fullmatch(r"[0-9a-f]{40}", commit) else None,
        "local_changes": bool(git("status", "--porcelain")) if not os.environ.get("GITHUB_SHA") else False,
        "built_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
    }


def build(out):
    """Write the site to ``out``; refuse to touch a folder this script did not create."""
    out = Path(out).resolve()
    if out in (ROOT, SITE) or out in ROOT.parents or SITE in out.parents:
        raise SystemExit(f"Refusing to build into {out}")
    if out.exists():
        if any(out.iterdir()) and not (out / MARKER).exists():
            raise SystemExit(f"{out} exists and was not created by site/build.py; choose another --out")
        shutil.rmtree(out)
    shutil.copytree(SITE, out, ignore=shutil.ignore_patterns(*SKIP))
    (out / MARKER).write_text("Built by site/build.py; safe to delete.\n", encoding="utf-8")
    shots = out / "assets" / "screenshots"
    shots.mkdir(parents=True, exist_ok=True)
    for image in sorted(SCREENSHOTS.glob("*.png")):
        shutil.copy2(image, shots / image.name)
    manifest = {}
    for key, pattern in DATA.items():
        sources = sorted(ROOT.glob(pattern))
        if not sources:
            raise SystemExit(f"No files match {pattern}")
        manifest[key] = []
        for source in sources:
            relative = source.relative_to(ROOT).as_posix()
            target = out / "data" / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, target)
            manifest[key].append(f"data/{relative}")
    site = {"build": provenance(), "findings": findings(), "problems": problems(), "data": manifest}
    if CALIBRATION.is_file():
        results = json.loads(CALIBRATION.read_bytes())
        site["listener_calibration"] = {"protocol": results["provenance"]["protocol"], "summary": results["summary"]}
        order_path = CALIBRATION.with_name("order.json")
        if order_path.is_file():
            probe = json.loads(order_path.read_bytes())
            site["listener_calibration"]["order"] = {
                model: {name: {**entry["scores"], "vocabulary": entry["full_vocabulary"]["scores"]}
                    for name, entry in prompts.items()}
                for model, prompts in probe["models"].items()
            }
            selected = results["summary"]["selected"]
            for model, prompts in probe["models"].items():
                trials = prompts[selected]["full_vocabulary"]["trials"]
                misses = Counter(row["top_token"] for row in trials if row["top_id"] != row["target_id"])
                if misses:
                    token, count = misses.most_common(1)[0]
                    site["listener_calibration"]["order"][model][selected]["common_miss"] = {
                        "token": token, "count": count,
                    }
    (out / "data" / "site.json").write_text(json.dumps(site, indent=1, ensure_ascii=False) + "\n",
                                            encoding="utf-8")
    return site


class Handler(http.server.SimpleHTTPRequestHandler):
    # Python reads MIME types from the Windows registry, which can map .js to text/plain.
    extensions_map = {**http.server.SimpleHTTPRequestHandler.extensions_map,
                      ".js": "text/javascript", ".json": "application/json",
                      ".css": "text/css", ".svg": "image/svg+xml", ".png": "image/png"}

    def log_message(self, *args):
        pass


def serve(out, host, port):
    handler = functools.partial(Handler, directory=str(out))
    with http.server.ThreadingHTTPServer((host, port), handler) as server:
        print(f"Serving {out} at http://{host}:{server.server_address[1]}/ (Ctrl+C to stop)", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", default=str(ROOT / "_site"), help="Output folder (default: _site)")
    parser.add_argument("--serve", action="store_true", help="Serve the built site locally")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    site = build(args.out)
    print(f"Built {args.out}: {len(site['findings'])} findings, {len(site['problems'])} open problems, "
          f"{sum(len(files) for files in site['data'].values())} data files.", flush=True)
    if args.serve:
        serve(Path(args.out).resolve(), args.host, args.port)


if __name__ == "__main__":
    main()
