"""Build the deployable copy of the showcase for a static host (GitHub Pages).

    python scripts/publish_showcase.py [--out out/site] [--noindex]

Copies showcase/ (pages, figures, data and the replay assets written by
scripts/build_replay_assets.py) to --out, ready to push to the Pages
repository as is:

* links that leave the showcase folder (../docs/..., ../viewer/...) point at
  files the site does not carry; they become plain <code> paths;
* --noindex adds <meta name="robots" content="noindex">, so search engines do
  not list the pages (anyone with the link still opens them);
* .nojekyll is written, so GitHub serves every file untouched.

A .git folder already in --out is kept, so the copy can live inside a clone
of the Pages repository; everything else there is replaced.
"""
import argparse
import re
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "showcase"
OUTSIDE_LINK = re.compile(r'<a href="\.\./([^"]+)">[^<]*</a>')
GITHUB_FILE_LIMIT = 50 * 2**20          # GitHub warns above 50 MB, refuses above 100 MB


def build(out: Path, noindex: bool) -> None:
    if not (SRC / "replay" / "bundle.json").exists():
        sys.exit("showcase/replay/ is missing: run scripts/build_replay_assets.py first")
    out.mkdir(parents=True, exist_ok=True)
    for p in out.iterdir():                                   # keep the clone's .git
        if p.name == ".git":
            continue
        shutil.rmtree(p) if p.is_dir() else p.unlink()
    for p in SRC.iterdir():
        dst = out / p.name
        shutil.copytree(p, dst) if p.is_dir() else shutil.copy2(p, dst)

    for page in sorted(out.glob("*.html")):
        s = page.read_text(encoding="utf-8")
        s = OUTSIDE_LINK.sub(lambda m: f"<code>{m.group(1)}</code>", s)
        if noindex and 'name="robots"' not in s:
            s = s.replace('<meta charset="utf-8">',
                          '<meta charset="utf-8">\n<meta name="robots" content="noindex">', 1)
        page.write_text(s, encoding="utf-8")
    (out / ".nojekyll").write_text("")

    # Nothing served may point outside the site.
    bad = [f"{p.relative_to(out)}: {m}"
           for p in out.rglob("*") if p.suffix in (".html", ".js", ".css")
           for m in re.findall(r'(?:href|src)="\.\./[^"]*"', p.read_text(encoding="utf-8"))]
    if bad:
        sys.exit("links leave the site:\n  " + "\n  ".join(bad))
    files = [p for p in out.rglob("*") if p.is_file() and ".git" not in p.relative_to(out).parts]
    big = [p for p in files if p.stat().st_size > GITHUB_FILE_LIMIT]
    if big:
        sys.exit("files too large for GitHub: " + ", ".join(str(p) for p in big))
    total = sum(p.stat().st_size for p in files)
    print(f"{out}: {len(files)} files, {total / 2**20:.1f} MB"
          f"{', noindex' if noindex else ''}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, default=ROOT / "out" / "site")
    ap.add_argument("--noindex", action="store_true", help="ask search engines not to list the pages")
    a = ap.parse_args()
    build(a.out.resolve(), a.noindex)
