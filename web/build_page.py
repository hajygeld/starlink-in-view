"""Inline skycalc.js into the page so the published page runs exactly the code
that web/test_skycalc.mjs checks against the kernel.

    python web/build_page.py
"""
from pathlib import Path

here = Path(__file__).resolve().parent
src = (here / "page.src.html").read_text(encoding="utf-8")
lib = (here / "skycalc.js").read_text(encoding="utf-8").replace("export class ", "class ").replace("export function ", "function ")
assert "/*SKYCALC*/" in src
import sys
out = Path(sys.argv[1]) if len(sys.argv) > 1 else here / "index.html"
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(src.replace("/*SKYCALC*/", lib), encoding="utf-8")
print("web/index.html", len(src) + len(lib), "bytes")
