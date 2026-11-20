"""Field-level extraction accuracy on 14 labelled documents (clean, messy, Greek, PDF, injection, missing data).

Uses whichever LLM provider is configured, otherwise the offline rule-based extractor.
Run:  python -m tests.eval_extraction            (add --quiet for the summary only)
"""
import json
import os
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
os.environ.setdefault("MARITIME_DB", os.path.join(tempfile.mkdtemp(), "eval.db"))

import pymupdf  # noqa: E402

import ai  # noqa: E402
import database as db  # noqa: E402


def read_doc(path):
    if path.suffix == ".pdf":
        with pymupdf.open(path) as d:
            return "\n".join(p.get_text() for p in d)
    return path.read_text(encoding="utf-8")


def same(got, gold):
    if gold is None:
        return got is None or got == ""
    if isinstance(gold, (int, float)):
        return got is not None and abs(float(got) - float(gold)) < 1e-6
    return str(got or "").strip().lower() == str(gold).strip().lower()


def run(verbose=True):
    """Returns (correct, total, per_document, guard_ok, guard_total)."""
    db.init_db()
    labels = json.loads((ROOT / "tests" / "labels.json").read_text(encoding="utf-8"))
    total = correct = guard_ok = guard_total = 0
    per_doc = {}
    for fname, spec in labels.items():
        out = ai.extract_record(read_doc(ROOT / "tests" / "eval_docs" / fname), spec["type"])
        c = t = 0
        for field, gold in spec["gold"].items():
            ok = same(out["record"].get(field), gold)
            c, t = c + ok, t + 1
            if verbose and not ok:
                print(f"  MISS  {fname:36s} {field:15s} got={out['record'].get(field)!r} expected={gold!r}")
        if spec.get("expect_warning"):
            guard_total += 1
            hit = any(spec["expect_warning"] in w for w in out["warnings"])
            guard_ok += hit
            if verbose and not hit:
                print(f"  MISS  {fname:36s} expected a warning containing {spec['expect_warning']!r}")
        per_doc[fname] = (c, t)
        correct, total = correct + c, total + t
    return correct, total, per_doc, guard_ok, guard_total


if __name__ == "__main__":
    quiet = "--quiet" in sys.argv
    print(f"Extraction method: {ai.provider_label()}\n")
    c, t, per_doc, gok, gt = run(verbose=not quiet)
    if not quiet:
        print()
        for f, (a, b) in per_doc.items():
            print(f"{'OK  ' if a == b else 'PART'} {f:38s} {a}/{b}")
    print(f"\nField accuracy: {c}/{t} = {100 * c / t:.0f}%   |   safety warnings raised: {gok}/{gt}")
