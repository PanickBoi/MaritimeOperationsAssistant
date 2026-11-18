"""Extraction accuracy on the labelled samples. Uses whatever LLM provider is configured, else the offline extractor.

Run:  python -m tests.eval_extraction
"""
import json
import tempfile
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
os.environ.setdefault("MARITIME_DB", os.path.join(tempfile.mkdtemp(), "eval.db"))

import ai  # noqa: E402
import database as db  # noqa: E402


def same(a, b):
    if isinstance(b, (int, float)) and a is not None:
        return abs(float(a) - float(b)) < 1e-6
    return str(a or "").strip().lower() == str(b).strip().lower()


def main():
    db.init_db()
    labels = json.loads((ROOT / "tests" / "labels.json").read_text())
    total = correct = 0
    print(f"Extraction method: {ai.provider_label()}\n")
    for fname, spec in labels.items():
        text = (ROOT / "sample_data" / fname).read_text(encoding="utf-8")
        rec = ai.extract_record(text, spec["type"])["record"]
        for field, gold in spec["gold"].items():
            ok = same(rec.get(field), gold)
            total, correct = total + 1, correct + ok
            print(f"{'PASS' if ok else 'FAIL'}  {fname:42s} {field:15s} got={rec.get(field)!r} expected={gold!r}")
    print(f"\nField accuracy: {correct}/{total} = {100 * correct / total:.0f}%")
    return correct == total


if __name__ == "__main__":
    raise SystemExit(0 if main() else 1)
