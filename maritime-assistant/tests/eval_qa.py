"""Fact-retrieval accuracy for the Q&A: does the right evidence reach the model for each question?
(This tests the deterministic retrieval step that every answer is grounded in. It needs no LLM.)

Run:  python -m tests.eval_qa
"""
import os
import tempfile

os.environ.setdefault("MARITIME_DB", os.path.join(tempfile.mkdtemp(), "qa.db"))

import ai  # noqa: E402
import database as db  # noqa: E402

CASES = [
    ("Should GR-003 take the weather bypass instead of the North Atlantic mainline?",
     ["GR-003"], ["North Atlantic Mainline Corridor", "Southern North Atlantic Weather Bypass", "saves 91.8 t fuel"], []),
    ("Where should GR-001 refuel, and what are the cheapest bunker quotes?", ["GR-001"], ["Cheapest bunker quote: Gulf Marine Energy", "562.00"], []),
    ("What is the status of the turbocharger on Atalanta Spirit?", ["GR-001"], ["82% wear"], ["GR-002 Auxiliary"]),
    ("Which destination ports are congested?", None, ["Singapore", "Destination berth: Congested"], []),
    ("What is the fuel burn of Aegean Odyssey?", ["GR-002"], ["burn 46.2 t/day"], []),
    ("Should Atalanta Spirit slow down?", ["GR-001"], ["Speed advice for GR-001", "15.0 kn"], []),
    ("What is the CII rating for GR-004?", ["GR-004"], ["CII B (Efficient)"], []),
    ("Any maintenance warnings for the Ionian Star?", ["GR-003"], ["GR-003 Main Propulsion Bearing #3", "85% wear"], ["Turbocharger"]),
    ("List quotes at Singapore for GR-001.", ["GR-001"], ["Strait Energy Supply", "Singapore"], []),
    ("What is the ETA of Hamburg Voyager?", ["GR-004"], ["ETA"], ["Turbocharger"]),
]


def run(verbose=True):
    db.init_db()
    ok = 0
    for q, focus, must, must_not in CASES:
        facts, f = ai.gather_facts(q)
        blob = " ".join(x["fact"] for x in facts)
        problems = []
        if focus is not None and f != focus:
            problems.append(f"focus {f} != {focus}")
        problems += [f"missing '{m}'" for m in must if m not in blob]
        problems += [f"should not contain '{m}'" for m in must_not if m in blob]
        ok += not problems
        if verbose:
            print(f"{'PASS' if not problems else 'FAIL'}  {q[:70]}{'  -> ' + '; '.join(problems) if problems else ''}")
    return ok, len(CASES)


if __name__ == "__main__":
    ok, n = run()
    print(f"\nRetrieval accuracy: {ok}/{n} = {100 * ok / n:.0f}%")
