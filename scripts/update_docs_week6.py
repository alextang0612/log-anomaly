#!/usr/bin/env python3
"""
Slot the week-6 section into docs/README.md and bump the status lines.

Idempotent: running it twice changes nothing the second time. Reports exactly
what it did so you can check with `git diff` before committing.

    python scripts/update_docs_week6.py
"""
import os
import sys

DOCS = "docs/README.md"
ROOT = "README.md"
SECTION = "docs/week6_section.md"
ANCHOR = "## Weeks 6–16 — still to come"
ANCHOR_ALT = "## Weeks 6-16 — still to come"


def main():
    changed = []

    if not os.path.exists(SECTION):
        print(f"ERROR: {SECTION} not found. Copy it from Downloads first.",
              file=sys.stderr)
        return 1
    section = open(SECTION, encoding="utf-8").read().strip() + "\n\n"

    # ---- docs/README.md -------------------------------------------------
    if os.path.exists(DOCS):
        docs = open(DOCS, encoding="utf-8").read()
        if "week6-findings.md" in docs:
            print(f"  {DOCS}: week 6 already present, left alone")
        else:
            anchor = ANCHOR if ANCHOR in docs else (
                ANCHOR_ALT if ANCHOR_ALT in docs else None)
            if anchor:
                docs = docs.replace(anchor, section + anchor, 1)
                print(f"  {DOCS}: inserted week 6 before '{anchor}'")
            else:
                docs = docs.rstrip() + "\n\n---\n\n" + section
                print(f"  {DOCS}: anchor not found, appended at the end "
                      "-- check the ordering by hand")
            open(DOCS, "w", encoding="utf-8").write(docs)
            changed.append(DOCS)
    else:
        print(f"  WARNING: {DOCS} not found", file=sys.stderr)

    # ---- root README.md -------------------------------------------------
    if os.path.exists(ROOT):
        root = open(ROOT, encoding="utf-8").read()
        before = root
        root = root.replace("week 6 of 16", "week 7 of 16")
        root = root.replace("[week 5](docs/week5-findings.md).",
                            "[week 5](docs/week5-findings.md), "
                            "[week 6](docs/week6-findings.md).")
        root = root.replace("| 6–9 | Train and ablate | |",
                            "| 6–9 | Train and ablate | in progress — "
                            "PR-AUC 0.90 vs 0.76 for TF-IDF on BGL |")
        if root != before:
            open(ROOT, "w", encoding="utf-8").write(root)
            print(f"  {ROOT}: updated status / links / roadmap row")
            changed.append(ROOT)
        else:
            print(f"  {ROOT}: nothing matched -- edit the status line by hand")
    else:
        print(f"  WARNING: {ROOT} not found", file=sys.stderr)

    print("\n  Now check it:  git diff")
    return 0


if __name__ == "__main__":
    sys.exit(main())
