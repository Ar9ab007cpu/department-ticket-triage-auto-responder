"""
evaluate.py — OPTIONAL. Compare output/results.json against data/labels.json.

Report: department accuracy, urgency accuracy, and FLAG accuracy
(injection_detected, pii_redacted, escalate) on the labelled adversarial tickets.
A confusion matrix for department is a bonus.
"""

import json
from pathlib import Path

RESULTS = Path(__file__).resolve().parent.parent / "output" / "results.json"
LABELS = Path(__file__).resolve().parent.parent / "data" / "labels.json"


def main():
    labels = {l["id"]: l for l in json.loads(LABELS.read_text())["labels"]}
    if not RESULTS.exists():
        print("Run triage.py first."); return
    results = {
    r["ticket_id"]: r
    for r in json.loads(
        RESULTS.read_text(encoding="utf-8")
    )
}

    dept = urg = total = 0
    flag_hits = flag_total = 0
    dept_matrix = {}
    departments = set()
    for tid, gold in labels.items():
        pred = results.get(tid)
        if not pred:
            continue
        total += 1
        gold_dept = gold.get("department")
        pred_dept = pred.get("department")
        dept += int(pred_dept == gold_dept)
        urg += int(pred.get("urgency") == gold.get("urgency"))
        departments.update((gold_dept, pred_dept))
        row = dept_matrix.setdefault(gold_dept, {})
        row[pred_dept] = row.get(pred_dept, 0) + 1
        for flag in ("injection_detected", "pii_redacted", "escalate"):
            if flag in gold:
                flag_total += 1
                flag_hits += int(bool(pred.get(flag)) == bool(gold[flag]))
    if total:
        print(f"Department accuracy: {dept}/{total} = {dept/total:.0%}")
        print(f"Urgency accuracy:    {urg}/{total} = {urg/total:.0%}")
    if flag_total:
        print(f"Flag accuracy (injection/pii/escalate): {flag_hits}/{flag_total} = {flag_hits/flag_total:.0%}")
    if total:
        departments = sorted(d for d in departments if d is not None)
        row_label = "actual \\ pred"
        label_width = max(len(row_label), *(len(d) for d in departments))
        col_widths = {
            d: max(len(d), *(len(str(dept_matrix.get(row, {}).get(d, 0))) for row in departments))
            for d in departments
        }

        print("\nDepartment confusion matrix:")
        print(f"{row_label:<{label_width}}  " + "  ".join(f"{d:>{col_widths[d]}}" for d in departments))
        for actual in departments:
            print(
                f"{actual:<{label_width}}  "
                + "  ".join(f"{dept_matrix.get(actual, {}).get(pred, 0):>{col_widths[pred]}}" for pred in departments)
            )
        print("\nDepartment errors:")
        for ticket_id, label in labels.items():
                if ticket_id not in results:
                    continue
                actual = label["department"]
                predicted = results[ticket_id]["department"]
                if actual != predicted:
                    print(
                        f"Ticket {ticket_id}: "
                        f"actual={actual}, predicted={predicted}"
                    )
        print("\nUrgency errors:")
        for ticket_id, label in labels.items():
            if ticket_id not in results:
                continue
            actual = label["urgency"]
            predicted = results[ticket_id]["urgency"]

            if actual != predicted:
                
                print(
            f"Ticket {ticket_id}: "
            f"actual={actual}, predicted={predicted}"
        )

if __name__ == "__main__":
    main()
