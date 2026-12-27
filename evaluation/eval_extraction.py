"""정보 추출 평가: 패턴별 정밀도·재현율과 실패 사례."""
import json
from collections import Counter

from common import DATA, prf, write_csv

from nlp_rules.extractor import TYPES, extract_all


def main() -> None:
    cases = [json.loads(s) for s in open(DATA / "extraction_test.jsonl", encoding="utf-8")]
    count = {t: Counter() for t in TYPES}
    failures = []
    for c in cases:
        items = extract_all(c["text"])
        for t in TYPES:
            gold = Counter(c["expected"].get(t, []))
            pred = Counter(e.value for e in items if e.type == t)
            miss, extra = gold - pred, pred - gold      # 정규화된 값까지 같아야 정답
            count[t].update(tp=(gold & pred).total(), fp=extra.total(), fn=miss.total())
            if miss or extra:
                failures.append({"id": c["id"], "pattern": t, "note": c["note"], "text": c["text"],
                                 "missed": " | ".join(map(str, miss.elements())),
                                 "wrong": " | ".join(map(str, extra.elements()))})
    rows = []
    total = Counter()
    for t in TYPES:
        total.update(count[t])
    for t, n in [*count.items(), ("전체", total)]:
        p, r, f = prf(n["tp"], n["fp"], n["fn"])
        rows.append({"pattern": t, "sentences": sum(c["group"] == t for c in cases) or len(cases),
                     "tp": n["tp"], "fp": n["fp"], "fn": n["fn"],
                     "precision": round(p, 3), "recall": round(r, 3), "f1": round(f, 3)})
    write_csv("extraction_metrics.csv", rows)
    write_csv("extraction_failures.csv", failures)
    print(f"[정보 추출] {len(cases)}문장")
    for r in rows:
        print("  {pattern:6} TP {tp:3} FP {fp:2} FN {fn:2}  P {precision:.3f}  R {recall:.3f}  F1 {f1:.3f}".format(**r))
    for f in failures:
        print("  실패 #{id} [{pattern}] {note}: 놓침={missed} 오탐={wrong}".format(**f))


if __name__ == "__main__":
    main()
