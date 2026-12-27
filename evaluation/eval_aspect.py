"""보너스 3 평가: (속성, 판정) 쌍의 정밀도와 재현율."""
from common import prf, read_csv, write_csv

from nlp_rules.aspect import analyze_aspects


def main() -> None:
    tp = fp = fn = 0
    fails = []
    data = read_csv("aspect_test.csv")
    for r in data:
        gold = {tuple(x.split(":")) for x in r["aspects"].split(",")}
        pred = {(a, l) for a, (l, _) in analyze_aspects(r["text"]).items()}
        tp, fp, fn = tp + len(gold & pred), fp + len(pred - gold), fn + len(gold - pred)
        if gold != pred:
            fails.append({"text": r["text"], "gold": r["aspects"],
                          "pred": ",".join(":".join(x) for x in sorted(pred))})
    p, r_, f = prf(tp, fp, fn)
    write_csv("aspect_metrics.csv", [{"sentences": len(data), "tp": tp, "fp": fp, "fn": fn,
                                      "precision": round(p, 3), "recall": round(r_, 3), "f1": round(f, 3)}])
    if fails:
        write_csv("aspect_failures.csv", fails)
    print(f"[속성별 감성] {len(data)}문장  P {p:.3f}  R {r_:.3f}  F1 {f:.3f}")
    for x in fails:
        print("  실패:", x)


if __name__ == "__main__":
    main()
