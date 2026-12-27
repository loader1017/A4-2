"""감성 분석 평가: 규칙 적용 전후, 사전 구성별 비교, 오분류 수집."""
import argparse

from common import ROOT, binary_metrics, read_csv, write_csv, write_json

from nlp_rules.lexicon import load
from nlp_rules.sentiment import analyze

TO_INT = {"긍정": 1, "부정": 0, "중립": -1}
MODES = {"사전 합산만": (False, False), "+부정어": (True, False),
         "+강조어": (False, True), "+부정어+강조어": (True, True)}


def predict(texts, lex, neg=True, inten=True):
    return [analyze(t, lex, negation=neg, intensifier=inten) for t in texts]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="test", choices=["test", "train"],
                    help="train은 사전을 고칠 때, test는 마지막 평가에만 쓴다")
    ap.add_argument("--show", type=int, default=0, help="오분류를 n개 출력")
    a = ap.parse_args()
    data = read_csv(f"nsmc_{a.split}.csv")
    texts, gold = [r["text"] for r in data], [int(r["label"]) for r in data]
    rules = read_csv("rule_test.csv")
    lex = load()

    rows = []
    preds = {}
    for name, (neg, inten) in MODES.items():
        res = predict(texts, lex, neg, inten)
        preds[name] = [TO_INT[r.label] for r in res]
        rr = predict([r["text"] for r in rules], lex, neg, inten)
        polar = sum(p.label == r["label"] for p, r in zip(rr, rules)) / len(rules)
        both = sum(p.label == r["label"] and p.strength == r["strength"]
                   for p, r in zip(rr, rules)) / len(rules)
        rows.append({"mode": name, **{k: round(v, 4) for k, v in binary_metrics(gold, preds[name]).items()},
                     "rule_polarity": round(polar, 4), "rule_polarity_strength": round(both, 4)})
    print(f"[감성 분석] NSMC {a.split} {len(data)}문장, 규칙 검증 {len(rules)}문장, 사전 {lex.size}개")
    for r in rows:
        print("  {mode:12} acc {accuracy:.3f} macroF1 {macro_f1:.3f} 판정률 {coverage:.3f} "
              "판정분 acc {accuracy_judged:.3f} | 규칙 극성 {rule_polarity:.3f} 강도까지 {rule_polarity_strength:.3f}".format(**r))

    # 부정어 규칙이 바꾼 문장만 모아 득실을 센다
    before, after = preds["사전 합산만"], preds["+부정어+강조어"]
    neg_only = preds["+부정어"]
    fired = [i for i, r in enumerate(predict(texts, lex)) if any(h.negations for h in r.hits)]
    effect = {"negation_fired": len(fired),
              "fired_accuracy_before": round(sum(before[i] == gold[i] for i in fired) / max(1, len(fired)), 4),
              "fired_accuracy_after": round(sum(neg_only[i] == gold[i] for i in fired) / max(1, len(fired)), 4),
              "fixed": sum(b != g and p == g for b, p, g in zip(before, after, gold)),
              "broken": sum(b == g and p != g for b, p, g in zip(before, after, gold))}
    print("  부정어 규칙이 걸린 문장:", effect)

    lex_rows = []
    knu = ROOT / "data" / "external" / "SentiWord_info.json"
    options = {"직접 구축(일반)": dict(domain=False), "직접 구축(일반+도메인)": {}}
    if knu.exists():
        options["직접 구축+KNU"] = dict(knu=str(knu))
    for name, kw in options.items():
        lx = load(**kw)
        m = binary_metrics(gold, [TO_INT[r.label] for r in predict(texts, lx)])
        lex_rows.append({"lexicon": name, "words": lx.size, **{k: round(v, 4) for k, v in m.items()}})
        print("  사전 {lexicon}: {words}개 acc {accuracy:.3f} 판정률 {coverage:.3f} 판정분 acc {accuracy_judged:.3f}".format(**lex_rows[-1]))

    errors = []
    for r, res, g in zip(data, predict(texts, lex), gold):
        if TO_INT[res.label] != g:
            errors.append({"id": r["id"], "gold": "긍정" if g else "부정", "pred": res.label,
                           "score": res.score, "text": r["text"],
                           "evidence": " ".join(f"{h.token.text}{h.score:+g}" for h in res.hits)})
    for e in errors[:a.show]:
        print("   ", e["gold"], "→", e["pred"], e["evidence"], "|", e["text"][:90])
    if a.split == "test":
        write_csv("sentiment_metrics.csv", rows)
        write_csv("sentiment_errors.csv", errors)
        write_json("negation_effect.json", effect)
        if knu.exists():            # KNU 없이 돌리면 이전 비교 결과를 지우지 않는다
            write_csv("lexicon_metrics.csv", lex_rows)
        fails = [r for r, p in zip(rules, predict([r["text"] for r in rules], lex))
                 if p.label != r["label"] or p.strength != r["strength"]]
        for f in fails:
            print("  규칙 검증 실패:", f)


if __name__ == "__main__":
    main()
