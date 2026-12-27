"""보너스 2: 규칙 기반과 TF-IDF 분류기를 같은 테스트셋에서 비교한다.

학습 문장 수를 10/100/1000개로 바꾸고, 표본 운을 줄이려고 10번씩 뽑아 평균을 낸다.
"""
import random
import statistics

from common import binary_metrics, read_csv, write_csv
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline

from nlp_rules.lexicon import load
from nlp_rules.sentiment import analyze

SIZES, REPEATS = (10, 100, 1000), 10


def main() -> None:
    train, test = read_csv("nsmc_train.csv"), read_csv("nsmc_test.csv")
    texts, gold = [r["text"] for r in test], [int(r["label"]) for r in test]

    scores = [analyze(t).score for t in texts]
    decided = [i for i, s in enumerate(scores) if s != 0]       # 규칙이 판정한 문장
    rows = []

    def add(name, n, preds):
        """preds: 반복별 예측 목록"""
        ms = [binary_metrics(gold, p) for p in preds]
        acc = [m["accuracy"] for m in ms]
        on = [sum(p[i] == gold[i] for i in decided) / len(decided) for p in preds]
        rows.append({"method": name, "train_size": n, "accuracy": round(statistics.mean(acc), 4),
                     "std": round(statistics.pstdev(acc), 4),
                     "macro_f1": round(statistics.mean(m["macro_f1"] for m in ms), 4),
                     "accuracy_on_decided": round(statistics.mean(on), 4)})

    add("규칙(중립=오답)", 0, [[1 if s > 0 else 0 if s < 0 else -1 for s in scores]])
    # TF-IDF는 항상 둘 중 하나를 고르므로, 규칙도 중립을 '부정'으로 정해 조건을 맞춘다
    add("규칙(중립→부정)", 0, [[1 if s > 0 else 0 for s in scores]])
    # 도메인 사전은 학습용 리뷰의 낱말 통계를 참고해 만들었다. 그 도움을 뺀 결과도 함께 본다
    general = load(domain=False)
    add("규칙(일반 사전만)", 0, [[1 if analyze(t, general).score > 0 else 0 for t in texts]])

    pools = [[r for r in train if r["label"] == c] for c in "01"]
    for n in SIZES:
        preds = []
        for seed in range(REPEATS):
            rnd = random.Random(seed)
            sample = [r for pool in pools for r in rnd.sample(pool, n // 2)]
            model = make_pipeline(
                # 한국어는 조사가 붙으므로 낱말 대신 어절 안의 2~4글자 조각을 센다
                TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), sublinear_tf=True),
                LogisticRegression(max_iter=1000))
            model.fit([r["text"] for r in sample], [int(r["label"]) for r in sample])
            preds.append([int(x) for x in model.predict(texts)])
        add("TF-IDF", n, preds)
    write_csv("tfidf_comparison.csv", rows)
    print(f"[규칙 vs TF-IDF] 테스트 {len(test)}문장, 규칙이 판정한 문장 {len(decided)}개")
    for r in rows:
        print("  {method:12} 학습 {train_size:4}  acc {accuracy:.3f} ±{std:.3f}  macroF1 {macro_f1:.3f}  "
              "판정분 acc {accuracy_on_decided:.3f}".format(**r))


if __name__ == "__main__":
    main()
