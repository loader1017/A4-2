"""평가 스크립트가 함께 쓰는 읽기·지표·저장 함수."""
import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
DATA, RESULTS = ROOT / "data", ROOT / "results"
RESULTS.mkdir(exist_ok=True)


def read_csv(name: str) -> list[dict]:
    with open(DATA / name, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def write_csv(name: str, rows: list[dict]) -> None:
    with open(RESULTS / name, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def write_json(name: str, obj) -> None:
    (RESULTS / name).write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def prf(tp: int, fp: int, fn: int) -> tuple[float, float, float]:
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    return p, r, 2 * p * r / (p + r) if p + r else 0.0


def binary_metrics(gold: list[int], pred: list[int]) -> dict:
    """1=긍정, 0=부정, -1=중립(판정 못 함). 중립은 어느 쪽 정답도 아니므로 오답이다."""
    f1 = {}
    for c in (1, 0):
        tp = sum(g == c and p == c for g, p in zip(gold, pred))
        fp = sum(g != c and p == c for g, p in zip(gold, pred))
        fn = sum(g == c and p != c for g, p in zip(gold, pred))
        f1[c] = prf(tp, fp, fn)[2]
    right = sum(g == p for g, p in zip(gold, pred))
    judged = sum(p != -1 for p in pred)
    return {"accuracy": right / len(gold), "f1_pos": f1[1], "f1_neg": f1[0],
            "macro_f1": (f1[1] + f1[0]) / 2, "coverage": judged / len(gold),
            "accuracy_judged": right / judged if judged else 0.0}
