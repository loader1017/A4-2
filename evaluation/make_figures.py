"""results/의 CSV로 README용 그래프를 그린다."""
import csv

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from common import RESULTS, ROOT
from matplotlib import font_manager

FONTS = ["Apple SD Gothic Neo", "Malgun Gothic", "NanumGothic", "Noto Sans CJK KR"]
BLUE, ORANGE, GRAY, INK = "#2a78d6", "#eb6834", "#c3c2b7", "#33332f"


def rows(name):
    with open(RESULTS / name, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def finish(fig, ax, name, title):
    ax.set_title(title, loc="left", color=INK, fontsize=12, pad=12)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color="#e6e5df", linewidth=0.8)
    ax.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(ROOT / "docs" / name, dpi=150)
    plt.close(fig)


def grouped(ax, labels, series):
    w = 0.36
    for k, (name, vals, color) in enumerate(series):
        xs = [i + (k - 0.5) * (w + 0.03) for i in range(len(labels))]
        ax.bar(xs, vals, w, label=name, color=color)
        for x, v in zip(xs, vals):
            ax.text(x, v + 0.012, f"{v:.2f}", ha="center", fontsize=8.5, color=INK)
    ax.set_xticks(range(len(labels)), labels)


def main() -> None:
    have = {f.name for f in font_manager.fontManager.ttflist}
    font = next((f for f in FONTS if f in have), None)
    if font is None:
        print("한글 글꼴이 없어 그래프를 다시 그리지 않습니다:", ", ".join(FONTS))
        return
    plt.rcParams.update({"font.family": font, "axes.unicode_minus": False})
    (ROOT / "docs").mkdir(exist_ok=True)

    d = rows("extraction_metrics.csv")
    names = {"email": "이메일", "phone": "전화번호", "date": "날짜", "money": "금액", "url": "URL"}
    fig, ax = plt.subplots(figsize=(8, 4))
    grouped(ax, [names.get(r["pattern"], r["pattern"]) for r in d],
            [("정밀도", [float(r["precision"]) for r in d], BLUE),
             ("재현율", [float(r["recall"]) for r in d], ORANGE)])
    ax.set_ylim(0, 1.12)
    ax.legend(frameon=False, ncol=2, loc="upper right", bbox_to_anchor=(1, 1.13))
    finish(fig, ax, "extraction.png", "정보 추출: 정밀도와 재현율")

    d = rows("sentiment_metrics.csv")
    fig, ax = plt.subplots(figsize=(8, 4))
    grouped(ax, [r["mode"] for r in d],
            [("NSMC 정확도", [float(r["accuracy"]) for r in d], BLUE),
             ("규칙 검증 문장 정확도", [float(r["rule_polarity_strength"]) for r in d], ORANGE)])
    ax.set_ylim(0, 1.12)
    ax.legend(frameon=False, ncol=2, loc="upper right", bbox_to_anchor=(1, 1.13))
    finish(fig, ax, "rules_effect.png", "규칙 적용 전후")

    d = rows("tfidf_comparison.csv")
    ml = [r for r in d if r["method"] == "TF-IDF"]
    rule = float(next(r for r in d if r["method"] == "규칙(중립→부정)")["accuracy"])
    fig, ax = plt.subplots(figsize=(8, 4))
    xs, ys = range(len(ml)), [float(r["accuracy"]) for r in ml]
    ax.axhline(rule, color=ORANGE, linewidth=2)
    ax.text(-0.25, rule + 0.008, f"규칙 기반 {rule:.3f} (직접 만든 사전)", color=ORANGE, fontsize=10)
    ax.errorbar(xs, ys, yerr=[float(r["std"]) for r in ml], color=BLUE, marker="o",
                markersize=8, linewidth=2, capsize=4)
    for x, y in zip(xs, ys):
        ax.text(x + 0.05, y - 0.022, f"TF-IDF {y:.3f}", color=BLUE, fontsize=10)
    ax.set_xticks(xs, [f"학습 {r['train_size']}문장" for r in ml])
    ax.set_xlim(-0.3, 2.5)
    ax.set_ylim(0.45, 0.85)
    finish(fig, ax, "tfidf.png", "학습 데이터 양에 따른 정확도 (막대는 10회 표준편차)")


if __name__ == "__main__":
    main()
