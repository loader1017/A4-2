"""보너스 3: 속성별(Aspect-based) 감성 분석.

문장을 절로 나누고, 절 안의 감성을 그 절에 나온 속성에 붙인다.
"""
from __future__ import annotations

from . import patterns as P
from .lexicon import Lexicon, load
from .sentiment import analyze, label_of

ASPECTS = {
    "음식": ("음식", "맛", "메뉴", "요리", "반찬", "국물", "고기", "커피", "디저트"),
    "가격": ("가격", "값", "비용", "요금", "가성비"),
    "서비스": ("서비스", "직원", "사장", "응대", "상담", "점원"),
    "분위기": ("분위기", "인테리어", "매장", "음악"),
    "배송": ("배송", "배달", "택배", "포장"),
    "품질": ("품질", "재질", "마감", "성능", "화질", "디자인", "제품"),
    "연기": ("연기", "배우", "주연"),
    "스토리": ("스토리", "내용", "줄거리", "전개", "결말", "시나리오"),
    "영상": ("영상", "화면", "그래픽", "연출"),
    "위치": ("위치", "교통", "주차"),
}
# 속성에 따라 방향이 달라지는 말. 사전에는 넣을 수 없어 따로 둔다.
CONTEXT = {
    "가격": {"높": -2, "올랐": -2, "낮": 2, "착": 2, "싸": 2, "싼": 2, "쌌": 2},
    "품질": {"높": 2, "낮": -2, "떨어": -2},
    "배송": {"늦": -2},
    "위치": {"멀": -2, "먼": -2, "가까": 2, "가깝": 2},
}


def find_aspects(clause: str) -> list[str]:
    """어절이 속성어로 시작할 때만 인정한다. '가격 대비'는 비교 기준이라 뺀다."""
    words = clause.split()
    found: list[str] = []
    for i, w in enumerate(words):
        if i + 1 < len(words) and words[i + 1].startswith("대비"):
            continue
        for name, keys in ASPECTS.items():
            # '맛있다'의 '맛'은 속성이 아니라 감성어다
            if any(w.startswith(k) for k in keys) and not w.startswith(("맛있", "맛없")):
                if name not in found:
                    found.append(name)
                break
    return found


def analyze_aspects(text: str, lex: Lexicon | None = None) -> dict[str, tuple[str, float]]:
    """{속성: (판정, 점수)}. 속성이 없는 절은 바로 앞 절의 속성을 이어받는다."""
    lex = lex or load()
    scores: dict[str, float] = {}
    current: list[str] = []
    for clause in P.CLAUSE.split(text):
        if not clause or not clause.strip():
            continue
        current = find_aspects(clause) or current
        base = analyze(clause, lex).score
        for a in current:
            extra = 0.0
            if base == 0:           # 사전으로 판단이 안 될 때만 문맥 의존 표현을 본다
                extra = sum(v for w in clause.split() for k, v in CONTEXT.get(a, {}).items()
                            if w.startswith(k))
            scores[a] = scores.get(a, 0.0) + base + extra
    return {a: (label_of(s)[0], round(s, 4)) for a, s in scores.items()}
