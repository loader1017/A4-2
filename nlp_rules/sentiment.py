"""감성 점수 계산: 사전 점수 × 부정어 반전 × 강조어 가중치의 합."""
from __future__ import annotations

from dataclasses import dataclass, field

from . import patterns as P
from .lexicon import Lexicon, load
from .tokenizer import INTENS, NEG, NEG_SHORT, OTHER, PUNCT, SENTI, Token, tokenize

STRONG = 3.0            # |점수|가 이 값 이상이면 "강함"
MAX_WEIGHT = 3.0        # 강조어가 여러 개 겹쳐도 3배까지만
INTENS_WINDOW = 2       # 강조어는 감성어보다 최대 2어절 앞까지
NEG_WINDOW = 2          # "좋은 영화가 아니다"처럼 최대 2어절 뒤까지


@dataclass
class Hit:
    """감성어 하나에 규칙을 적용한 기록. 판정 이유를 보여 주는 데 쓴다."""
    token: Token
    index: int
    negations: list[str] = field(default_factory=list)
    intensifiers: list[tuple[str, float]] = field(default_factory=list)

    @property
    def sign(self) -> int:
        return -1 if len(self.negations) % 2 else 1     # 두 번 뒤집으면 원래대로

    @property
    def weight(self) -> float:
        w = 1.0
        for _, x in self.intensifiers:
            w *= x
        return min(w, MAX_WEIGHT)

    @property
    def score(self) -> float:
        return self.token.value * self.sign * self.weight

    def formula(self) -> str:
        s = f"({self.token.value:+g})"
        s += " × (-1)" * len(self.negations)
        s += "".join(f" × {x:g}" for _, x in self.intensifiers)
        return s


@dataclass
class Result:
    text: str
    tokens: list[Token]
    hits: list[Hit]
    score: float
    label: str              # 긍정 / 부정 / 중립
    strength: str           # 강함 / 보통 / 약함 / -


def _find_negations(tokens: list[Token], i: int) -> list[str]:
    """i번째 감성어를 뒤집는 부정어를 찾는다. 두 개면 이중부정이다."""
    found: list[str] = []
    eojeol = tokens[i].eojeol

    # 규칙 1. 앞쪽 짧은 부정: "안 좋다", "못 생겼다", "안좋다"
    if i and tokens[i - 1].kind == NEG_SHORT and eojeol - tokens[i - 1].eojeol <= 1:
        found.append(tokens[i - 1].text)

    # 감성어 뒤에 같은 어절로 붙은 꼬리: 맛있+[지], 감동+[이]
    j = i + 1
    tail = ""
    while j < len(tokens) and tokens[j].eojeol == eojeol and tokens[j].kind == OTHER:
        tail += tokens[j].text
        j += 1

    neg = None
    if j < len(tokens) and tokens[j].kind == NEG and tokens[j].eojeol - eojeol <= 1:
        t = tokens[j].text
        # 규칙 2. "-지 않다/못하다": 어미 '-지'가 있어야 한다
        if t[0] in "않못" and P.JI_ENDING.search(tail):
            neg = j
    if neg is None and P.NOMINAL_LINK.match(tail):
        # 규칙 3. "감동이 없다", "좋은 영화가 아니다"
        for k in range(j, len(tokens)):
            t = tokens[k]
            if t.eojeol - eojeol > NEG_WINDOW or t.kind in (PUNCT, SENTI):
                break
            if t.kind == NEG and t.text[0] in "아없":
                neg = k
                break
            # 규칙 3-1. "공감 안 가는", "몰입이 안돼"
            follow = tokens[k + 1].text if k + 1 < len(tokens) else ""
            joined = t.text + follow if t.kind == NEG_SHORT else t.text
            if k == j and P.NOT_WORK.match(joined):
                neg = k
                break
    if neg is None:
        return found
    found.append(tokens[neg].text)

    # 규칙 4. 이중부정: "좋지 않은 게 아니다", "감동하지 않을 수 없다", "없지 않다"
    head = tokens[neg]
    for k in range(neg + 1, len(tokens)):
        t = tokens[k]
        if t.eojeol - head.eojeol > NEG_WINDOW or t.kind in (PUNCT, SENTI):
            break
        if t.kind == NEG:
            linked = (P.JI_ENDING.search(head.text) if t.text[0] in "않못"
                      else P.NEG_ADNOMINAL.search(head.text))
            if linked:
                found.append(t.text)
            break
    return found


def _find_intensifiers(tokens: list[Token], i: int) -> list[tuple[str, float]]:
    """앞쪽 2어절 안의 강조어. 다른 감성어나 문장부호를 만나면 멈춘다."""
    found = []
    for k in range(i - 1, -1, -1):
        t = tokens[k]
        if tokens[i].eojeol - t.eojeol > INTENS_WINDOW or t.kind in (SENTI, PUNCT):
            break
        if t.kind == INTENS:
            found.append((t.text, t.value))
    return found


def label_of(score: float) -> tuple[str, str]:
    if abs(score) < 1e-9:
        return "중립", "-"
    size = abs(score)
    return ("긍정" if score > 0 else "부정",
            "강함" if size >= STRONG else "보통" if size >= 1 else "약함")


def analyze(text: str, lex: Lexicon | None = None, *,
            negation: bool = True, intensifier: bool = True) -> Result:
    """negation/intensifier를 끄면 그 규칙 없이 계산한다(전후 비교용)."""
    lex = lex or load()
    tokens = tokenize(text, lex)
    hits = []
    for i, t in enumerate(tokens):
        if t.kind == SENTI:
            hits.append(Hit(t, i,
                            _find_negations(tokens, i) if negation else [],
                            _find_intensifiers(tokens, i) if intensifier else []))
    score = round(sum(h.score for h in hits), 4)
    label, strength = label_of(score)
    return Result(text, tokens, hits, score, label, strength)


def explain(r: Result) -> str:
    """과제의 결과 예시와 같은 모양으로 판정 과정을 적는다."""
    lines = [f'문장: "{r.text}"',
             f"1. 토큰화: [{', '.join(t.text for t in r.tokens)}]",
             "2. 감성 단어 탐지: " + (", ".join(
                 f"{h.token.text}({h.token.value:+g})" for h in r.hits) or "없음"),
             "3. 부정어 탐지: " + (", ".join(
                 f"{h.token.text} ← {' + '.join(repr(n) for n in h.negations)}"
                 + (" (이중부정: 원래 극성)" if len(h.negations) == 2 else " (감성 반전)")
                 for h in r.hits if h.negations) or "없음"),
             "4. 강조어 탐지: " + (", ".join(
                 f"{h.token.text} ← '{w}' ×{x:g}" for h in r.hits
                 for w, x in h.intensifiers) or "없음")]
    if r.hits:
        lines.append(f"계산: {' + '.join(h.formula() for h in r.hits)} = {r.score:g}")
    lines.append(f"최종 판정: {r.label}" + (f" ({r.strength})" if r.hits and r.score else ""))
    return "\n".join(lines)
