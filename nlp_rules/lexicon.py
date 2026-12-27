"""감성 사전 읽기와 활용형 펼치기.

CSV에는 기본형만 적고("느리다,V,-1") 프로그램이 활용형의 앞부분을 만든다
(느리, 느린, 느려, 느렸 …). 토크나이저는 이 앞부분을 어절에서 찾는다.

품사(pos)
  V  규칙 용언          B  ㅂ 불규칙 용언(아름답다 → 아름다운)
  N  명사·부사·어근      E  이모티콘
"""
from __future__ import annotations

import csv
import json
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

DATA = Path(__file__).resolve().parent.parent / "data" / "lexicon"

# 한글 음절 = 0xAC00 + (초성*21 + 중성)*28 + 종성
_JUNG = "ㅏㅐㅑㅒㅓㅔㅕㅖㅗㅘㅙㅚㅛㅜㅝㅞㅟㅠㅡㅢㅣ"
_NONE, _N, _L, _M, _B, _SS = 0, 4, 8, 16, 17, 20      # 종성 번호: 없음 ㄴ ㄹ ㅁ ㅂ ㅆ


def split_syllable(ch: str) -> tuple[int, str, int]:
    code = ord(ch) - 0xAC00
    return code // 588, _JUNG[code % 588 // 28], code % 28


def join_syllable(cho: int, jung: str, jong: int) -> str:
    return chr(0xAC00 + (cho * 21 + _JUNG.index(jung)) * 28 + jong)


def expand(word: str, pos: str) -> set[str]:
    """기본형에서 어절 앞부분으로 나타날 수 있는 꼴을 만든다."""
    if pos not in "VB" or not word.endswith("다"):
        return {word}
    stem = word[:-1]
    head, (cho, jung, jong) = stem[:-1], split_syllable(stem[-1])
    forms = {stem}

    def put(j: str, *finals: int, base: str = head, c: int = cho) -> None:
        forms.update(base + join_syllable(c, j, f) for f in finals)

    if pos == "B":                              # 아름답 → 아름다우/운/울/움/워/웠
        base = head + join_syllable(cho, jung, _NONE)
        forms.update(base + s for s in ("우", "운", "울", "움", "워", "웠"))
        put(jung, _N)                           # 구어체 "아쉰" 류
        return forms
    if stem[-1] == "하":                        # 하 → 한 할 함 합 해 했
        put("ㅏ", _N, _L, _M, _B)
        put("ㅐ", _NONE, _SS)
        return forms
    if jong == _L:                              # 힘들 → 힘든 힘듭 힘듦은 드묾
        put(jung, _N, _B)
        return forms
    if jong != _NONE:                           # 좋, 맛있, 재미없: 어간이 변하지 않는다
        return forms

    put(jung, _N, _L, _M, _B)                   # 느리 → 느린 느릴 느림 느립
    if stem[-1] == "르" and head:               # 르 불규칙: 빠르 → 빨라 빨랐
        c2, j2, _ = split_syllable(head[-1])
        vowel = "ㅏ" if j2 in "ㅏㅗ" else "ㅓ"
        base = head[:-1] + join_syllable(c2, j2, _L)
        put(vowel, _NONE, _SS, base=base, c=5)  # 초성 5번 = ㄹ
    elif jung == "ㅡ":                          # ㅡ 탈락: 나쁘 → 나빠, 기쁘 → 기뻐
        prev = split_syllable(head[-1])[1] if head else ""
        put("ㅏ" if prev in ("ㅏ", "ㅗ") else "ㅓ", _NONE, _SS)
    elif jung == "ㅣ":                          # 느리 → 느려 느렸
        put("ㅕ", _NONE, _SS)
    elif jung == "ㅜ":                          # 끝내주 → 끝내줘 끝내줬
        put("ㅝ", _NONE, _SS)
    elif jung == "ㅚ":                          # 기대되 → 기대돼 기대됐
        put("ㅙ", _NONE, _SS)
    else:                                       # 비싸 → 비쌌, 짜증나 → 짜증났
        put(jung, _SS)
    return forms


@dataclass(frozen=True)
class Lexicon:
    senti: dict[str, tuple[str, float]]     # 활용형 → (기본형, 점수)
    intens: dict[str, float]                # 강조어/완화어 → 배율
    size: int                               # 기본형 개수
    max_len: int


def read_words(name: str) -> list[tuple[str, str, float]]:
    with open(DATA / name, encoding="utf-8") as f:
        return [(r["word"], r["pos"], float(r["score"])) for r in csv.DictReader(f)]


def read_knu(path: Path) -> list[tuple[str, str, float]]:
    """KNU 한국어 감성사전(군산대, github.com/park1200656/KnuSentiLex)의 한 낱말 항목.

    한 글자 항목('해', '정', '성' 등)은 거의 모든 문장에서 잘못 걸리므로 뺀다.
    """
    items = json.loads(path.read_text(encoding="utf-8"))
    return [(i["word"], "N", float(i["polarity"])) for i in items
            if " " not in i["word"] and len(i["word"]) >= 2 and int(i["polarity"])]


@lru_cache
def load(domain: bool = True, knu: str | None = None) -> Lexicon:
    """사전을 합친다. 같은 낱말이 겹치면 직접 만든 쪽(먼저 넣은 쪽)이 이긴다."""
    words = read_words("general.csv") + (read_words("domain.csv") if domain else [])
    if knu:
        words += read_knu(Path(knu))
    senti: dict[str, tuple[str, float]] = {}
    for word, pos, score in words:
        for form in expand(word, pos):
            senti.setdefault(form, (word, score))
    with open(DATA / "modifiers.csv", encoding="utf-8") as f:
        intens = {r["word"]: float(r["weight"]) for r in csv.DictReader(f)}
    for w in intens:
        senti.pop(w, None)
    longest = max(map(len, list(senti) + list(intens)))
    return Lexicon(senti, intens, len({w for w, _, _ in words}), longest)
