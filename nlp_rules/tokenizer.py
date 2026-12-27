"""사전 기반 최장일치 토크나이저(외부 형태소 분석기를 쓰지 않는다).

어절을 왼쪽부터 읽으며 사전에 있는 가장 긴 낱말을 떼어 낸다.
띄어쓰기를 안 한 "정말재미있다"도 [정말, 재미있, 다]로 나눌 수 있다.
"""
from __future__ import annotations

from dataclasses import dataclass

from . import patterns as P
from .lexicon import Lexicon

SENTI, INTENS, NEG, NEG_SHORT, PUNCT, OTHER = (
    "감성어", "강조어", "부정어", "짧은부정어", "문장부호", "기타")


@dataclass
class Token:
    text: str
    kind: str
    eojeol: int                 # 몇 번째 어절인지
    value: float = 0.0          # 감성 점수 또는 강조 배율
    base: str = ""              # 사전의 기본형


def _split_hangul(word: str, idx: int, lex: Lexicon) -> list[Token]:
    if P.NEG_SHORT.match(word):
        return [Token(word, NEG_SHORT, idx)]
    if word in lex.intens:                      # 강조어는 어절 전체이거나 맨 앞일 때만
        return [Token(word, INTENS, idx, lex.intens[word], word)]

    out: list[Token] = []
    rest = ""                                   # 아직 이름을 못 붙인 글자들

    def flush() -> None:
        nonlocal rest
        if not rest:
            return
        m = None if out else P.JOSA.match(rest)
        if m:
            out.extend([Token(m["word"], OTHER, idx), Token(m["josa"], OTHER, idx)])
        else:
            out.append(Token(rest, OTHER, idx))
        rest = ""

    i = 0
    while i < len(word):
        hit = None
        for n in range(min(lex.max_len, len(word) - i), 0, -1):
            piece = word[i:i + n]
            if piece in lex.senti:
                # 한 글자 감성어는 우연히 겹치기 쉬워 어절 맨 앞에서만 인정한다.
                # 단 '좋', '싫'은 다른 낱말에 거의 쓰이지 않아 어디서든 인정한다.
                if n == 1 and piece not in "좋싫" and not (i == 0 and len(word) <= 3):
                    continue
                base, score = lex.senti[piece]
                hit = Token(piece, SENTI, idx, score, base)
                break
            if i == 0 and n >= 2 and piece in lex.intens:
                hit = Token(piece, INTENS, idx, lex.intens[piece], piece)
                break
        if hit is None:
            m = P.NEG_LONG.match(word, i)
            if m and (rest or out or i == 0):
                flush()
                out.append(Token(m.group(), NEG, idx))
                return out
            rest += word[i]
            i += 1
            continue
        if hit.kind == SENTI and rest in ("안", "못") and not out:
            out.append(Token(rest, NEG_SHORT, idx))
            rest = ""
        flush()
        out.append(hit)
        i += len(hit.text)
    flush()
    return out


def tokenize(text: str, lex: Lexicon) -> list[Token]:
    text = P.REPEAT.sub(lambda m: m["ch"] * 2, text)
    out: list[Token] = []
    idx = -1
    end = None
    for m in P.CHUNK.finditer(text):
        if m.start() != end:                    # 앞 덩어리와 떨어져 있으면 새 어절
            idx += 1
        end = m.end()
        s = m.group()
        if m["hangul"]:
            out.extend(_split_hangul(s, idx, lex))
        elif m["punct"]:
            out.append(Token(s, PUNCT, idx))
        elif s in lex.senti or (s[:2] in lex.senti) or (s[:1] in lex.senti and not m["latin"]):
            base, score = lex.senti.get(s) or lex.senti.get(s[:2]) or lex.senti[s[:1]]
            out.append(Token(s, SENTI, idx, score, base))
        else:
            out.append(Token(s, OTHER, idx))
    return out
