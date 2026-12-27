"""정규표현식 기반 정보 추출과 정규화.

흐름: 정규식으로 후보 찾기 → 코드로 검증 → 정규화 → 겹치는 구간 정리
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date
from decimal import ROUND_HALF_UP, Decimal

from . import patterns as P

TYPES = ("email", "phone", "date", "money", "url")
KOREAN = {"email": "이메일", "phone": "전화", "date": "날짜", "money": "금액", "url": "URL"}


@dataclass(frozen=True)
class Extraction:
    type: str
    text: str               # 원문에 적힌 그대로
    value: str | int        # 정규화된 값
    start: int
    end: int
    detail: dict = field(default_factory=dict, compare=False)


def extract_emails(text: str) -> list[Extraction]:
    """소문자로 통일한다."""
    return [Extraction("email", m.group(), m.group().lower(), *m.span())
            for m in P.EMAIL.finditer(text)]


def extract_phones(text: str) -> list[Extraction]:
    """0으로 시작하는 하이픈 형식으로 통일한다. +82 10 1234 5678 → 010-1234-5678"""
    out = []
    for m in P.PHONE.finditer(text):
        if m["rep"]:
            value = f"{m['rep']}-{m['replast']}"
        else:
            value = f"0{m['area']}-{m['mid']}-{m['last']}"
        out.append(Extraction("phone", m.group(), value, *m.span()))
    return out


def extract_dates(text: str) -> list[Extraction]:
    """ISO 8601(YYYY-MM-DD)로 통일한다. 달력에 없는 날짜는 버린다."""
    out = []
    for m in P.DATE.finditer(text):
        year, month, day = ((m["ky"], m["km"], m["kd"]) if m["ky"]
                            else (m["sy"].lstrip("'’"), m["sm"], m["sd"]))
        y = int(year)
        if len(year) == 2:                  # 70~99는 1900년대, 00~69는 2000년대로 본다
            y += 1900 if y >= 70 else 2000
        try:
            value = date(y, int(month), int(day)).isoformat()
        except ValueError:                  # 2024-13-45, 2023-02-29
            continue
        out.append(Extraction("date", m.group(), value, *m.span()))
    return out


SYMBOL = {"₩": "KRW", "￦": "KRW", "$": "USD", "€": "EUR", "£": "GBP", "¥": "JPY"}
UNIT = {"원": "KRW", "달러": "USD", "유로": "EUR", "엔": "JPY", "파운드": "GBP"}
SMALL = {"십": 10, "백": 100, "천": 1000}
LARGE = {"만": 10**4, "억": 10**8, "조": 10**12}


def parse_korean_number(s: str) -> Decimal:
    """'1억 2천만' → 120000000.

    십·백·천은 만 단위 안에서 더하고(section), 만·억·조를 만나면
    지금까지 모은 section에 곱해 total로 넘긴다.
    """
    total = section = Decimal(0)
    num: Decimal | None = None
    for m in P.MONEY_PART.finditer(s.replace(",", "")):
        if m["n"]:
            num = Decimal(m["n"])
        elif m["u"] in SMALL:
            section += (1 if num is None else num) * SMALL[m["u"]]
            num = None
        else:
            section += num or 0
            total += (section or 1) * LARGE[m["u"]]
            section, num = Decimal(0), None
    return total + section + (num or 0)


def extract_money(text: str) -> list[Extraction]:
    """정수로 통일한다. 센트는 반올림하되 원래 값은 detail['amount']에 남긴다."""
    out = []
    for m in P.MONEY.finditer(text):
        if m["sym"]:
            raw, currency = m["symnum"], SYMBOL[m["sym"]]
        elif m["code"]:
            raw, currency = m["codenum"], m["code"]
        else:
            raw, currency = m["num"], UNIT.get(m["unit"], m["unit"])
        amount = parse_korean_number(raw)
        value = int(amount.quantize(Decimal(1), ROUND_HALF_UP))
        out.append(Extraction("money", m.group(), value, *m.span(),
                              {"currency": currency, "amount": str(amount)}))
    return out


def extract_urls(text: str) -> list[Extraction]:
    """스킴과 호스트를 소문자로, www로 시작하면 https://를 붙인다. 경로는 대소문자를 유지한다."""
    out = []
    for m in P.URL.finditer(text):
        raw = m.group()
        while True:                         # 끝의 문장부호와 짝 없는 닫는 괄호를 벗긴다
            cut = P.URL_TAIL.sub("", raw)
            if cut.endswith(")") and cut.count(")") > cut.count("("):
                cut = cut[:-1]
            if cut == raw:
                break
            raw = cut
        head = m.end("port") if m["port"] else m.end("host")
        value = (f"{(m['scheme'] or 'https').lower()}://{m['host'].lower()}{m['port'] or ''}"
                 + text[head:m.start() + len(raw)])
        out.append(Extraction("url", raw, value, m.start(), m.start() + len(raw)))
    return out


EXTRACTORS = {"email": extract_emails, "phone": extract_phones, "date": extract_dates,
              "money": extract_money, "url": extract_urls}

# 겹칠 때 먼저 차지하는 순서. URL 안의 날짜(/2024/01/15/)나 숫자가 따로 잡히지 않게 한다.
PRIORITY = ("url", "email", "date", "phone", "money")


def extract_all(text: str) -> list[Extraction]:
    """다섯 종류를 모두 추출해 원문에 나온 순서로 돌려준다."""
    chosen: list[Extraction] = []
    for kind in PRIORITY:
        for item in EXTRACTORS[kind](text):
            if all(item.end <= c.start or c.end <= item.start for c in chosen):
                chosen.append(item)
    return sorted(chosen, key=lambda e: e.start)
