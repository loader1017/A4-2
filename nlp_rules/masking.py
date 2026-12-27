"""보너스 1: 개인정보 탐지와 마스킹."""
from __future__ import annotations

from . import patterns as P
from .extractor import Extraction, extract_emails, extract_phones


def luhn_ok(digits: str) -> bool:
    """카드번호 검증식. 오른쪽에서 짝수 번째 숫자를 2배 해 더한 합이 10의 배수인지 본다."""
    total = 0
    for i, ch in enumerate(reversed(digits)):
        n = int(ch) * (2 if i % 2 else 1)
        total += n - 9 if n > 9 else n
    return total % 10 == 0


def _mask_phone(value: str) -> str:
    parts = value.split("-")
    if len(parts) == 3:                     # 010-1234-5678 → 010-****-5678
        return f"{parts[0]}-{'*' * len(parts[1])}-{parts[2]}"
    return value                            # 1588-1234 대표번호는 개인정보가 아니다


def _mask_email(value: str) -> str:
    local, domain = value.split("@")
    keep = 2 if len(local) > 3 else 1
    return f"{local[:keep]}{'*' * max(3, len(local) - keep)}@{domain}"


def find_private(text: str) -> list[tuple[Extraction, str]]:
    """(탐지 결과, 마스킹 문자열) 목록. 앞 순서가 우선권을 갖는다."""
    found: list[tuple[Extraction, str]] = []

    def add(item: Extraction, masked: str) -> None:
        if all(item.end <= f.start or f.end <= item.start for f, _ in found):
            found.append((item, masked))

    for m in P.RRN.finditer(text):
        add(Extraction("rrn", m.group(), m.group(), *m.span()),
            f"{m['birth']}-{m['sex']}******")
    for m in P.CARD.finditer(text):
        digits = "".join(c for c in m.group() if c.isdigit())
        # 검증식에 실패해도 가린다. 오타 난 카드번호를 노출하는 쪽이 더 위험하다.
        add(Extraction("card", m.group(), digits, *m.span(), {"luhn": luhn_ok(digits)}),
            f"{m['first']}-****-****-{m['last']}")
    for m in P.ADDRESS.finditer(text):
        add(Extraction("address", m.group(), m.group(), *m.span()), f"{m['region']} ***")
    for e in extract_emails(text):
        add(e, _mask_email(e.value))
    for e in extract_phones(text):
        add(e, _mask_phone(e.value))
    return sorted(found, key=lambda f: f[0].start)


def mask(text: str) -> str:
    """개인정보를 가린 문장. 뒤에서부터 바꿔야 앞쪽 위치가 밀리지 않는다."""
    for item, masked in reversed(find_private(text)):
        text = text[:item.start] + masked + text[item.end:]
    return text
