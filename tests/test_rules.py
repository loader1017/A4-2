"""과제 요구사항과 제약사항을 코드로 확인한다. 실행: python -m pytest"""
import ast
import csv
import json
import re
import subprocess
import sys
from collections import Counter
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from nlp_rules import patterns
from nlp_rules.aspect import analyze_aspects
from nlp_rules.extractor import extract_all, parse_korean_number
from nlp_rules.lexicon import expand, load, read_words
from nlp_rules.masking import luhn_ok, mask
from nlp_rules.sentiment import analyze, explain


def values(text, kind):
    return [e.value for e in extract_all(text) if e.type == kind]


# ── 기능 요구 1: 다섯 패턴 × 변형 3가지 이상, 정규화 ──
@pytest.mark.parametrize("kind, text, want", [
    ("email", "user@domain.com", "user@domain.com"),
    ("email", "user.name@sub.domain.co.kr입니다", "user.name@sub.domain.co.kr"),
    ("email", "A+b@My-Shop.IO", "a+b@my-shop.io"),
    ("phone", "010-1234-5678", "010-1234-5678"),
    ("phone", "01012345678", "010-1234-5678"),
    ("phone", "+82 10 1234 5678", "010-1234-5678"),
    ("phone", "(02)123-4567", "02-123-4567"),
    ("date", "2024년 1월 15일", "2024-01-15"),
    ("date", "2024/01/15", "2024-01-15"),
    ("date", "2024-1-5", "2024-01-05"),
    ("date", "'24.1.15", "2024-01-15"),
    ("money", "10,000원", 10000),
    ("money", "1억 2천만원", 120000000),
    ("money", "$100", 100),
    ("money", "1.5억 원", 150000000),
    ("url", "https://www.example.com/path?query=value", "https://www.example.com/path?query=value"),
    ("url", "www.example.com에서", "https://www.example.com"),
    ("url", "(http://a.co.kr:80/x).", "http://a.co.kr:80/x"),
])
def test_extract_and_normalize(kind, text, want):
    assert values(text, kind) == [want]


@pytest.mark.parametrize("text", [
    "a..b@x.com", "2024-13-45", "2023-02-29", "2024-01/15", "110-234-567890",
    "우리의 3원칙", "10,000명", "비율 3/4", "", "   ", "2024-01-155",
])
def test_no_false_extraction(text):
    assert extract_all(text) == []


def test_numbers_inside_url_are_not_extracted_again():
    assert [e.type for e in extract_all("https://n.com/2024/01/15/01012345678")] == ["url"]


def test_offsets_point_to_original_text():
    text = "문의 a@b.com, 02-123-4567, 3만원, (https://a.com/x)."
    items = extract_all(text)
    assert len(items) == 4
    assert all(text[e.start:e.end] == e.text for e in items)


def test_korean_number():
    assert [int(parse_korean_number(s)) for s in ("2천5백만", "3만 5천", "천만", "1조 200억 3천")] == [
        25_000_000, 35_000, 10_000_000, 1_020_000_003_000]


# ── 기능 요구 2: 부정어, 강조어, 이중부정 ──
def test_assignment_example():
    r = analyze("이 식당은 정말 맛있지 않았어요")
    assert [t.text for t in r.tokens] == ["이", "식당", "은", "정말", "맛있", "지", "않았어요"]
    assert (r.score, r.label) == (-3, "부정")
    assert "(+2) × (-1) × 1.5 = -3" in explain(r)


@pytest.mark.parametrize("text, score", [
    ("좋다", 2), ("좋지 않다", -2), ("매우 좋다", 3), ("안 좋다", -2),
    ("좋지 않은 것은 아니다", 2), ("감동하지 않을 수 없다", 2),
    ("나쁘지 않다", 2), ("감동이 없다", -2), ("공감이 안 간다", -1),
    ("재미없다", -2), ("최악이라 할 말이 없다", -3),    # 이유절의 '없다'는 뒤집지 않는다
    ("", 0), ("!!!", 0),
])
def test_score(text, score):
    assert analyze(text).score == score


def test_rules_can_be_turned_off():
    assert analyze("정말 좋지 않다", negation=False, intensifier=False).score == 2


def test_conjugation():
    assert {"느리", "느린", "느려", "느렸"} <= expand("느리다", "V")
    assert {"나빠", "나빴"} <= expand("나쁘다", "V")
    assert {"아름다운", "아름다워"} <= expand("아름답다", "B")
    assert {"훌륭한", "훌륭해", "훌륭했"} <= expand("훌륭하다", "V")
    assert {"빨라", "빨랐"} <= expand("빠르다", "V")


# ── 보너스 ──
def test_mask():
    assert mask("010-1234-5678") == "010-****-5678"
    assert mask("900101-1234567") == "900101-1******"
    assert mask("4111 1111 1111 1111") == "4111-****-****-1111"
    assert mask("서울특별시 강남구 테헤란로 123, 4층입니다").startswith("서울특별시 강남구 ***")
    assert luhn_ok("4111111111111111") and not luhn_ok("4111111111111112")


def test_aspect():
    got = {a: l for a, (l, _) in analyze_aspects("음식은 맛있는데 가격이 비싸요").items()}
    assert got == {"음식": "긍정", "가격": "부정"}


# ── 제약사항 ──
def test_only_builtin_re_and_only_in_patterns_file():
    for path in [ROOT / "main.py", *(ROOT / "nlp_rules").glob("*.py")]:
        tree = ast.parse(path.read_text(encoding="utf-8"))
        names = {a.name.split(".")[0] for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names}
        names |= {(n.module or "").split(".")[0] for n in ast.walk(tree)
                  if isinstance(n, ast.ImportFrom) and not n.level}
        assert "regex" not in names
        assert names - {"nlp_rules", ""} <= set(sys.stdlib_module_names)
        assert ("re" in names) == (path.name == "patterns.py")


def test_every_pattern_is_documented():
    source = (ROOT / "nlp_rules" / "patterns.py").read_text(encoding="utf-8")
    compiled = {k: v for k, v in vars(patterns).items() if isinstance(v, re.Pattern)}
    assert len(compiled) == source.count("re.compile(")
    for name, p in compiled.items():
        assert p.flags & re.VERBOSE and "#" in p.pattern, name
        head = source[:source.index(f"\n{name} = re.compile")].rsplit("\n\n", 1)[-1]
        assert all(tag in head for tag in ("[의도]", "[매칭]", "[제외]")), name


def test_data_sizes():
    assert load().size >= 200
    assert len(read_words("domain.csv")) >= 30
    assert not {w for w, _, _ in read_words("general.csv")} & {w for w, _, _ in read_words("domain.csv")}
    cases = [json.loads(s) for s in open(ROOT / "data/extraction_test.jsonl", encoding="utf-8")]
    groups = Counter(c["group"] for c in cases)
    assert len(cases) >= 50 and all(groups[k] >= 10 for k in ("email", "phone", "date", "money", "url"))

    def texts(name):
        with open(ROOT / "data" / name, encoding="utf-8") as f:
            return {r["text"] for r in csv.DictReader(f)}
    assert len(texts("nsmc_test.csv")) >= 100
    assert not texts("nsmc_test.csv") & texts("nsmc_train.csv")     # 학습·테스트가 섞이지 않았는지


def test_cli():
    def run(*args):
        return subprocess.run([sys.executable, "main.py", *args], cwd=ROOT, text=True,
                              capture_output=True, encoding="utf-8")
    out = run("--text", "a@b.com 정말 좋아요", "--json")
    assert json.loads(out.stdout)["sentiment"]["label"] == "긍정"
    masked = run("--text", "제 번호는 010-1234-5678", "--mask", "--json")
    assert "1234" not in masked.stdout                              # 가린 값이 다른 칸으로 새지 않는지
    assert run("--file", "없는파일.txt").returncode != 0


def test_leftover_after_extraction_is_not_scored():
    """'129,000원짜리'에서 금액을 빼고 남은 '짜리'가 '짜다'로 잡히던 오류의 재발 방지."""
    out = subprocess.run([sys.executable, "main.py", "--json", "--text", "129,000원짜리 정말 실망이에요"],
                         cwd=ROOT, text=True, capture_output=True, encoding="utf-8")
    assert json.loads(out.stdout)["sentiment"]["score"] == -3
