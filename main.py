"""규칙 기반 정보 추출 + 감성 분석 통합 파이프라인.

  python main.py --text "문의: a@b.com, 정말 맛있지 않았어요"
  python main.py --file 문의.txt      한 줄에 한 문장
  python main.py                      대화형 입력
"""
import argparse
import json
import sys

from nlp_rules.aspect import analyze_aspects
from nlp_rules.extractor import KOREAN, extract_all
from nlp_rules.masking import mask
from nlp_rules.sentiment import analyze, explain


def run(text: str, as_json: bool, do_mask: bool) -> str:
    items, senti, aspects = extract_all(text), analyze(text), analyze_aspects(text)
    # 주소·URL 속 글자가 감성어로 잡히지 않도록 추출된 부분은 빼고 분석한다
    if items:
        rest = text
        for e in reversed(items):
            rest = rest[:e.start] + " " + rest[e.end:]
        senti, aspects = analyze(rest), analyze_aspects(rest)
    shown = mask(text) if do_mask else text

    if as_json:
        extracted = [] if do_mask else [
            {"type": e.type, "text": e.text, "value": e.value, **e.detail} for e in items]
        return json.dumps({
            "text": shown, "extracted": extracted,
            "sentiment": {"label": senti.label, "strength": senti.strength, "score": senti.score},
            "aspects": {a: {"label": l, "score": s} for a, (l, s) in aspects.items()},
        }, ensure_ascii=False, indent=2)

    if do_mask:                 # 가리라고 했으면 추출값도 화면에 내보내지 않는다
        return f"=== 개인정보 마스킹 ===\n{shown}\n\n최종 판정: {senti.label} ({senti.score:g})"

    out = ["=== 정보 추출 결과 ===", f'입력: "{text}"']
    for e in items:
        unit = f" {e.detail['currency']}" if "currency" in e.detail else ""
        changed = f"  ← {e.text}" if str(e.value) != e.text else ""
        out.append(f"- {KOREAN[e.type]}: {e.value}{unit}{changed}")
    if not items:
        out.append("- 없음")
    out += ["", "=== 감성 분석 과정 ===", explain(senti)]
    if aspects:
        out += ["", "=== 속성별 감성 ==="]
        out += [f"- {a}: {l} ({s:g})" for a, (l, s) in aspects.items()]
    return "\n".join(out)


def main() -> None:
    ap = argparse.ArgumentParser(description="규칙 기반 정보 추출 + 감성 분석")
    src = ap.add_mutually_exclusive_group()
    src.add_argument("--text", help="분석할 문장")
    src.add_argument("--file", help="한 줄에 한 문장씩 적은 UTF-8 텍스트 파일")
    ap.add_argument("--mask", action="store_true", help="개인정보를 가린 문장만 출력")
    ap.add_argument("--json", action="store_true", help="JSON으로 출력")
    a = ap.parse_args()

    if a.text is not None:
        lines = [a.text]
    elif a.file:
        try:
            with open(a.file, encoding="utf-8") as f:
                lines = [s.strip() for s in f if s.strip()]
        except OSError as e:
            sys.exit(f"파일을 열 수 없습니다: {e}")
    else:
        print("문장을 입력하세요 (빈 줄이면 종료)")
        lines = iter(lambda: input("> ").strip(), "")
    try:
        for s in lines:
            print(run(s, a.json, a.mask), end="\n\n")
    except (EOFError, KeyboardInterrupt):
        print()


if __name__ == "__main__":
    main()
