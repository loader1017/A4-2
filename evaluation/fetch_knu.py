"""KNU 한국어 감성사전을 내려받는다(사전 비교 실험에만 필요, 약 1.2MB).

출처: 군산대학교 Data Intelligence Lab, https://github.com/park1200656/KnuSentiLex
저장소에 라이선스 표기가 없어 이 레포에는 포함하지 않고 직접 받게 했다.
"""
import urllib.request

from common import DATA

URL = "https://raw.githubusercontent.com/park1200656/KnuSentiLex/master/data/SentiWord_info.json"

if __name__ == "__main__":
    out = DATA / "external" / "SentiWord_info.json"
    out.parent.mkdir(exist_ok=True)
    urllib.request.urlretrieve(URL, out)
    print(f"저장: {out} ({out.stat().st_size:,} bytes)")
