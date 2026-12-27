"""모든 평가를 실행하고 results/와 docs/를 갱신한다."""
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent

if __name__ == "__main__":
    # 앞의 네 개는 서로 의존하지 않아 동시에 돌리고, 그래프는 결과가 나온 뒤 그린다
    names = ["eval_extraction.py", "eval_sentiment.py", "compare_tfidf.py", "eval_aspect.py"]
    procs = [subprocess.Popen([sys.executable, str(HERE / n)], stdout=subprocess.PIPE, text=True,
                              encoding="utf-8", env=None) for n in names]
    codes = []
    for p in procs:
        print(p.communicate()[0])
        codes.append(p.returncode)
    codes.append(subprocess.run([sys.executable, str(HERE / "make_figures.py")]).returncode)
    sys.exit(any(codes))
