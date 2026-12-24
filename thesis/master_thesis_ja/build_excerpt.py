"""先生に送る抜粋（excerpt.pdf）を組み、番号が全体版と同じであることを確かめる.

先に全体版を組む（このディレクトリで latexmk main.tex）。そのあと:
    python3 thesis/master_thesis_ja/build_excerpt.py

1. uplatex excerpt.tex を 1 回走らせ、抜粋が引用する文献を調べる。
2. 全体版の文献一覧（main.bbl）から、引用した文献だけを全体版の番号のまま抜き出し、excerpt.bbl を書く。
3. uplatex をあと 2 回走らせ、dvipdfmx で excerpt.pdf にする。
4. 抜粋の節、式、図、表の番号（名前に x: を付けたラベル）と文献の番号を、全体版（main.aux）と比べる。
   解決できない参照や引用が残っていないかも見る。1 つでも違えば、終了コード 1 で止まる。
"""
from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
LATEX = ["uplatex", "-interaction=nonstopmode", "-halt-on-error", "excerpt.tex"]


def run(cmd: list[str]) -> None:
    r = subprocess.run(cmd, cwd=HERE, capture_output=True, text=True, errors="replace")
    if r.returncode != 0:
        print(r.stdout[-3000:])
        sys.exit("failed: " + " ".join(cmd))


def labels(aux: str) -> dict[str, str]:
    """\\newlabel{名前}{{番号}{ページ}…} の番号を取り出す."""
    return {m.group(1): m.group(2) for m in re.finditer(r"\\newlabel\{([^}]+)\}\{\{((?:[^{}]|\{[^{}]*\})*)\}", aux)}


def bibcites(aux: str) -> dict[str, str]:
    return {m.group(1): m.group(2) for m in re.finditer(r"\\bibcite\{([^}]+)\}\{\{(\d+)\}", aux)}


def write_bbl() -> list[str]:
    """抜粋が引用した文献だけを、全体版の番号のまま excerpt.bbl に書く."""
    cited: list[str] = []
    for m in re.finditer(r"\\citation\{([^}]*)\}", (HERE / "excerpt.aux").read_text(encoding="utf-8")):
        for key in m.group(1).split(","):
            if key.strip() and key.strip() not in cited:
                cited.append(key.strip())
    bbl = (HERE / "main.bbl").read_text(encoding="utf-8")
    body = bbl[bbl.index("\\begin{thebibliography}"):bbl.index("\\end{thebibliography}")]
    parts = re.split(r"(?m)^(?=%Type = |\\bibitem)", body)
    head, entries, pending = parts[0], [], ""
    for part in parts[1:]:
        if part.startswith("%Type"):
            pending = part
            continue
        entries.append(pending + part)
        pending = ""
    out = [head]
    missing = set(cited)
    for number, entry in enumerate(entries, start=1):
        key = re.search(r"\\bibitem\[(?:[^\]]|\n)*?\]\{([^}]+)\}", entry).group(1)
        if key in cited:
            out.append("\\setcounter{NAT@ctr}{%d}\n" % (number - 1) + entry)
            missing.discard(key)
    if missing:
        sys.exit("not in main.bbl: %s" % sorted(missing))
    out.append("\\end{thebibliography}\n")
    (HERE / "excerpt.bbl").write_text("".join(out), encoding="utf-8")
    return cited


def main() -> None:
    for need in ["main.aux", "main.bbl"]:
        if not (HERE / need).exists():
            sys.exit("build the thesis first: latexmk main.tex (%s is missing)" % need)
    (HERE / "excerpt.bbl").unlink(missing_ok=True)
    run(LATEX)
    cited = write_bbl()
    run(LATEX)
    run(LATEX)
    run(["dvipdfmx", "-q", "-o", "excerpt.pdf", "excerpt.dvi"])

    main_aux = (HERE / "main.aux").read_text(encoding="utf-8")
    ex_aux = (HERE / "excerpt.aux").read_text(encoding="utf-8")
    log = (HERE / "excerpt.log").read_text(encoding="utf-8", errors="replace")
    full, part = labels(main_aux), labels(ex_aux)
    problems = []
    checked = 0
    for name, number in part.items():
        if not name.startswith("x:"):
            problems.append("label without the prefix: %s" % name)
            continue
        checked += 1
        if full.get(name[2:]) != number:
            problems.append("%s: excerpt %s, thesis %s" % (name[2:], number, full.get(name[2:])))
    full_cite, part_cite = bibcites(main_aux), bibcites(ex_aux)
    for key in cited:
        if full_cite.get(key) != part_cite.get(key):
            problems.append("citation %s: excerpt %s, thesis %s" % (key, part_cite.get(key), full_cite.get(key)))
    for line in log.splitlines():
        if "undefined" in line and ("Reference" in line or "Citation" in line):
            problems.append(line.strip())
        if "multiply defined" in line:
            problems.append(line.strip())
    print("labels checked: %d, citations checked: %d" % (checked, len(cited)))
    if problems:
        print("\n".join(problems))
        sys.exit(1)
    print("excerpt.pdf: all numbers match the thesis")


if __name__ == "__main__":
    main()
