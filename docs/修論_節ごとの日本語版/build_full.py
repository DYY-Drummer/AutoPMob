"""修士論文の本文の全体（第 1〜5 章）の日本語版を、Word のファイルにする。

usage: python3 build_full.py 出力.docx      （リポジトリのフォルダーで実行する）

原稿は 全体/ch*.md（Markdown、数式は LaTeX）。数値と番号は、修士論文と同じマクロで書く。
  \\Name{}                       paper/cace/numbers.tex の数値（本文の中の {,} は , にする）
  \\ref{label}                   thesis/master_thesis/main.aux の節・図・表・式の番号（付録は A, B, …）
  \\cite{key1,key2}              同じ aux の文献番号 → [n, m]
  \\rowsfrom{generated/tab_byk}  paper/cace/generated/ の表の行
  \\rowsfromlabels{generated/tab_check}{見出し1;;見出し2;;…}  同じ表の行で、各行の最初の列を日本語に差し替える
このスクリプトは、(1) マクロを値に置き換え、(2) 引用した文献の一覧を main.bbl から足し、
(3) 置き換えた原稿を出力と同じ名前の .md に書き、(4) build_docx.py と同じ体裁で Word に変換する。
図は thesis/master_thesis/figures/ の PNG を使う。修士論文を作り直したあとに実行する（aux と bbl を読むため）。
"""
import re
import subprocess
import sys
import tempfile
from pathlib import Path

import build_docx

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
PAPER = REPO / "paper" / "cace"
THESIS = REPO / "thesis" / "master_thesis"
PARTS = HERE / "全体"
MATH = re.compile(r"(\$\$.*?\$\$|\$[^$\n]*\$)", re.S)
# LaTeX commands of the manuscript that are not numbers and must never be taken for one
RESERVED = {"Top", "Big", "Delta", "Gamma", "Omega", "Sigma", "Pi", "Phi", "Lambda", "Theta"}


def load_numbers() -> dict:
    numbers = {}
    for line in (PAPER / "numbers.tex").read_text(encoding="utf-8").splitlines():
        m = re.fullmatch(r"\\newcommand\{\\([A-Za-z]+)\}\{(.*)\}", line.strip())
        if m:
            numbers[m.group(1)] = m.group(2)
    clash = RESERVED & set(numbers)
    if clash:
        sys.exit(f"a number macro has the name of a LaTeX command: {sorted(clash)}")
    return numbers


def load_aux() -> tuple:
    aux = (THESIS / "main.aux").read_text(encoding="utf-8", errors="replace")
    labels = {k: v.replace("Appendix ", "") for k, v in re.findall(r"\\newlabel\{([^}]+)\}\{\{([^}]*)\}", aux)}
    cites = {k: int(n) for k, n in re.findall(r"\\bibcite\{([^}]+)\}\{\{(\d+)\}", aux)}
    return labels, cites


def rows_from(name: str, labels: str = "") -> str:
    """The rows of a generated LaTeX table as rows of a Markdown table.

    With labels (separated by ;;), the first cell of each row is replaced, row by row.
    """
    rows = []
    for line in (PAPER / f"{name}.tex").read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line.endswith("\\\\"):
            rows.append([c.strip().replace("{,}", ",").replace("--", "–") for c in line[:-2].split("&")])
    if labels:
        first = labels.split(";;")
        if len(first) != len(rows):
            sys.exit(f"{name}: {len(rows)} rows but {len(first)} labels")
        for row, label in zip(rows, first):
            row[0] = label
    return "\n".join("| " + " | ".join(row) + " |" for row in rows)


def expand(text: str, numbers: dict, labels: dict, cites: dict, used: set) -> str:
    def ref(m):
        if m.group(1) not in labels:
            sys.exit(f"unknown label: {m.group(1)}")
        return labels[m.group(1)]

    def cite(m):
        keys = [k.strip() for k in m.group(1).split(",")]
        for k in keys:
            if k not in cites:
                sys.exit(f"unknown citation: {k}")
        used.update(keys)
        return "[" + ", ".join(str(n) for n in sorted(cites[k] for k in keys)) + "]"

    def number(m):
        return numbers[m.group(1)] if m.group(1) in numbers else m.group(0)

    text = re.sub(r"\\rowsfromlabels\{([^}]+)\}\{([^}]+)\}", lambda m: rows_from(m.group(1), m.group(2)), text)
    text = re.sub(r"\\rowsfrom\{([^}]+)\}", lambda m: rows_from(m.group(1)), text)
    text = re.sub(r"\\ref\{([^}]+)\}", ref, text)
    text = re.sub(r"\\cite\{([^}]+)\}", cite, text)
    text = re.sub(r"\\([A-Za-z]+)(?:\{\})?", number, text)
    # in running text the thousands separator is a plain comma; inside an equation {,} stays
    pieces = MATH.split(text)
    text = "".join(p if i % 2 else p.replace("{,}", ",") for i, p in enumerate(pieces))
    left = sorted({m.group(0) for m in re.finditer(r"\\[A-Z][A-Za-z]*", text)} - {"\\" + r for r in RESERVED})
    if left:
        sys.exit(f"macros left unexpanded (a misspelled name?): {left}")
    return text


def references(used: set, cites: dict) -> str:
    """The cited entries of the thesis bibliography as plain text, in the order of their numbers."""
    bbl = (THESIS / "main.bbl").read_text(encoding="utf-8")
    bbl = "\n".join(line for line in bbl.splitlines() if not line.startswith("%"))
    items = re.findall(r"\\bibitem\[.*?\]\{([^}]+)\}\n(.*?)(?=\\bibitem\[|\\end\{thebibliography\})", bbl, re.S)
    body = {key: " ".join(text.split()) for key, text in items}
    preamble = (r"\newcommand{\bibinfo}[2]{#2}\newcommand{\newblock}{}\newcommand{\DOIprefix}{doi:}"
                r"\newcommand{\doi}[1]{#1}\newcommand{\URLprefix}{URL: }\newcommand{\path}[1]{#1}"
                r"\newcommand{\ArXivprefix}{arXiv:}\newcommand{\natexlab}[1]{#1}")
    keys = sorted(used, key=lambda k: cites[k])
    latex = preamble + "\n\n" + "\n\n".join(f"REF{cites[k]}END {body[k]}" for k in keys)
    plain = subprocess.run(["pandoc", "-f", "latex", "-t", "plain", "--wrap=none"], input=latex, text=True,
                           capture_output=True, check=True).stdout
    entries = [re.sub(r"^REF(\d+)END ", r"[\1] ", p.strip()) for p in plain.split("\n\n") if p.strip()]
    if len(entries) != len(keys) or not all(e.startswith("[") for e in entries):
        sys.exit("the reference list did not convert entry by entry")
    return "\n\n".join(entries)


def main() -> None:
    out = Path(sys.argv[1]).resolve()
    numbers = load_numbers()
    labels, cites = load_aux()
    used = set()
    source = "\n\n".join(p.read_text(encoding="utf-8").strip() for p in sorted(PARTS.glob("*.md")))
    text = expand(source, numbers, labels, cites, used)
    text += "\n\n# 参考文献\n\n番号は，修士論文の参考文献リストの番号である．\n\n" + references(used, cites) + "\n"
    expanded = out.with_suffix(".md")
    expanded.write_text(text, encoding="utf-8")
    with tempfile.TemporaryDirectory() as tmp:
        ref = Path(tmp) / "reference.docx"
        with open(ref, "wb") as fh:
            subprocess.run(["pandoc", "--print-default-data-file", "reference.docx"], stdout=fh, check=True)
        build_docx.style_reference(ref)
        subprocess.run(["pandoc", str(expanded), "-f", "markdown", "-t", "docx", "--reference-doc", str(ref),
                        "--resource-path", str(THESIS), "-o", str(out)], check=True)
    build_docx.finish(out)
    build_docx.drop_folder_entries(out)
    print("wrote", expanded.name, "and", out.name, f"({len(used)} references)")


if __name__ == "__main__":
    main()
