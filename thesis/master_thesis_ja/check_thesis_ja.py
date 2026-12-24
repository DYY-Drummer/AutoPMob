"""修士論文（日本語版）の点検.

日本語版の本文は、このフォルダーの章のファイル（Introduction.tex など）に直接書く。
数値のマクロ、図、生成した表、付録は、英語版と同じく投稿論文 paper/cace/ のものを読み込む。

調べること
- 本文（1 章から結論の終わりまで。ページ番号は 1 から）が 40 ページ以下であること
- 解決していない参照と引用がないこと
- 著者名で引く引用が、著者名なしで印刷されていないこと
- 章のファイルと要旨に、使わないと決めた語（BANNED）がないこと
- 抜粋用の目印（%<*名前> と %</名前>）が対になっていて、抜粋（excerpt_body.tex）が読み込む目印がすべてあること
- 付録の記号（A, B, …）が、本文で最初に引用する順になっていること
- 段落の見出し（\\paragraph）の直後の文が、見出しと同じ語で始まっていないこと
- 「読む」を、手法やモデルが情報を「用いる」という意味で使っていないこと

使い方: 先に thesis/master_thesis_ja で latexmk main.tex を実行してから、
        python3 thesis/master_thesis_ja/check_thesis_ja.py
抜粋の番号が全体版と同じであることは、build_excerpt.py が抜粋を組むときに確かめる。
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "master_thesis"))
from check_thesis import BODY_PAGE_LIMIT, authorless, body_pages, unresolved  # noqa: E402  ページ数の上限とログの読み方は英語版と同じ

CHAPTERS = ["Introduction.tex", "ProblemFormulationAndMethods.tex", "DatasetAndExperimentalSetup.tex",
            "ResultsAndDiscussion.tex", "Conclusion.tex"]
ABSTRACT = "Abstract.tex"
EXCERPT_BODY = "excerpt_body.tex"

# 使わないと決めた語。理由は docs/作文技術チェックリスト.md と、先生方・本人の指摘による
BANNED = [
    "難しさ",                                   # 何が難しいのかを量で書く
    "大幅", "著しく", "非常に", "極めて", "劇的", "圧倒的",   # 主観的な程度の語。差は数値で書く
    "有意",                                     # 統計的検定を行っていない
    "未検証",                                   # 行っていない評価は「評価は行っていない」と書く
    "人手で確", "人手の確認",                      # ケースの確認は言語モデルによる判定として書く
    "またがらない", "未知の出典",                    # 分割は「同じソースに割り当てたケースは同じ側」と書く
    "本文化",                                   # 日本語にない語
]


def text_lines(tex: str) -> list:
    """コメントだけの行を除いた行."""
    return [ln for ln in tex.splitlines() if not ln.lstrip().startswith("%")]


def banned_phrases(texts: dict) -> list:
    """{ファイル名: 中身} から、使わないと決めた語を「ファイル名: 語」の形で（1 つの語は 1 ファイルにつき 1 回だけ）."""
    found = []
    for name, tex in texts.items():
        body = "\n".join(text_lines(tex))
        found += [f"{name}: {w}" for w in BANNED if w in body]
    return sorted(found)


def tags(tex: str) -> tuple:
    """章のファイルの目印を読む。(閉じている目印の名前の集合, 問題の一覧)."""
    closed, problems, open_name = set(), [], None
    for m in re.finditer(r"^%<(\*|/)([A-Za-z0-9]+)>\s*$", tex, flags=re.M):
        kind, name = m.groups()
        if kind == "*":
            if open_name is not None:
                problems.append(f"tag {open_name} is not closed")
            if name in closed:
                problems.append(f"tag {name} is used twice")
            open_name = name
        elif name == open_name:
            closed.add(name)
            open_name = None
        else:
            problems.append(f"tag {name} is closed but not open")
    if open_name is not None:
        problems.append(f"tag {open_name} is not closed")
    return closed, problems


def tag_problems(chapters: dict, excerpt_body: str) -> list:
    """目印の対応の問題と、抜粋が読み込むのに章のファイルにない目印."""
    problems, available = [], {}
    for name, tex in chapters.items():
        closed, bad = tags(tex)
        available[name] = closed
        problems += [f"{name}: {b}" for b in bad]
    for stem, tag in re.findall(r"\\ExcerptFrom\{([^{}]+)\}\{([^{}]+)\}", "\n".join(text_lines(excerpt_body))):
        if tag not in available.get(stem + ".tex", set()):
            problems.append(f"{EXCERPT_BODY} reads {stem}.tex {{{tag}}}, which has no such tag")
    return problems


def appendix_order(chapters: dict, aux: str) -> list:
    """付録の記号（A, B, …）が、本文で最初に引用する順になっていない付録.

    chapters は {章のファイル名: 中身} で、本文の順に並べる。本文から引用しない付録は、引用する付録のあとに置く。
    """
    letters = {m.group(1): m.group(2) for m in re.finditer(r"\\newlabel\{(app:[^{}]+)\}\{\{Appendix ([A-Z])\}", aux)}
    body = "\n".join("\n".join(text_lines(tex)) for tex in chapters.values())
    first: dict = {}
    for m in re.finditer(r"\\(?:appref|ref|secref)\{(app:[^{}]+)\}", body):
        first.setdefault(m.group(1), m.start())
    ordered = sorted(letters, key=letters.get)
    cited = [name for name in ordered if name in first]
    problems = [f"{a} (Appendix {letters[a]}) is first cited after {b} (Appendix {letters[b]})"
                for a, b in zip(cited, cited[1:]) if first[a] > first[b]]
    last_cited = max((letters[name] for name in cited), default="")
    problems += [f"{name} (Appendix {letters[name]}) is not cited in the main text but precedes a cited appendix"
                 for name in ordered if name not in first and letters[name] < last_cited]
    return problems


# 見出しの語のすぐあとに続くと、見出しの語を主語や主題として繰り返したことになる文字
HEADING_FOLLOW = set("はがをにでとも，の")


def heading_repeats(texts: dict) -> list:
    """\\paragraph の見出しの直後の文が、見出しと同じ語（見出しの全体、最後の「の」より後ろ、最初の語）で始まる箇所."""
    found = []
    for name, tex in texts.items():
        body = "\n".join(text_lines(tex))
        for m in re.finditer(r"\\paragraph\{([^{}]+)\}(?:\\label\{[^{}]*\})?\s*", body):
            head, rest = m.group(1), body[m.end():]
            for word in dict.fromkeys([head, head.rsplit("の", 1)[-1], re.split(r"[ の]", head, maxsplit=1)[0]]):
                if len(word) >= 2 and rest.startswith(word) and rest[len(word):].lstrip(" ~")[:1] in HEADING_FOLLOW:
                    found.append(f"{name}: the text after the heading「{head}」starts with the same words")
                    break
    return found


# 「読む」は、人が文章を読むときにだけ使う。手法やモデルが情報を使うことは「用いる」「入力とする」と書く
READ_ALLOWED = ["技術者が数式を読む", "読み取", "読み込"]
READ_CONTEXT = 5   # 見つけた箇所の前後に示す文字の数


def literal_reads(texts: dict) -> list:
    """「読む」を「用いる」の意味で使っている箇所を「ファイル名: 前後の文字」の形で."""
    found = []
    for name, tex in texts.items():
        for line in text_lines(tex):
            allowed = [(i, i + len(ok)) for ok in READ_ALLOWED for i in range(len(line)) if line.startswith(ok, i)]
            for m in re.finditer(r"読[まみむめもん]", line):
                if not any(a <= m.start() < b for a, b in allowed):
                    found.append(f"{name}: {line[max(0, m.start() - READ_CONTEXT):m.end() + READ_CONTEXT]}")
    return found


def check(thesis: Path = HERE, report: list | None = None) -> list:
    report = [] if report is None else report
    failures = []
    aux = (thesis / "main.aux").read_text(encoding="utf-8")
    n = body_pages(aux)
    report.append(f"main text: {n} pages (limit {BODY_PAGE_LIMIT})")
    if n > BODY_PAGE_LIMIT:
        failures.append(f"the main text has {n} pages, over the limit of {BODY_PAGE_LIMIT}")
    log = (thesis / "main.log").read_text(encoding="utf-8", errors="replace")
    if names := unresolved(log):
        failures.append(f"unresolved references or citations: {', '.join(names)}")
    if names := authorless(log):
        failures.append(f"citations printed without their author names: {', '.join(names)}")
    chapters = {name: (thesis / name).read_text(encoding="utf-8") for name in CHAPTERS}
    texts = dict(chapters)
    texts[ABSTRACT] = (thesis / ABSTRACT).read_text(encoding="utf-8")
    if found := banned_phrases(texts):
        failures.append(f"banned phrases: {'; '.join(found)}")
    failures += tag_problems(chapters, (thesis / EXCERPT_BODY).read_text(encoding="utf-8"))
    failures += appendix_order(chapters, aux)
    failures += heading_repeats(texts)
    if found := literal_reads(texts):
        failures.append(f"「読む」 used for a method or a model: {'; '.join(found)}")
    return failures


def main() -> int:
    report: list = []
    failures = check(report=report)
    print("\n".join(report))
    for line in failures:
        print("FAIL", line)
    print("all checks passed" if not failures else f"{len(failures)} check(s) failed")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
