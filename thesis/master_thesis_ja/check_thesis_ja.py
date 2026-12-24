"""修士論文（日本語版）の点検.

日本語版の本文は、このフォルダーの章のファイル（Introduction.tex など）に直接書く。
数値のマクロ、図、生成した表、付録は、英語版と同じく投稿論文 paper/cace/ のものを読み込む。

調べること
- 本文（1 章から結論の終わりまで。ページ番号は 1 から）が 40 ページ以下であること
- 解決していない参照と引用がないこと
- 著者名で引く引用が、著者名なしで印刷されていないこと
- 章のファイルと要旨に、使わないと決めた語（BANNED）がないこと
- 抜粋用の目印（%<*名前> と %</名前>）が対になっていて、抜粋（excerpt_body.tex）が読み込む目印がすべてあること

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


def check(thesis: Path = HERE, report: list | None = None) -> list:
    report = [] if report is None else report
    failures = []
    n = body_pages((thesis / "main.aux").read_text(encoding="utf-8"))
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
