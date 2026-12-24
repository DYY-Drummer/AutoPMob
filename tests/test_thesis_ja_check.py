"""thesis/master_thesis_ja/check_thesis_ja.py（修士論文の日本語版の点検）の単体テスト."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "thesis" / "master_thesis_ja"))
import check_thesis_ja as cj  # noqa: E402


def test_banned_phrases_lists_each_phrase_once_with_its_file():
    texts = {"Introduction.tex": "精度を大幅に向上させた．大幅な差がある．", "Conclusion.tex": "数式の難しさによらない．"}
    assert cj.banned_phrases(texts) == ["Conclusion.tex: 難しさ", "Introduction.tex: 大幅"]


def test_banned_phrases_skips_comment_lines():
    assert cj.banned_phrases({"a.tex": "% 大幅に変えた\n本文．"}) == []


def test_tag_problems_reports_a_tag_that_is_not_closed():
    assert cj.tag_problems({"a.tex": "%<*one>\n文．\n%</one>\n%<*two>\n文．\n"}, "") == ["a.tex: tag two is not closed"]


def test_tag_problems_reports_a_tag_that_the_excerpt_reads_but_the_chapter_lacks():
    chapters = {"Introduction.tex": "%<*purpose>\n文．\n%</purpose>\n"}
    body = "\\ExcerptFrom{Introduction}{purpose}\n\\ExcerptFrom{Introduction}{gone}\n% \\ExcerptFrom{Introduction}{old}\n"
    assert cj.tag_problems(chapters, body) == ["excerpt_body.tex reads Introduction.tex {gone}, which has no such tag"]


def test_tag_problems_reports_a_close_without_an_open_and_a_tag_used_twice():
    tex = "%</one>\n%<*two>\n文．\n%</two>\n%<*two>\n文．\n%</two>\n"
    assert cj.tag_problems({"a.tex": tex}, "") == ["a.tex: tag one is closed but not open", "a.tex: tag two is used twice"]


def test_tag_problems_accepts_matching_tags():
    chapters = {"Conclusion.tex": "%<*future>\n文．\n%</future>\n"}
    assert cj.tag_problems(chapters, "\\ExcerptFrom{Conclusion}{future}\n") == []


def test_check_reports_a_body_over_the_limit_and_an_unresolved_reference(tmp_path):
    for name in cj.CHAPTERS + [cj.ABSTRACT]:
        (tmp_path / name).write_text("本文．\n", encoding="utf-8")
    (tmp_path / cj.EXCERPT_BODY).write_text("", encoding="utf-8")
    (tmp_path / "main.aux").write_text(r"\newlabel{thesis:endbody}{{5.3}{41}{}{section.5.3}{}}", encoding="utf-8")
    (tmp_path / "main.log").write_text("LaTeX Warning: Reference `sec:gone' on page 3 undefined on input line 12.", encoding="utf-8")
    assert cj.check(tmp_path) == ["the main text has 41 pages, over the limit of 40",
                                  "unresolved references or citations: sec:gone"]
    (tmp_path / "main.aux").write_text(r"\newlabel{thesis:endbody}{{5.3}{40}{}{section.5.3}{}}", encoding="utf-8")
    (tmp_path / "main.log").write_text("", encoding="utf-8")
    assert cj.check(tmp_path) == []


def test_the_chapter_files_have_no_banned_phrase_and_the_excerpt_tags_exist():
    """実物：章のファイルに禁句がなく、抜粋が読み込む目印がすべて章のファイルにあること."""
    chapters = {name: (cj.HERE / name).read_text(encoding="utf-8") for name in cj.CHAPTERS}
    texts = dict(chapters)
    texts[cj.ABSTRACT] = (cj.HERE / cj.ABSTRACT).read_text(encoding="utf-8")
    assert cj.banned_phrases(texts) == []
    assert cj.tag_problems(chapters, (cj.HERE / cj.EXCERPT_BODY).read_text(encoding="utf-8")) == []


AUX_THREE = "\n".join([r"\newlabel{app:prompts}{{Appendix A}{37}{}{chapter.1}{}}",
                       r"\newlabel{app:hyper}{{Appendix B}{41}{}{chapter.2}{}}",
                       r"\newlabel{app:papers}{{Appendix C}{43}{}{chapter.3}{}}",
                       r"\newlabel{sec:intro}{{1}{1}{}{chapter.1}{}}"])


def test_appendix_order_accepts_the_order_of_first_citation_and_an_uncited_last_appendix():
    chapters = {"Introduction.tex": "指示を示す（\\appref{app:prompts}）．", "Conclusion.tex": "値は\\appref{app:hyper}に，指示は\\appref{app:prompts}に示す．"}
    assert cj.appendix_order(chapters, AUX_THREE) == []


def test_appendix_order_reports_an_appendix_first_cited_after_a_later_letter():
    chapters = {"Introduction.tex": "値を示す（\\appref{app:hyper}）．", "Conclusion.tex": "指示を示す（\\appref{app:prompts}）．"}
    assert cj.appendix_order(chapters, AUX_THREE) == [
        "app:prompts (Appendix A) is first cited after app:hyper (Appendix B)"]


def test_appendix_order_reports_an_uncited_appendix_that_precedes_a_cited_one():
    chapters = {"Introduction.tex": "% \\appref{app:prompts}\n値を示す（\\appref{app:hyper}）．"}
    assert cj.appendix_order(chapters, AUX_THREE) == [
        "app:prompts (Appendix A) is not cited in the main text but precedes a cited appendix"]


def test_heading_repeats_reports_a_paragraph_that_starts_with_its_own_heading():
    tex = ("\\paragraph{LLM}\nLLM は，数式を選ぶ．\n\n\\paragraph{古典的検索のベースライン}\nベースラインは，順位付けする．\n\n"
           "\\paragraph{記号による変数の照合}\\label{sec:symbols}\n手法は，変数を記号だけで照合する．\n\n"
           "\\paragraph{LLM による生成}\nLLM は，知識を生成する．\n")
    assert cj.heading_repeats({"a.tex": tex}) == ["a.tex: the text after the heading「LLM」starts with the same words",
                                                 "a.tex: the text after the heading「古典的検索のベースライン」starts with the same words",
                                                 "a.tex: the text after the heading「LLM による生成」starts with the same words"]


def test_literal_reads_reports_the_verb_but_not_the_allowed_uses():
    texts = {"a.tex": "特徴量を読むモデルである．\n% ソースを読まない\n技術者が数式を読む労力は小さい．変数を数式の表現から読み取った．",
             "b.tex": "TRACE はソースを読まないうえ，データベースを読み込む費用がかかる．"}
    assert cj.literal_reads(texts) == ["a.tex: 特徴量を読むモデルであ", "b.tex: はソースを読まないうえ，"]


def test_the_chapter_files_follow_the_wording_rules():
    """実物：段落の見出しの直後に同じ語を繰り返さず、「読む」を「用いる」の意味で使っていないこと."""
    texts = {name: (cj.HERE / name).read_text(encoding="utf-8") for name in cj.CHAPTERS + [cj.ABSTRACT]}
    assert cj.heading_repeats(texts) == []
    assert cj.literal_reads(texts) == []


def test_the_main_file_reads_every_chapter_and_the_shared_numbers():
    """実物：main.tex が 5 つの章のファイルと要旨、論文と同じ数値・付録を読み込むこと."""
    main = (cj.HERE / "main.tex").read_text(encoding="utf-8")
    for name in cj.CHAPTERS:
        assert "\\input{%s}" % name[:-4] in main
    assert "\\input{Abstract}" in main
    assert "\\input{../../paper/cace/numbers}" in main
    assert "\\input{../../paper/cace/appendix}" in main
