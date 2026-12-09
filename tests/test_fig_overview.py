"""図 1（AutoPMoB の全体像と本研究の位置づけ）の生成テスト.

仕様: docs/superpowers/specs/2026-09-07-w2-introduction-design.md §3
- PDF/PNG が生成される
- 自己完結に必要なラベル（本研究の段階・4 段階名・DB 規模・CSTR の 3 式・自由度）が図中にある
"""
import matplotlib

matplotlib.use("Agg")

import generate_figures_thesis as G


def _all_text(fig) -> str:
    parts = []
    for ax in fig.axes:
        parts.extend(t.get_text() for t in ax.texts)
    return " ".join(parts).replace("\n", " ")  # 折り返しの改行は空白に正規化


def test_overview_generates_files_and_labels(tmp_path):
    fig = G.overview(out_dir=tmp_path)
    texts = _all_text(fig)
    for needle in [
        "this study", "Equation-set retrieval", "Documents", "Extraction", "Equivalence",
        "Physical model", "11,146 equations", "361 sources",
        r"r_A = k", r"\exp(-E/RT)", "the 3 equations",
    ]:
        assert needle in texts, needle
    for ext in ("pdf", "png"):
        assert (tmp_path / f"fig_autopmob_overview.{ext}").stat().st_size > 0


def test_overview_with_out_dir_leaves_the_figures_of_the_thesis_untouched(tmp_path):
    """テストが修論の図を書き直さない（PDF は作成日時が入り、作り直すたびに中身が変わる）."""
    tracked = [G.FIG / f"fig_autopmob_overview.{ext}" for ext in ("pdf", "png")]
    before = [(f.read_bytes(), f.stat().st_mtime_ns) for f in tracked]
    G.overview(out_dir=tmp_path)
    assert [(f.read_bytes(), f.stat().st_mtime_ns) for f in tracked] == before


def test_overview_query_asks_for_the_dynamics_of_a_cstr_without_naming_the_concentration(tmp_path):
    """クエリの例文は「CSTR の動特性」（加納先生 2026-12-07：「濃度」を削る。本人 2026-12-09：図 1(b) も）."""
    texts = _all_text(G.overview(out_dir=tmp_path))
    assert "dynamics of a CSTR with a first-order reaction" in texts
    assert "concentration dynamics" not in texts


def test_overview_edges_match_shared_variables(tmp_path):
    """辺ラベルは共有変数（ODE-rate law: r_A, rate law-Arrhenius: k）に厳密対応する."""
    fig = G.overview(out_dir=tmp_path)
    labels = [t.get_text() for ax in fig.axes for t in ax.texts]
    assert G.OVERVIEW_EDGE_LABELS == [r"$r_A$", r"$k$"]
    for lab in G.OVERVIEW_EDGE_LABELS:
        assert lab in labels
