# 修論の日本語版（先生に送るファイル）

## 2026-12-24 から：日本語版は LaTeX で書く
- 日本語版の原稿は `thesis/master_thesis_ja/` の章のファイルである（`Introduction.tex`、`ProblemFormulationAndMethods.tex`、
  `DatasetAndExperimentalSetup.tex`、`ResultsAndDiscussion.tex`、`Conclusion.tex`、`Abstract.tex`）。本文を直すときは、これらを直す。
- 体裁は先輩の修論のテンプレート（`thesis/TexSource/`）に合わせた（jsbook。章ごとにファイルを分け、図・表・式の番号は通し番号）。
- 数値のマクロ、図、生成した表、付録は、英語版と同じく `paper/cace/` のものを読み込む。
- 先生に送るのは PDF である（Word は使わない）。

| ファイル | 中身 |
|---|---|
| `修論本文_一洋_全体_日本語版_20261225.pdf` | 全体版（本文 33 ページ、全 101 ページ） |
| `修論本文_一洋_1.3_2.1_2.3節_20261225.pdf` | 抜粋（1.3 節、2.1〜2.3 節、3.2 節、4.5 節と、関連する記述。番号は全体版と同じ） |
| `修論本文_一洋_1.3_2.1_2.3節_20261225_修正箇所.pdf` | 抜粋に、12/16 版から変えた箇所のハイライトとコメントを付けたもの |

先生のコメントと対応は `docs/加藤先生コメント対応_修論_1.3_2.1_2.3節_2026-12-24.md` にある。

12/25 に、本人が貼った査読（言い回し、付録の順、文献一覧）を反映し、ファイルの日付を 12/25 にした（12/24 の名前のファイルは置き換えた。先生には送っていなかった）。対応は同じ対応表の「12/25 の査読への対応」にある。

付録は、本文で初めて引用する順に並べてある（A Prompts 〜 K Collected PDF files）。順は `thesis/master_thesis_ja/main.tex` の `\ThesisAppendix{名前}` の行で決まる。付録の文章は英語版と同じ `paper/cace/appendix.tex` で、英語版（論文と英語の修論）の付録の順は変えていないので、同じ付録の文字が日本語版と英語版で違う。

限界（Limitation）と今後の課題（Future Work）は、4 章の最後（4.4 節と 4.5 節、`ResultsAndDiscussion.tex`）にある（本人の指示、2026-12-24）。5 章（`Conclusion.tex`）は、まとめだけで、節に分けない。

### 作り方
```bash
cd thesis/master_thesis_ja && latexmk main.tex          # 全体版 main.pdf
python3 thesis/master_thesis_ja/check_thesis_ja.py       # 本文 40 ページ以下、未解決の参照、使わない語、抜粋の目印、付録の順、見出しの語の繰り返し、「読む」
python3 thesis/master_thesis_ja/build_excerpt.py         # 抜粋 excerpt.pdf（番号が全体版と同じことも確かめる）
~/.pyenv/versions/3.12.9/bin/python3 thesis/master_thesis_ja/annotate_excerpt.py   # 抜粋に修正箇所の注釈（PyMuPDF）
```
- 抜粋に入れる範囲は、章のファイルの `%<*名前>` と `%</名前>` の行で囲み、`excerpt_body.tex` の `\ExcerptFrom{ファイル}{名前}` で読み込む。
- できた PDF は、日付を付けた名前でこのフォルダーに写す。

## 2026-12-16 まで：Markdown から Word を作っていた（更新しない）
- `修論本文_一洋_全体_日本語版_20261215.md` / `.docx`、`全体/ch*.md`、`build_full.py`：本文全体の日本語版。
- `修論本文_一洋_1.3_2.1_2.3節_20261216.md` / `.docx`、`build_docx.py`：先生に送った 1.3 節、2.1 節、2.3 節。
- これらは 12/16 の時点の記録として残す。12/24 以降の変更（先生のコメントによる構成の変更、特徴量の番号の付け直し）は入っていない。
