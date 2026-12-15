"""Markdown（数式は LaTeX）の原稿から、先生に送る Word ファイルを作る。

usage: python3 build_docx.py 原稿.md 出力.docx

手順: (1) pandoc の既定のテンプレートに、A4・余白 25 mm・日本語のフォントと見出しの体裁を設定する、
(2) pandoc で Word に変換する（数式は Word の数式になる）、(3) 表の罫線と文字の大きさを整える。
python-docx と pandoc を使う。リポジトリのフォルダーで実行すると python-docx が使える。
"""
import copy
import re
import subprocess
import sys
import tempfile
import unicodedata
import zipfile
from pathlib import Path

import docx
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_TAB_ALIGNMENT
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Mm, Pt, RGBColor
from docx.section import Section
from docx.text.paragraph import Paragraph

MINCHO, GOTHIC, SERIF, SANS = "游明朝", "游ゴシック", "Times New Roman", "Arial"
BODY_PT = 10.5
TEXT_WIDTH = Mm(160)   # A4 minus the two 25 mm margins


def set_fonts(rpr_parent, latin: str, east_asian: str) -> None:
    """Set the Latin and the East Asian font on a style element (creates w:rPr and w:rFonts when missing)."""
    rpr = rpr_parent.find(qn("w:rPr"))
    if rpr is None:
        rpr = OxmlElement("w:rPr")
        rpr_parent.append(rpr)
    fonts = rpr.find(qn("w:rFonts"))
    if fonts is None:
        fonts = OxmlElement("w:rFonts")
        rpr.insert(0, fonts)
    for attr in ("w:asciiTheme", "w:hAnsiTheme", "w:eastAsiaTheme", "w:cstheme"):
        if fonts.get(qn(attr)) is not None:
            del fonts.attrib[qn(attr)]
    fonts.set(qn("w:ascii"), latin)
    fonts.set(qn("w:hAnsi"), latin)
    fonts.set(qn("w:cs"), latin)
    fonts.set(qn("w:eastAsia"), east_asian)


def set_page(document) -> None:
    sect = Section(document.element.body.get_or_add_sectPr(), document.part)
    sect.page_width, sect.page_height = Mm(210), Mm(297)
    sect.left_margin = sect.right_margin = sect.top_margin = sect.bottom_margin = Mm(25)
    sect.header_distance = sect.footer_distance = Mm(12.5)
    sect.gutter = Mm(0)


def style_reference(path: Path) -> None:
    d = docx.Document(str(path))
    set_page(d)
    styles = d.styles

    defaults = styles.element.find(qn("w:docDefaults")).find(qn("w:rPrDefault"))
    set_fonts(defaults, SERIF, MINCHO)

    def para(name, size, bold=False, east=MINCHO, latin=SERIF, before=0, after=0, align=None, indent_chars=0,
             line=1.3, keep_next=False):
        st = styles[name]
        st.font.size, st.font.bold, st.font.italic = Pt(size), bold, False
        st.font.color.rgb = RGBColor(0, 0, 0)
        set_fonts(st.element, latin, east)
        pf = st.paragraph_format
        pf.space_before, pf.space_after, pf.line_spacing = Pt(before), Pt(after), line
        pf.keep_with_next = keep_next
        pf.keep_together = keep_next   # a heading or caption of several lines stays on one page
        if align is not None:
            pf.alignment = align
        pf.first_line_indent = Pt(indent_chars / 100 * size)   # python-docx puts w:ind where the schema wants it
        st.element.pPr.find(qn("w:ind")).set(qn("w:firstLineChars"), str(indent_chars))

    both = WD_ALIGN_PARAGRAPH.JUSTIFY
    para("Normal", BODY_PT, align=both)
    para("Body Text", BODY_PT, align=both, indent_chars=100)
    para("First Paragraph", BODY_PT, align=both, indent_chars=100)
    para("Compact", BODY_PT, align=both)
    para("Title", 15, bold=True, east=GOTHIC, latin=SANS, after=6, align=WD_ALIGN_PARAGRAPH.CENTER, line=1.2)
    para("Author", BODY_PT, align=WD_ALIGN_PARAGRAPH.CENTER)
    para("Date", BODY_PT, after=12, align=WD_ALIGN_PARAGRAPH.CENTER)
    para("Heading 1", 14, bold=True, east=GOTHIC, latin=SANS, before=18, after=6, line=1.2, keep_next=True)
    para("Heading 2", 12, bold=True, east=GOTHIC, latin=SANS, before=12, after=4, line=1.2, keep_next=True)
    para("Heading 3", 11, bold=True, east=GOTHIC, latin=SANS, before=9, after=3, line=1.2, keep_next=True)
    # a minor heading without a number, on its own line (the \\paragraph of the English text)
    para("Heading 4", BODY_PT, bold=True, east=GOTHIC, latin=SANS, before=7, after=1, line=1.2, keep_next=True)
    para("Table Caption", 9.5, before=8, after=3, line=1.2, keep_next=True)
    # a figure: the picture is centered and stays with its caption, which is set below it
    para("Captioned Figure", BODY_PT, before=8, align=WD_ALIGN_PARAGRAPH.CENTER, keep_next=True)
    para("Image Caption", 9.5, before=3, after=8, line=1.2)
    d.save(str(path))


def border(tag: str, size: int) -> OxmlElement:
    el = OxmlElement(tag)
    for k, v in (("w:val", "single" if size else "nil"), ("w:sz", str(size)), ("w:space", "0"), ("w:color", "000000")):
        el.set(qn(k), v)
    return el


def japanese_layout(document) -> None:
    """Settings that Word itself writes for a Japanese document.

    Without w:useFELayout Word skips the East Asian layout rules, so a line can start with a comma or a period;
    without compatibilityMode 15 it opens the file in compatibility mode.
    """
    settings = document.settings.element
    csc = settings.find(qn("w:characterSpacingControl"))
    if csc is None:
        csc = OxmlElement("w:characterSpacingControl")
        settings.append(csc)
    csc.set(qn("w:val"), "compressPunctuation")
    for old in settings.findall(qn("w:compat")):
        settings.remove(old)
    compat = OxmlElement("w:compat")
    for tag in ("w:balanceSingleByteDoubleByteWidth", "w:adjustLineHeightInTable", "w:useFELayout"):
        compat.append(OxmlElement(tag))
    for name, val in (("compatibilityMode", "15"), ("overrideTableStyleFontSizeAndJustification", "1"),
                      ("enableOpenTypeFeatures", "1"), ("doNotFlipMirrorIndents", "1"),
                      ("differentiateMultirowTableHeaders", "1"), ("useWord2013TrackBottomHyphenation", "0")):
        cs = OxmlElement("w:compatSetting")
        cs.set(qn("w:name"), name)
        cs.set(qn("w:uri"), "http://schemas.microsoft.com/office/word")
        cs.set(qn("w:val"), val)
        compat.append(cs)
    # the schema fixes the order of the children of w:settings: w:compat comes before these
    later = [c for c in settings if c.tag in {qn(t) for t in ("w:docVars", "w:rsids", "m:mathPr", "w:attachedSchema",
                                                             "w:themeFontLang", "w:clrSchemeMapping",
                                                             "w:decimalSymbol", "w:listSeparator")}]
    if later:
        later[0].addprevious(compat)
    else:
        settings.append(compat)
    theme_lang = settings.find(qn("w:themeFontLang"))
    if theme_lang is not None:
        theme_lang.set(qn("w:eastAsia"), "ja-JP")
    lang = document.styles.element.find(qn("w:docDefaults")).find(qn("w:rPrDefault")).find(qn("w:rPr")).find(qn("w:lang"))
    if lang is not None:
        lang.set(qn("w:eastAsia"), "ja-JP")


def set_minus(document) -> None:
    """pandoc writes the set difference as a backslash; Word then shows a backslash, not the set-minus sign."""
    for t in document.element.body.iter(qn("m:t")):
        if t.text == "\\":
            t.text = "\u2216"


def number_equations(document) -> None:
    """Set the number of each display equation once, at the right margin.

    The source writes the number at the end of the equation, as `\\qquad (n)`. Here the number leaves the equation:
    the paragraph gets a centered tab stop for the equation and a right tab stop for the number, which is plain text.
    """
    for p in list(document.element.body.iter(qn("w:p"))):
        para = p.find(qn("m:oMathPara"))
        if para is None:
            continue
        math = para.find(qn("m:oMath"))
        runs = list(math)
        texts = [(r.findtext(qn("m:t")) or "") if r.tag == qn("m:r") else None for r in runs]
        # the last four runs: spaces, "(", digits, ")"
        if (len(runs) < 4 or texts[-1] != ")" or texts[-3] != "(" or not (texts[-2] or "").isdigit()
                or texts[-4] is None or texts[-4].strip()):
            continue
        number = texts[-2]
        for r in runs[-4:]:
            math.remove(r)
        para.addprevious(math)   # an equation in the line, so that the number can share the line
        p.remove(para)
        lead = OxmlElement("w:r")
        lead.append(OxmlElement("w:tab"))
        math.addprevious(lead)
        paragraph = Paragraph(p, None)
        paragraph.add_run(f"\t({number})")
        fmt = paragraph.paragraph_format
        fmt.first_line_indent = Pt(0)
        fmt.alignment = WD_ALIGN_PARAGRAPH.LEFT
        fmt.tab_stops.add_tab_stop(TEXT_WIDTH // 2, WD_TAB_ALIGNMENT.CENTER)
        fmt.tab_stops.add_tab_stop(TEXT_WIDTH, WD_TAB_ALIGNMENT.RIGHT)


def page_numbers(document) -> None:
    """A centered page number in the footer, so that a reader can point to a page."""
    footer = document.sections[0].footer
    footer.is_linked_to_previous = False
    par = footer.paragraphs[0] if footer.paragraphs else footer.add_paragraph()
    for child in list(par._p):
        if child.tag != qn("w:pPr"):
            par._p.remove(child)
    par.alignment = WD_ALIGN_PARAGRAPH.CENTER
    par.paragraph_format.first_line_indent = Pt(0)
    for kind, text in (("begin", None), (None, " PAGE "), ("separate", None), (None, "1"), ("end", None)):
        run = par.add_run()
        run.font.size = Pt(10)
        if kind:
            fld = OxmlElement("w:fldChar")
            fld.set(qn("w:fldCharType"), kind)
            run._r.append(fld)
        elif text == " PAGE ":
            instr = OxmlElement("w:instrText")
            instr.set(qn("xml:space"), "preserve")
            instr.text = text
            run._r.append(instr)
        else:
            run.text = text


TABLE_PT = 9.5
TBLPR_ORDER = ("w:tblStyle", "w:tblpPr", "w:tblOverlap", "w:bidiVisual", "w:tblStyleRowBandSize",
               "w:tblStyleColBandSize", "w:tblW", "w:jc", "w:tblCellSpacing", "w:tblInd", "w:tblBorders", "w:shd",
               "w:tblLayout", "w:tblCellMar", "w:tblLook", "w:tblCaption", "w:tblDescription")
TCPR_ORDER = ("w:cnfStyle", "w:tcW", "w:gridSpan", "w:hMerge", "w:vMerge", "w:tcBorders", "w:shd", "w:noWrap",
              "w:tcMar", "w:textDirection", "w:tcFitText", "w:vAlign", "w:hideMark")
CELL_MARGIN = 70            # twips, left and right
SPLIT = "：："              # in a header cell: group：：item, for a header of two rows


def put(parent, el, order) -> None:
    """Put a child where the schema wants it, in place of an older child of the same kind."""
    for old in parent.findall(el.tag):
        parent.remove(old)
    rank = {qn(tag): i for i, tag in enumerate(order)}
    for child in parent:
        if rank.get(child.tag, -1) > rank[el.tag]:
            child.addprevious(el)
            return
    parent.append(el)


def make(tag: str, **attrs) -> OxmlElement:
    el = OxmlElement(tag)
    for k, v in attrs.items():
        el.set(qn("w:" + k), str(v))
    return el


def cell_text(tc) -> str:
    """The text of a cell, paragraph by paragraph (equations count by their characters)."""
    return "\n".join("".join(t.text or "" for t in p.iter(qn("w:t"), qn("m:t"))) for p in tc.findall(qn("w:p")))


def set_cell_text(tc, text: str) -> None:
    p = tc.find(qn("w:p"))
    for child in list(p):
        if child.tag != qn("w:pPr"):
            p.remove(child)
    if text:
        Paragraph(p, None).add_run(text)


def tcpr_of(tc):
    tcpr = tc.find(qn("w:tcPr"))
    if tcpr is None:
        tcpr = OxmlElement("w:tcPr")
        tc.insert(0, tcpr)
    return tcpr


def span_of(tc) -> int:
    span = tcpr_of(tc).find(qn("w:gridSpan"))
    return int(span.get(qn("w:val"))) if span is not None else 1


def split_header(tbl) -> None:
    """A header row whose cells read `group：：item` becomes two rows: the group over its columns, the items below.

    A header cell without the mark spans both rows.
    """
    rows = tbl.findall(qn("w:tr"))
    cells = rows[0].findall(qn("w:tc"))
    texts = [cell_text(tc) for tc in cells]
    if sum(SPLIT in s for s in texts) < 2:
        return
    top = copy.deepcopy(rows[0])
    rows[0].addprevious(top)
    top_cells = top.findall(qn("w:tc"))
    previous = None   # (group, the cell of the upper row that spans it)
    for upper, lower, text in zip(top_cells, cells, texts):
        if SPLIT not in text:
            put(tcpr_of(upper), make("w:vMerge", val="restart"), TCPR_ORDER)
            put(tcpr_of(lower), make("w:vMerge"), TCPR_ORDER)
            set_cell_text(lower, "")
            previous = None
            continue
        group, item = text.split(SPLIT, 1)
        set_cell_text(lower, item)
        if previous and previous[0] == group:
            put(tcpr_of(previous[1]), make("w:gridSpan", val=span_of(previous[1]) + 1), TCPR_ORDER)
            top.remove(upper)
        else:
            set_cell_text(upper, group)
            previous = (group, upper)


def em_width(text: str) -> float:
    """A rough width of a line of text in em (Times New Roman with a Japanese Mincho font)."""
    total, before = 0.0, None
    for ch in text:
        wide = unicodedata.east_asian_width(ch) in ("W", "F")
        if wide:
            w = 1.0
        elif ch.isupper():
            w = 0.72
        elif ch.isdigit():
            w = 0.5
        elif ch.islower():
            w = 0.5
        elif ch in "  ":
            w = 0.27
        elif ch in ".,:;'|":
            w = 0.28
        elif ch in "()[]-/":
            w = 0.36
        elif ch in "@%":
            w = 0.92
        elif ch in "​":
            w = 0.0
        else:
            w = 0.6
        # Word puts a quarter of an em between Japanese and Latin text
        if before is not None and wide != before and ch not in " 　（）「」，．：" and w:
            total += 0.25
        total += w
        before = wide
    return total


def chunk_width(text: str) -> float:
    """The widest piece that cannot be broken: a Latin word, or one Japanese character."""
    pieces = re.findall(r"[^\s　-鿿＀-￯]+[-/]?|[　-鿿＀-￯]", text)
    return max((em_width(piece) for piece in pieces), default=0.0)


def fit_columns(tbl) -> None:
    """Fixed column widths over the full text width, so that every program breaks the cells in the same way.

    A column gets the width of its longest cell when the page allows it. When it does not, a long header takes two
    lines first; if that is not enough, the narrow columns keep their width and the widest ones share what is left,
    so a label never loses only its last character.
    """
    em = TABLE_PT * 20                       # twips
    pad = 2 * CELL_MARGIN + 50
    rows = tbl.findall(qn("w:tr"))
    ncol = max(sum(span_of(tc) for tc in tr.findall(qn("w:tc"))) for tr in rows)
    body, head, least = [0.0] * ncol, [0.0] * ncol, [0.0] * ncol
    for tr in rows:
        is_head = tr.find(qn("w:trPr")) is not None and tr.find(qn("w:trPr")).find(qn("w:tblHeader")) is not None
        col = 0
        for tc in tr.findall(qn("w:tc")):
            span = span_of(tc)
            if span == 1:
                lines = cell_text(tc).split("\n")
                full = max(em_width(line) for line in lines) * 1.06 * em + pad
                piece = max(chunk_width(line) for line in lines) * 1.06 * em + pad
                if is_head:
                    head[col] = max(head[col], full)
                else:
                    body[col] = max(body[col], full)
                least[col] = max(least[col], piece)
            col += span
    total = int(TEXT_WIDTH.twips)
    # a short header (six Japanese characters or fewer) is never broken; a longer one may take two lines
    short = 6.2 * 1.06 * em + pad
    floor = [max(b, h if h <= short else max(m, h / 2 + pad / 2)) for b, h, m in zip(body, head, least)]
    wish = [max(b, h) for b, h in zip(body, head)]

    def fill(base, target, room):
        """Raise the columns from base toward target, the smallest gaps first, with the room that is left."""
        out, gaps = list(base), sorted(range(ncol), key=lambda j: target[j] - base[j])
        while gaps:
            j, share = gaps[0], room / len(gaps)
            gap = target[j] - base[j]
            if gap <= share:
                out[j] += gap
                room -= gap
                gaps.pop(0)
            else:
                for k in gaps:
                    out[k] += share
                return out, 0.0
        return out, room

    if sum(floor) <= total:
        widths, room = fill(floor, wish, total - sum(floor))
        widths = [w + room / ncol for w in widths]
    else:
        # the narrow columns keep their width; the widest ones share what is left
        widths, _ = fill([0.0] * ncol, floor, float(total))
    widths = [int(round(w)) for w in widths]
    widths[-1] += total - sum(widths)
    tblpr = tbl.tblPr
    put(tblpr, make("w:tblW", w=total, type="dxa"), TBLPR_ORDER)
    put(tblpr, make("w:tblLayout", type="fixed"), TBLPR_ORDER)
    grid = tbl.find(qn("w:tblGrid"))
    for old in list(grid):
        grid.remove(old)
    for w in widths:
        grid.append(make("w:gridCol", w=w))
    for tr in rows:
        col = 0
        for tc in tr.findall(qn("w:tc")):
            span = span_of(tc)
            put(tcpr_of(tc), make("w:tcW", w=sum(widths[col:col + span]), type="dxa"), TCPR_ORDER)
            col += span


def format_table(tbl) -> None:
    """Rules above and below the table and under its header; smaller type; the rows stay on one page."""
    split_header(tbl)
    # a little space between the rule under the table and the text that follows
    after = tbl.getnext()
    if after is not None and after.tag == qn("w:p"):
        Paragraph(after, None).paragraph_format.space_before = Pt(8)
    tblpr = tbl.tblPr
    borders = OxmlElement("w:tblBorders")
    for tag, size in (("w:top", 8), ("w:left", 0), ("w:bottom", 8), ("w:right", 0), ("w:insideH", 0), ("w:insideV", 0)):
        borders.append(border(tag, size))
    put(tblpr, borders, TBLPR_ORDER)
    # narrower side margins in the cells, so that a value with its deviation stays on one line
    margins = OxmlElement("w:tblCellMar")
    for tag in ("w:left", "w:right"):
        margins.append(make(tag, w=CELL_MARGIN, type="dxa"))
    put(tblpr, margins, TBLPR_ORDER)
    rows = tbl.findall(qn("w:tr"))
    heads = [tr for tr in rows
             if tr.find(qn("w:trPr")) is not None and tr.find(qn("w:trPr")).find(qn("w:tblHeader")) is not None]
    for i, tr in enumerate(rows):
        for tc in tr.findall(qn("w:tc")):
            tcpr = tcpr_of(tc)
            last_head = bool(heads) and tr is heads[-1]
            group = tr in heads and not last_head and span_of(tc) > 1     # a group over its columns
            if last_head or group or (not heads and i == 0):
                tcb = OxmlElement("w:tcBorders")
                tcb.append(border("w:bottom", 4))
                put(tcpr, tcb, TCPR_ORDER)
            if tr in heads:
                put(tcpr, make("w:vAlign", val="bottom"), TCPR_ORDER)
            for p_el in tc.findall(qn("w:p")):
                p = Paragraph(p_el, None)
                p.alignment = WD_ALIGN_PARAGRAPH.CENTER if group else WD_ALIGN_PARAGRAPH.LEFT
                # keep the rows on one page (all but the last row stay with the next)
                p.paragraph_format.keep_with_next = i < len(rows) - 1
                for run in p.runs:
                    run.font.size = Pt(TABLE_PT)
                # Word centers a paragraph that holds nothing but an equation; a zero-width space keeps it inline
                if p_el.find(qn("m:oMath")) is not None and not p.runs:
                    p.add_run("​").font.size = Pt(TABLE_PT)
        trpr = tr.find(qn("w:trPr"))
        if trpr is None:
            trpr = OxmlElement("w:trPr")
            tr.insert(0, trpr)
        if trpr.find(qn("w:cantSplit")) is None:
            trpr.insert(0, OxmlElement("w:cantSplit"))
    fit_columns(tbl)


def finish(path: Path) -> None:
    """A4 page, Japanese layout, page numbers, equation numbers, tables, reference list."""
    d = docx.Document(str(path))
    set_page(d)
    japanese_layout(d)
    page_numbers(d)
    set_minus(d)
    number_equations(d)
    # the note under the heading of the reference list stays with the first entry,
    # so the heading is not left alone at the foot of a page
    paragraphs = d.paragraphs
    for prev, cur, nxt in zip(paragraphs, paragraphs[1:], paragraphs[2:]):
        if prev.style.name.startswith("Heading") and nxt.text.startswith("["):
            cur.paragraph_format.keep_with_next = True
    # an entry of the reference list is set flush left: a long URL would otherwise stretch the spaces of its line
    in_references = False
    for par in paragraphs:
        if par.style.name == "Heading 1":
            in_references = par.text.strip() == "参考文献"
        elif in_references and re.match(r"\[\d+\]", par.text):
            par.alignment = WD_ALIGN_PARAGRAPH.LEFT
    for table in d.tables:
        format_table(table._tbl)
    d.save(str(path))


def drop_folder_entries(path: Path) -> None:
    """Rewrite the ZIP without directory entries (Word has refused files that carry them)."""
    tmp = path.with_suffix(".tmp")
    with zipfile.ZipFile(path) as src, zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as dst:
        for item in src.infolist():
            if not item.filename.endswith("/"):
                dst.writestr(item, src.read(item.filename))
    tmp.replace(path)


def main() -> None:
    src, out = Path(sys.argv[1]), Path(sys.argv[2])
    with tempfile.TemporaryDirectory() as tmp:
        ref = Path(tmp) / "reference.docx"
        with open(ref, "wb") as fh:
            subprocess.run(["pandoc", "--print-default-data-file", "reference.docx"], stdout=fh, check=True)
        style_reference(ref)
        subprocess.run(["pandoc", str(src), "-f", "markdown", "-t", "docx", "--reference-doc", str(ref), "-o", str(out)],
                       check=True)
    finish(out)
    drop_folder_entries(out)
    print("wrote", out)


if __name__ == "__main__":
    main()
