"""Markdown（数式は LaTeX）の原稿から、先生に送る Word ファイルを作る。

usage: python3 build_docx.py 原稿.md 出力.docx

手順: (1) pandoc の既定のテンプレートに、A4・余白 25 mm・日本語のフォントと見出しの体裁を設定する、
(2) pandoc で Word に変換する（数式は Word の数式になる）、(3) 表の罫線と文字の大きさを整える。
python-docx と pandoc を使う。リポジトリのフォルダーで実行すると python-docx が使える。
"""
import subprocess
import sys
import tempfile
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


def finish(path: Path) -> None:
    """Rules above and below the table and under its header row; smaller type in the cells; A4 page."""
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
    for table in d.tables:
        # a little space between the rule under the table and the text that follows
        after = table._tbl.getnext()
        if after is not None and after.tag == qn("w:p"):
            Paragraph(after, None).paragraph_format.space_before = Pt(8)
        tblpr = table._tbl.tblPr
        for old in tblpr.findall(qn("w:tblBorders")):
            tblpr.remove(old)
        borders = OxmlElement("w:tblBorders")
        for tag, size in (("w:top", 8), ("w:left", 0), ("w:bottom", 8), ("w:right", 0), ("w:insideH", 0), ("w:insideV", 0)):
            borders.append(border(tag, size))
        # the schema fixes the order of the children of w:tblPr: the borders come before these
        later = [c for c in tblpr if c.tag in {qn(t) for t in ("w:shd", "w:tblLayout", "w:tblCellMar", "w:tblLook",
                                                              "w:tblCaption", "w:tblDescription")}]
        if later:
            later[0].addprevious(borders)
        else:
            tblpr.append(borders)
        # narrower side margins in the cells, so that a value with its deviation stays on one line
        for old in tblpr.findall(qn("w:tblCellMar")):
            tblpr.remove(old)
        margins = OxmlElement("w:tblCellMar")
        for tag in ("w:left", "w:right"):
            side = OxmlElement(tag)
            side.set(qn("w:w"), "70")
            side.set(qn("w:type"), "dxa")
            margins.append(side)
        after_margins = [c for c in tblpr if c.tag in {qn(t) for t in ("w:tblLook", "w:tblCaption", "w:tblDescription")}]
        if after_margins:
            after_margins[0].addprevious(margins)
        else:
            tblpr.append(margins)
        for i, row in enumerate(table.rows):
            for cell in row.cells:
                if i == 0:
                    tcpr = cell._tc.get_or_add_tcPr()
                    for old in tcpr.findall(qn("w:tcBorders")):
                        tcpr.remove(old)
                    tcb = OxmlElement("w:tcBorders")
                    tcb.append(border("w:bottom", 4))
                    tcpr.append(tcb)
                for p in cell.paragraphs:
                    p.alignment = WD_ALIGN_PARAGRAPH.LEFT
                    # keep the rows on one page (all but the last row stay with the next)
                    p.paragraph_format.keep_with_next = i < len(table.rows) - 1
                    for run in p.runs:
                        run.font.size = Pt(9.5)
                    # Word centers a paragraph that holds nothing but an equation; a zero-width space keeps it inline
                    if p._p.find(qn("m:oMath")) is not None and not p.runs:
                        p.add_run("\u200b").font.size = Pt(9.5)
            trpr = row._tr.get_or_add_trPr()
            if trpr.find(qn("w:cantSplit")) is None:
                trpr.append(OxmlElement("w:cantSplit"))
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
