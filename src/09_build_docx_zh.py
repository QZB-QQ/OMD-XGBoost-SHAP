"""
09_build_docx_zh.py -- Markdown -> Chinese submission-format docx.

Same marker set as 07_build_docx.py, with CJK typography:
Songti (body) / Heiti (headings), 10.5 pt, 1.35 line spacing, 2-character
first-line indent on body paragraphs.
"""
import re
from pathlib import Path

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

BASE = Path(__file__).resolve().parents[1]
MD = BASE / "manuscript" / "manuscript_zh.md"
OUT = BASE / "manuscript" / "Manuscript_V2_CN.docx"
FIGDIR = BASE / "figures"

LATIN = "Times New Roman"
BODY_CJK = "宋体"
HEAD_CJK = "黑体"

doc = Document()
st = doc.styles["Normal"]
st.font.name = LATIN
st.font.size = Pt(10.5)
st.element.rPr.rFonts.set(qn("w:eastAsia"), BODY_CJK)
st.paragraph_format.space_after = Pt(3)
st.paragraph_format.line_spacing = 1.35

for s in doc.sections:
    s.left_margin = s.right_margin = Cm(2.6)
    s.top_margin = s.bottom_margin = Cm(2.4)


def set_font(run, cjk=BODY_CJK, size=None, bold=None, italic=None):
    run.font.name = LATIN
    rPr = run._element.get_or_add_rPr()
    rFonts = rPr.find(qn("w:rFonts"))
    if rFonts is None:
        rFonts = OxmlElement("w:rFonts")
        rPr.append(rFonts)
    rFonts.set(qn("w:eastAsia"), cjk)
    rFonts.set(qn("w:ascii"), LATIN)
    rFonts.set(qn("w:hAnsi"), LATIN)
    if size:
        run.font.size = Pt(size)
    if bold is not None:
        run.bold = bold
    if italic is not None:
        run.italic = italic


def set_cell_border(cell, edge, sz=8):
    tcPr = cell._tc.get_or_add_tcPr()
    b = OxmlElement("w:tcBorders")
    e = OxmlElement(f"w:{edge}")
    e.set(qn("w:val"), "single")
    e.set(qn("w:sz"), str(sz))
    e.set(qn("w:color"), "000000")
    b.append(e)
    tcPr.append(b)


INLINE = re.compile(r"(\*\*.+?\*\*|\*[^*]+?\*)")


def add_runs(p, text, size=None, base_bold=False, base_italic=False):
    for part in INLINE.split(text):
        if not part:
            continue
        bold, ital = base_bold, base_italic
        if part.startswith("**") and part.endswith("**") and len(part) > 4:
            part, bold = part[2:-2], True
        elif part.startswith("*") and part.endswith("*") and len(part) > 2:
            part, ital = part[1:-1], True
        r = p.add_run(part)
        set_font(r, size=size, bold=bold, italic=ital)
    return p


def heading(text, level):
    style = {2: "Heading 1", 3: "Heading 2", 4: "Heading 3"}[level]
    p = doc.add_paragraph(style=style)
    r = p.add_run(text)
    set_font(r, cjk=HEAD_CJK, size={2: 13, 3: 11.5, 4: 10.5}[level], bold=True, italic=False)
    r.font.color.rgb = RGBColor(0, 0, 0)
    p.paragraph_format.space_before = Pt({2: 14, 3: 10, 4: 8}[level])
    p.paragraph_format.space_after = Pt(4)
    p.paragraph_format.keep_with_next = True
    return p


lines = MD.read_text(encoding="utf-8").splitlines()
i = 0
first_title_done = False

while i < len(lines):
    s = lines[i].strip()

    if not s:
        i += 1
        continue

    if s.startswith("FIG:"):
        fname, _, cap = s[4:].strip().partition("|")
        fname, cap = fname.strip(), cap.strip()
        NARROW = {"fig4_shap_summary.png": 9.5, "fig6_nonidentifiable.png": 9.5}
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_before = Pt(10)
        p.paragraph_format.keep_with_next = True
        p.add_run().add_picture(str(FIGDIR / fname), width=Cm(NARROW.get(fname, 16.0)))
        cp = doc.add_paragraph()
        cp.paragraph_format.space_after = Pt(12)
        cp.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        add_runs(cp, cap, size=9)
        i += 1
        continue

    if s.startswith("TABLE:"):
        cap = s[6:].strip()
        rows = []
        i += 1
        while i < len(lines) and lines[i].strip() != "ENDTABLE":
            row = lines[i].strip()
            if row.startswith("|"):
                cells = [c.strip() for c in row.strip("|").split("|")]
                if not all(re.fullmatch(r":?-{2,}:?", c) for c in cells if c):
                    rows.append(cells)
            i += 1
        i += 1
        p = doc.add_paragraph()
        p.paragraph_format.space_before = Pt(10)
        p.paragraph_format.space_after = Pt(3)
        p.paragraph_format.keep_with_next = True
        add_runs(p, cap, size=9)
        t = doc.add_table(rows=0, cols=len(rows[0]))
        t.alignment = WD_TABLE_ALIGNMENT.CENTER
        for ri, row in enumerate(rows):
            row_obj = t.add_row()
            cells = row_obj.cells
            row_obj._tr.get_or_add_trPr().append(OxmlElement("w:cantSplit"))
            for ci, val in enumerate(row):
                cells[ci].text = ""
                par = cells[ci].paragraphs[0]
                par.alignment = WD_ALIGN_PARAGRAPH.LEFT if ci == 0 else WD_ALIGN_PARAGRAPH.CENTER
                par.paragraph_format.space_after = Pt(1)
                par.paragraph_format.line_spacing = 1.0
                add_runs(par, val, size=8.5, base_bold=(ri == 0))
                if ri < len(rows) - 1:
                    par.paragraph_format.keep_with_next = True
                if ri == 0:
                    set_cell_border(cells[ci], "top", 10)
                    set_cell_border(cells[ci], "bottom", 6)
                if ri == len(rows) - 1:
                    set_cell_border(cells[ci], "bottom", 10)
        sp = doc.add_paragraph()
        sp.paragraph_format.space_after = Pt(6)
        continue

    if s.startswith("#### "):
        heading(s[5:], 4)
        i += 1
        continue
    if s.startswith("### "):
        heading(s[4:], 3)
        i += 1
        continue
    if s.startswith("## "):
        heading(s[3:], 2)
        i += 1
        continue
    if s.startswith("# "):
        if not first_title_done:
            p = doc.add_paragraph()
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            set_font(p.add_run(s[2:]), cjk=HEAD_CJK, size=16, bold=True)
            p.paragraph_format.space_after = Pt(12)
            p.paragraph_format.line_spacing = 1.25
            first_title_done = True
        else:
            heading(s[2:], 2)
        i += 1
        continue

    if s.startswith("关键词："):
        p = doc.add_paragraph()
        p.paragraph_format.space_before = Pt(10)
        set_font(p.add_run("关键词："), size=10, bold=True)
        add_runs(p, s[4:].strip(), size=10)
        i += 1
        continue

    if s.startswith("PAGEBREAK"):
        doc.add_page_break()
        i += 1
        continue

    if s.startswith("HL:"):
        p = doc.add_paragraph(style="List Bullet")
        add_runs(p, s[3:].strip(), size=10)
        p.paragraph_format.space_after = Pt(2)
        i += 1
        continue

    if s.startswith("- "):
        p = doc.add_paragraph(style="List Bullet")
        add_runs(p, s[2:].strip())
        i += 1
        continue

    buf = [s]
    i += 1
    while i < len(lines):
        nxt = lines[i].strip()
        if (not nxt or nxt.startswith(("#", "FIG:", "TABLE:", "关键词：", "HL:", "PAGEBREAK"))
                or nxt.startswith("- ")):
            break
        buf.append(nxt)
        i += 1
    txt = " ".join(buf)
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    add_runs(p, txt)
    is_ref = bool(re.match(r"^\[\d+\]", txt))
    if not is_ref and len(txt) > 60:
        p.paragraph_format.first_line_indent = Pt(21)
    if is_ref:
        p.paragraph_format.left_indent = Pt(21)
        p.paragraph_format.first_line_indent = Pt(-21)
        p.paragraph_format.space_after = Pt(2)

doc.save(OUT)
print("written ->", OUT)
