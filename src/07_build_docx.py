"""
07_build_docx.py -- Markdown -> submission-format docx.

Supported markers
  # Title            (first one only)
  ## 1. Section      Heading 1
  ### 1.1 Sub       Heading 2
  #### text          Heading 3 (run-in)
  FIG: file | caption
  TABLE: caption     followed by pipe rows, terminated by ENDTABLE
  KEYWORDS: a; b; c
  HL: bullet          (highlights)
  - bullet
  plain text          one paragraph per blank-line separated block
  **bold** and *italic* inline
"""
import re
import sys
from pathlib import Path

from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

BASE = Path(__file__).resolve().parents[1]
MD = BASE / "manuscript" / "manuscript.md"
OUT = BASE / "manuscript" / "Manuscript_V2.docx"
FIGDIR = BASE / "figures"

doc = Document()
st = doc.styles["Normal"]
st.font.name = "Times New Roman"
st.font.size = Pt(11)
st.paragraph_format.space_after = Pt(4)
st.paragraph_format.line_spacing = 1.15

for s in doc.sections:
    s.left_margin = s.right_margin = Cm(2.5)
    s.top_margin = s.bottom_margin = Cm(2.3)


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
        bold = base_bold
        ital = base_italic
        if part.startswith("**") and part.endswith("**") and len(part) > 4:
            part, bold = part[2:-2], True
        elif part.startswith("*") and part.endswith("*") and len(part) > 2:
            part, ital = part[1:-1], True
        r = p.add_run(part)
        r.bold = bold
        r.italic = ital
        if size:
            r.font.size = Pt(size)
    return p


def para(text, size=None, align=None, space_after=None, italic=False, bold=False):
    p = doc.add_paragraph()
    if align is not None:
        p.alignment = align
    if space_after is not None:
        p.paragraph_format.space_after = Pt(space_after)
    add_runs(p, text, size=size, base_italic=italic, base_bold=bold)
    return p


def heading(text, level):
    style = {2: "Heading 1", 3: "Heading 2", 4: "Heading 3"}[level]
    p = doc.add_paragraph(style=style)
    r = p.add_run(text)
    r.bold = True
    r.font.name = "Times New Roman"
    r.font.size = Pt({2: 13, 3: 11.5, 4: 11}[level])
    r.font.color.rgb = RGBColor(0, 0, 0)
    r.italic = False
    p.paragraph_format.space_before = Pt({2: 14, 3: 10, 4: 8}[level])
    p.paragraph_format.space_after = Pt(4)
    p.paragraph_format.keep_with_next = True
    return p


lines = MD.read_text(encoding="utf-8").splitlines()
i = 0
first_title_done = False
pending_table = None

while i < len(lines):
    ln = lines[i].rstrip()
    s = ln.strip()

    if not s:
        i += 1
        continue

    if s.startswith("FIG:"):
        spec = s[4:].strip()
        fname, _, cap = spec.partition("|")
        fname, cap = fname.strip(), cap.strip()
        NARROW = {"fig4_shap_summary.png": 9.5, "fig6_nonidentifiable.png": 9.5}
        width = Cm(NARROW.get(fname, 16.2))
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_before = Pt(10)
        p.paragraph_format.keep_with_next = True
        p.add_run().add_picture(str(FIGDIR / fname), width=width)
        cp = doc.add_paragraph()
        cp.paragraph_format.space_after = Pt(12)
        add_runs(cp, cap, size=8.5)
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
        add_runs(p, cap, size=8.5, base_bold=False)
        t = doc.add_table(rows=0, cols=len(rows[0]))
        t.alignment = WD_TABLE_ALIGNMENT.CENTER
        for ri, row in enumerate(rows):
            row_obj = t.add_row()
            cells = row_obj.cells
            trPr = row_obj._tr.get_or_add_trPr()
            trPr.append(OxmlElement("w:cantSplit"))
            for ci, val in enumerate(row):
                cells[ci].text = ""
                par = cells[ci].paragraphs[0]
                par.alignment = WD_ALIGN_PARAGRAPH.LEFT if ci == 0 else WD_ALIGN_PARAGRAPH.CENTER
                par.paragraph_format.space_after = Pt(0.5)
                add_runs(par, val, size=8, base_bold=(ri == 0))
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
            r = p.add_run(s[2:])
            r.bold = True
            r.font.size = Pt(16)
            p.paragraph_format.space_after = Pt(10)
            first_title_done = True
        else:
            heading(s[2:], 2)
        i += 1
        continue

    if s.startswith("KEYWORDS:"):
        p = doc.add_paragraph()
        r = p.add_run("Keywords: ")
        r.bold = True
        r.font.size = Pt(10)
        add_runs(p, s[9:].strip(), size=10)
        p.paragraph_format.space_before = Pt(10)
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

    # plain paragraph: absorb following non-empty, non-marker lines
    buf = [s]
    i += 1
    while i < len(lines):
        nxt = lines[i].strip()
        if (not nxt or nxt.startswith(("#", "FIG:", "TABLE:", "KEYWORDS:", "HL:", "PAGEBREAK"))
                or nxt.startswith("- ")):
            break
        buf.append(nxt)
        i += 1
    txt = " ".join(buf)
    italic = txt.startswith("_") and txt.endswith("_")
    if italic:
        txt = txt[1:-1]
    para(txt, italic=italic,
         align=WD_ALIGN_PARAGRAPH.JUSTIFY if len(txt) > 120 else None)

doc.save(OUT)
print("written ->", OUT)
