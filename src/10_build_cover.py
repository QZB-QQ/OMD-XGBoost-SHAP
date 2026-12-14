"""
10_build_cover.py -- cover letter markdown -> docx (plain business letter).
"""
import re
from pathlib import Path

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml.ns import qn
from docx.shared import Cm, Pt

BASE = Path(__file__).resolve().parents[1]
MD = BASE / "manuscript" / "cover_letter.md"
OUT = BASE / "manuscript" / "Cover_Letter.docx"

doc = Document()
st = doc.styles["Normal"]
st.font.name = "Times New Roman"
st.font.size = Pt(11)
st.element.rPr.rFonts.set(qn("w:eastAsia"), "宋体")
st.paragraph_format.space_after = Pt(7)
st.paragraph_format.line_spacing = 1.15

for s in doc.sections:
    s.left_margin = s.right_margin = Cm(2.8)
    s.top_margin = s.bottom_margin = Cm(2.5)

INLINE = re.compile(r"(\*\*.+?\*\*|\*[^*]+?\*)")


def add_runs(p, text):
    for part in INLINE.split(text):
        if not part:
            continue
        bold = italic = False
        if part.startswith("**") and part.endswith("**") and len(part) > 4:
            part, bold = part[2:-2], True
        elif part.startswith("*") and part.endswith("*") and len(part) > 2:
            part, italic = part[1:-1], True
        r = p.add_run(part)
        r.bold = bold
        r.italic = italic


lines = [l.strip() for l in MD.read_text(encoding="utf-8").splitlines()]
body = [l for l in lines if l and not l.startswith("# ")]

for line in body:
    p = doc.add_paragraph()
    p.paragraph_format.space_after = Pt(9)
    add_runs(p, line)

doc.save(OUT)
print("written ->", OUT)
