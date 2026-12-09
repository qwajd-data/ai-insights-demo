"""Generate the SYNTHETIC sample document packs (PDF + DOCX) into ../sample_docs/.
Run:  python scripts/make_sample_docs.py      (needs reportlab + python-docx; see requirements-dev.txt)
"""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).parent))
from doc_content import PACKS, FOOT  # noqa: E402

from reportlab.lib import colors  # noqa: E402
from reportlab.lib.pagesizes import letter  # noqa: E402
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet  # noqa: E402
from reportlab.lib.units import inch  # noqa: E402
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle  # noqa: E402
from docx import Document  # noqa: E402
from docx.shared import Pt, RGBColor  # noqa: E402

OUT = Path(__file__).resolve().parent.parent / "sample_docs"
OUT.mkdir(exist_ok=True)
TEAL = colors.HexColor("#0F6E6E")


def esc(s):
    return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def make_pdf(path, doc):
    ss = getSampleStyleSheet()
    org = ParagraphStyle("org", parent=ss["Normal"], fontSize=10, textColor=TEAL, spaceAfter=2)
    title = ParagraphStyle("t", parent=ss["Title"], fontSize=21, alignment=0, spaceAfter=4, textColor=colors.HexColor("#14213D"))
    meta = ParagraphStyle("m", parent=ss["Normal"], fontSize=8.5, textColor=colors.grey, spaceAfter=10)
    h = ParagraphStyle("h", parent=ss["Heading2"], fontSize=13, spaceBefore=12, spaceAfter=4, textColor=colors.HexColor("#14213D"))
    p = ParagraphStyle("p", parent=ss["BodyText"], fontSize=10, leading=14, spaceAfter=6)
    b = ParagraphStyle("b", parent=p, leftIndent=16, bulletIndent=4, spaceAfter=3)
    cell = ParagraphStyle("c", parent=p, fontSize=9, leading=11, spaceAfter=0)

    def footer(canvas, d):
        canvas.saveState()
        canvas.setFont("Helvetica", 7.5)
        canvas.setFillColor(colors.grey)
        canvas.drawString(0.9 * inch, 0.55 * inch, FOOT)
        canvas.drawRightString(letter[0] - 0.9 * inch, 0.55 * inch, f"Page {d.page}")
        canvas.restoreState()

    story = [Paragraph(esc(doc["org"]), org), Paragraph(esc(doc["title"]), title), Paragraph(esc(doc["meta"]), meta)]
    for kind, val in doc["blocks"]:
        if kind == "h":
            story.append(Paragraph(esc(val), h))
        elif kind == "p":
            story.append(Paragraph(esc(val), p))
        elif kind == "b":
            for item in val:
                story.append(Paragraph(esc(item), b, bulletText="\u2022"))
            story.append(Spacer(1, 4))
        elif kind == "t":
            data = [[Paragraph(esc(c), cell) for c in row] for row in val]
            n = len(val[0])
            w = (letter[0] - 1.8 * inch) / n
            t = Table(data, colWidths=[w] * n, repeatRows=1)
            t.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#E6F2F2")),
                                   ("GRID", (0, 0), (-1, -1), 0.4, colors.lightgrey),
                                   ("VALIGN", (0, 0), (-1, -1), "TOP")]))
            story += [t, Spacer(1, 8)]
    SimpleDocTemplate(str(path), pagesize=letter, leftMargin=0.9 * inch, rightMargin=0.9 * inch,
                      topMargin=0.8 * inch, bottomMargin=0.9 * inch, title=doc["title"],
                      author="Synthetic sample").build(story, onFirstPage=footer, onLaterPages=footer)


def make_docx(path, doc):
    d = Document()
    st = d.styles["Normal"]
    st.font.name = "Calibri"
    st.font.size = Pt(10.5)
    r = d.add_paragraph().add_run(doc["org"])
    r.font.size = Pt(10)
    r.font.color.rgb = RGBColor(0x0F, 0x6E, 0x6E)
    d.add_heading(doc["title"], level=0)
    m = d.add_paragraph().add_run(doc["meta"])
    m.font.size = Pt(8.5)
    m.font.color.rgb = RGBColor(0x80, 0x80, 0x80)
    for kind, val in doc["blocks"]:
        if kind == "h":
            d.add_heading(val, level=1)
        elif kind == "p":
            d.add_paragraph(val)
        elif kind == "b":
            for item in val:
                d.add_paragraph(item, style="List Bullet")
        elif kind == "t":
            t = d.add_table(rows=len(val), cols=len(val[0]))
            t.style = "Light Grid Accent 1"
            for i, row in enumerate(val):
                for j, c in enumerate(row):
                    t.cell(i, j).text = c
            d.add_paragraph()
    fp = d.sections[0].footer.paragraphs[0]
    fp.text = FOOT
    fp.runs[0].font.size = Pt(7.5)
    d.core_properties.title = doc["title"]
    d.core_properties.author = "Synthetic sample"
    d.save(str(path))


if __name__ == "__main__":
    for key, pack in PACKS.items():
        for fname, content, fmt in pack["files"]:
            (make_pdf if fmt == "pdf" else make_docx)(OUT / fname, content)
            print("wrote", OUT / fname)
