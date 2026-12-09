"""Report builders: PDF (reportlab) and DOCX (python-docx) with matplotlib charts."""
from __future__ import annotations

import io
import os
import re
from datetime import datetime

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor
from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (Image, KeepTogether, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle)

NAVY, TEAL, RED, AMBER, GREY, LIGHT = "#1F3A5F", "#1B998B", "#D1495B", "#EDAE49", "#6B7280", "#F3F6FA"

# ---------------------------------------------------------------- fonts (unicode-safe)
_FONT_DIR = os.path.join(os.path.dirname(matplotlib.__file__), "mpl-data", "fonts", "ttf")
try:
    pdfmetrics.registerFont(TTFont("DV", os.path.join(_FONT_DIR, "DejaVuSans.ttf")))
    pdfmetrics.registerFont(TTFont("DV-B", os.path.join(_FONT_DIR, "DejaVuSans-Bold.ttf")))
    pdfmetrics.registerFont(TTFont("DV-I", os.path.join(_FONT_DIR, "DejaVuSans-Oblique.ttf")))
    pdfmetrics.registerFontFamily("DV", normal="DV", bold="DV-B", italic="DV-I", boldItalic="DV-B")
    BASE, BOLD = "DV", "DV-B"
except Exception:  # pragma: no cover
    BASE, BOLD = "Helvetica", "Helvetica-Bold"


def _md_to_rl(text: str) -> str:
    t = str(text).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    return re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", t)


def _runs(text: str):
    """Split **bold** markdown into (text, bold) runs."""
    out = []
    for i, part in enumerate(re.split(r"\*\*", str(text))):
        if part:
            out.append((part, i % 2 == 1))
    return out


def _fmt_pct(x):
    return f"{x * 100:.0f}%"


def _trend_arrow(delta):
    return "▲ rising" if delta >= 0.04 else "▼ falling" if delta <= -0.04 else "● stable"


# ---------------------------------------------------------------- charts
def _style(ax):
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.grid(axis="y", color="#E5E7EB", lw=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(colors=GREY, labelsize=8)


def make_charts(result: dict) -> dict:
    out = {}
    v = result["views"]
    if "time" in v and len(v["time"]) > 1:
        fig, ax = plt.subplots(figsize=(7.2, 2.7), dpi=170)
        t = v["time"]
        ax.plot(t["period"], t["sentiment"], color="#9CA3AF", lw=1, marker="o", ms=3, label="Period average")
        ax.plot(t["period"], t["rolling"], color=TEAL, lw=2.4, label="3-period smoothed")
        ax.axhline(0, color="#D1D5DB", lw=1)
        ax.set_ylabel("Avg sentiment", color=GREY, fontsize=8)
        ax.legend(frameon=False, fontsize=8)
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %d"))
        _style(ax)
        fig.tight_layout()
        out["time"] = _png(fig)
    lv = v["loc"]
    if len(lv) > 1:
        fig, ax = plt.subplots(figsize=(7.2, 2.6), dpi=170)
        cols = [RED if x < 0 else TEAL for x in lv["sentiment"]]
        ax.barh(lv["location"], lv["sentiment"], color=cols)
        ax.axvline(0, color="#9CA3AF", lw=1)
        for y, (sv, n) in enumerate(zip(lv["sentiment"], lv["responses"])):
            ax.text(sv + (0.01 if sv >= 0 else -0.01), y, f"{sv:+.2f}  (n={n})", va="center", ha="left" if sv >= 0 else "right", fontsize=7.5, color=GREY)
        ax.set_xlabel("Avg sentiment", color=GREY, fontsize=8)
        _style(ax)
        ax.grid(axis="x", color="#E5E7EB", lw=0.8)
        ax.grid(axis="y", visible=False)
        lo, hi = lv["sentiment"].min(), lv["sentiment"].max()
        ax.set_xlim(min(lo - 0.18, -0.05), max(hi + 0.22, 0.05))
        fig.tight_layout()
        out["loc"] = _png(fig)
    th = result["themes"][:10]
    if th:
        fig, ax = plt.subplots(figsize=(7.2, 0.38 * len(th) + 0.8), dpi=170)
        labels = [t["label"][:44] for t in th][::-1]
        vals = [t["mentions"] for t in th][::-1]
        cols = [TEAL if t["tone"] >= 0.1 else RED if t["tone"] <= -0.05 else AMBER for t in th][::-1]
        ax.barh(labels, vals, color=cols)
        for y, vv in enumerate(vals):
            ax.text(vv + max(vals) * 0.01, y, str(vv), va="center", fontsize=7.5, color=GREY)
        ax.set_xlabel("Responses mentioning theme   (teal = positive, red = negative, amber = neutral)", color=GREY, fontsize=8)
        _style(ax)
        ax.grid(axis="x", color="#E5E7EB", lw=0.8)
        ax.grid(axis="y", visible=False)
        fig.tight_layout()
        out["themes"] = _png(fig)
    return out


def _png(fig) -> bytes:
    b = io.BytesIO()
    fig.savefig(b, format="png", bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return b.getvalue()


# ---------------------------------------------------------------- shared content helpers
def _kpis(result, saved=None):
    m = result["meta"]
    k = [("Responses", f"{m['n']:,}"), ("Avg sentiment", f"{m['avg_sentiment']:+.2f}")]
    if m["avg_rating"] is not None:
        k.append(("Avg rating", f"{m['avg_rating']:.2f}"))
    k += [("Themes", str(m["k"])), ("Urgent", str(m["n_urgent_high"]))]
    if saved:
        k.append(("Est. time saved", f"{saved['saved_hours']:.1f} h"))
    return k


def _mode_line(result):
    m = result["meta"]
    return "AI mode · " + str(m["model"]) if m["mode"] == "openai" else "OFFLINE MODE · local NLP (no data left this machine)"


def _theme_rows(result, n=10):
    rows = []
    for t in result["themes"][:n]:
        where = f"{t['location']['location']} ({t['location']['lift']:.1f}×)" if t["location"] else "-"
        rows.append([t["label"], f"{t['mentions']} ({_fmt_pct(t['share'])})", f"{t['tone']:+.2f}", _trend_arrow(t["delta"]), where])
    return rows


# ---------------------------------------------------------------- PDF
def build_pdf(result: dict, brand: str, dataset_name: str, note: str = "", saved: dict | None = None) -> bytes:
    charts = make_charts(result)
    buf = io.BytesIO()
    ss = getSampleStyleSheet()
    st = dict(
        title=ParagraphStyle("t", parent=ss["Title"], fontName=BOLD, fontSize=22, textColor=colors.white, alignment=TA_LEFT, leading=26),
        sub=ParagraphStyle("s", parent=ss["Normal"], fontName=BASE, fontSize=9.5, textColor=colors.HexColor("#D1E3F3"), leading=13),
        h1=ParagraphStyle("h1", parent=ss["Heading1"], fontName=BOLD, fontSize=14, textColor=colors.HexColor(NAVY), spaceBefore=14, spaceAfter=6, keepWithNext=1),
        body=ParagraphStyle("b", parent=ss["Normal"], fontName=BASE, fontSize=9.5, leading=14, spaceAfter=6),
        cap=ParagraphStyle("cap", parent=ss["Normal"], fontName=BOLD, fontSize=9.5, leading=14, spaceAfter=4, keepWithNext=1),
        small=ParagraphStyle("sm", parent=ss["Normal"], fontName=BASE, fontSize=8, leading=11, textColor=colors.HexColor(GREY)),
        cell=ParagraphStyle("c", parent=ss["Normal"], fontName=BASE, fontSize=8.2, leading=10.5),
        cellb=ParagraphStyle("cb", parent=ss["Normal"], fontName=BOLD, fontSize=8.2, leading=10.5),
        quote=ParagraphStyle("q", parent=ss["Normal"], fontName="DV-I" if BASE == "DV" else "Helvetica-Oblique", fontSize=8.8, leading=12,
                             leftIndent=10, textColor=colors.HexColor("#374151")),
    )
    W = letter[0] - 1.3 * inch

    def footer(canvas, doc):
        canvas.saveState()
        canvas.setFont(BASE, 7.5)
        canvas.setFillColor(colors.HexColor(GREY))
        canvas.drawString(0.65 * inch, 0.45 * inch, f"{brand} · {_mode_line(result)}")
        canvas.drawRightString(letter[0] - 0.65 * inch, 0.45 * inch, f"Page {doc.page}")
        canvas.restoreState()

    doc = SimpleDocTemplate(buf, pagesize=letter, leftMargin=0.65 * inch, rightMargin=0.65 * inch, topMargin=0.6 * inch, bottomMargin=0.75 * inch,
                            title=f"{brand} - Executive Insight Report", author=brand)
    el = []
    m = result["meta"]
    head = Table([[Paragraph("Executive Insight Report", st["title"])],
                  [Paragraph(f"{_md_to_rl(dataset_name)}<br/>{m['date_min']} – {m['date_max']} · generated {datetime.now():%b %d, %Y}", st["sub"])],
                  [Paragraph(f"<b>{_md_to_rl(brand)}</b> · {_md_to_rl(_mode_line(result))}", st["sub"])]], colWidths=[W])
    head.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, -1), colors.HexColor(NAVY)), ("LEFTPADDING", (0, 0), (-1, -1), 16), ("TOPPADDING", (0, 0), (0, 0), 14),
                              ("BOTTOMPADDING", (0, -1), (-1, -1), 12)]))
    el += [head, Spacer(1, 10)]
    if note:
        el += [Paragraph(_md_to_rl(note), st["small"]), Spacer(1, 4)]

    ks = _kpis(result, saved)
    cells = [[Paragraph(f"<font size=15 color='{NAVY}'><b>{v}</b></font><br/><font size=7.5 color='{GREY}'>{l}</font>", st["cell"]) for l, v in ks]]
    kt = Table(cells, colWidths=[W / len(ks)] * len(ks))
    kt.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, -1), colors.HexColor(LIGHT)), ("BOX", (0, 0), (-1, -1), 0.5, colors.HexColor("#E5E7EB")),
                            ("LINEAFTER", (0, 0), (-2, -1), 0.5, colors.white), ("TOPPADDING", (0, 0), (-1, -1), 8), ("BOTTOMPADDING", (0, 0), (-1, -1), 8)]))
    el += [kt]

    el.append(Paragraph("Executive summary", st["h1"]))
    for para in result["summary"]:
        el.append(Paragraph(_md_to_rl(para), st["body"]))
    if result.get("representative"):
        el.append(Paragraph("<b>Most representative statements</b> (extractive)", st["body"]))
        for q in result["representative"]:
            el.append(Paragraph("“" + _md_to_rl(q) + "”", st["quote"]))

    el.append(Paragraph("Top themes", st["h1"]))
    data = [["Theme", "Responses", "Tone", "Trend", "Concentrated at"]] + [[Paragraph(_md_to_rl(c) if i == 0 else c, st["cell"]) for i, c in enumerate(r)] for r in _theme_rows(result)]
    tt = Table(data, colWidths=[W * 0.38, W * 0.15, W * 0.1, W * 0.15, W * 0.22], repeatRows=1)
    tt.setStyle(_table_style())
    el.append(tt)
    if "themes" in charts:
        el += [Spacer(1, 8), Image(io.BytesIO(charts["themes"]), width=W, height=W * _ar(charts["themes"]))]

    el.append(Paragraph("Voice of the customer: example quotes", st["h1"]))
    for t in result["themes"][:6]:
        block = [Paragraph(f"<b>{_md_to_rl(t['label'])}</b>  <font color='{GREY}' size=8>· {t['mentions']} responses · tone {t['tone']:+.2f}</font>", st["body"])]
        if t.get("description"):
            block.append(Paragraph(_md_to_rl(t["description"]), st["small"]))
        for q in t["quotes"]:
            meta = " · ".join(x for x in (q["location"] if q["location"] != "All" else "", q["date"]) if x)
            block.append(Paragraph(f"“{_md_to_rl(q['text'])}” <font color='{GREY}' size=7.5>{_md_to_rl(meta)}</font>", st["quote"]))
        block.append(Spacer(1, 4))
        el.append(KeepTogether(block))

    el.append(Paragraph("Sentiment trends", st["h1"]))
    if "time" in charts:
        el += [Paragraph("Sentiment over time", st["cap"]), Image(io.BytesIO(charts["time"]), width=W, height=W * _ar(charts["time"]))]
    if "loc" in charts:
        el += [Spacer(1, 6), Paragraph("Sentiment by location", st["cap"]), Image(io.BytesIO(charts["loc"]), width=W, height=W * _ar(charts["loc"]))]

    el.append(Paragraph("Flagged urgent items", st["h1"]))
    urg = result["urgent"][:12]
    if urg:
        data = [["Priority", "Category", "Where / when", "Comment"]]
        for u in urg:
            data.append([Paragraph(f"<b>{u['priority']}</b>", st["cell"]), Paragraph(_md_to_rl(u["category"]), st["cell"]),
                         Paragraph(_md_to_rl(" · ".join(x for x in (u["location"] if u["location"] != "All" else "", u["date"]) if x)), st["cell"]),
                         Paragraph(_md_to_rl(u["text"]), st["cell"])])
        ut = Table(data, colWidths=[W * 0.1, W * 0.18, W * 0.17, W * 0.55], repeatRows=1)
        ut.setStyle(_table_style())
        el.append(ut)
        if len(result["urgent"]) > len(urg):
            el.append(Paragraph(f"+ {len(result['urgent']) - len(urg)} more flagged items in the app.", st["small"]))
    else:
        el.append(Paragraph("No urgent items were flagged.", st["body"]))

    el.append(Paragraph("Recommended actions", st["h1"]))
    data = [["Priority", "When", "Action and why"]]
    for a in result["actions"]:
        data.append([Paragraph(f"<b>{a['priority']}</b>", st["cell"]), Paragraph(_md_to_rl(a["timeframe"]), st["cell"]),
                     Paragraph(f"<b>{_md_to_rl(a['title'])}</b><br/>{_md_to_rl(a['rationale'])}", st["cell"])])
    at = Table(data, colWidths=[W * 0.1, W * 0.13, W * 0.77], repeatRows=1)
    at.setStyle(_table_style())
    el.append(at)

    el.append(Paragraph("Method and limitations", st["h1"]))
    el.append(Paragraph(_md_to_rl(m["method"]) + ".", st["small"]))
    if saved:
        el.append(Paragraph(f"Time-saved estimate: about {saved['manual_hours']:.1f} h of manual reading, tagging and write-up versus ~{saved['auto_hours'] * 60:.0f} min with automation "
                            f"(assumptions are adjustable in the app). Sentiment is lexicon-based and can misread sarcasm or domain jargon; flags are triage aids, not decisions. "
                            f"Review urgent items before acting.", st["small"]))
    doc.build(el, onFirstPage=footer, onLaterPages=footer)
    return buf.getvalue()


def _ar(png: bytes) -> float:
    from PIL import Image as PI
    w, h = PI.open(io.BytesIO(png)).size
    return h / w


def _table_style():
    return TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor(NAVY)), ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), BOLD), ("FONTSIZE", (0, 0), (-1, 0), 8.2), ("FONTNAME", (0, 1), (-1, -1), BASE), ("FONTSIZE", (0, 1), (-1, -1), 8.2),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor(LIGHT)]), ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("GRID", (0, 0), (-1, -1), 0.3, colors.HexColor("#E5E7EB")), ("TOPPADDING", (0, 0), (-1, -1), 4), ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
    ])


# ---------------------------------------------------------------- DOCX
def _shade(cell, hex_fill):
    tcPr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"), hex_fill.lstrip("#"))
    tcPr.append(shd)


def _add_md(par, text, size=10, color=None, italic=False):
    for t, b in _runs(text):
        r = par.add_run(t)
        r.bold = b
        r.italic = italic
        r.font.size = Pt(size)
        if color:
            r.font.color.rgb = RGBColor.from_string(color.lstrip("#"))


def _docx_table(doc, header, rows, widths):
    t = doc.add_table(rows=1, cols=len(header))
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    t.style = "Table Grid"
    t.autofit = False
    for i, h in enumerate(header):
        c = t.rows[0].cells[i]
        c.text = ""
        r = c.paragraphs[0].add_run(h)
        r.bold = True
        r.font.size = Pt(9)
        r.font.color.rgb = RGBColor(255, 255, 255)
        _shade(c, NAVY)
    for ri, row in enumerate(rows):
        cells = t.add_row().cells
        for i, val in enumerate(row):
            cells[i].text = ""
            _add_md(cells[i].paragraphs[0], val, size=8.5)
            if ri % 2 == 1:
                _shade(cells[i], LIGHT)
    for row in t.rows:
        for i, w in enumerate(widths):
            row.cells[i].width = Inches(w)
    return t


def build_docx(result: dict, brand: str, dataset_name: str, note: str = "", saved: dict | None = None) -> bytes:
    charts = make_charts(result)
    m = result["meta"]
    doc = Document()
    sec = doc.sections[0]
    sec.left_margin = sec.right_margin = Inches(0.8)
    sec.top_margin = sec.bottom_margin = Inches(0.7)
    doc.styles["Normal"].font.name = "Calibri"
    doc.styles["Normal"].font.size = Pt(10)

    band = doc.add_table(rows=1, cols=1)
    cell = band.rows[0].cells[0]
    _shade(cell, NAVY)
    p = cell.paragraphs[0]
    r = p.add_run("Executive Insight Report")
    r.bold = True
    r.font.size = Pt(22)
    r.font.color.rgb = RGBColor(255, 255, 255)
    for line in (f"{dataset_name}", f"{m['date_min']} – {m['date_max']} · generated {datetime.now():%b %d, %Y}", f"{brand} · {_mode_line(result)}"):
        pp = cell.add_paragraph()
        rr = pp.add_run(line)
        rr.font.size = Pt(9.5)
        rr.font.color.rgb = RGBColor(0xD1, 0xE3, 0xF3)
    if note:
        pn = doc.add_paragraph()
        _add_md(pn, note, size=8, color=GREY, italic=True)

    ks = _kpis(result, saved)
    kt = doc.add_table(rows=2, cols=len(ks))
    for i, (l, v) in enumerate(ks):
        c1, c2 = kt.rows[0].cells[i], kt.rows[1].cells[i]
        _shade(c1, LIGHT)
        _shade(c2, LIGHT)
        rv = c1.paragraphs[0].add_run(v)
        rv.bold = True
        rv.font.size = Pt(15)
        rv.font.color.rgb = RGBColor.from_string(NAVY.lstrip("#"))
        rl = c2.paragraphs[0].add_run(l)
        rl.font.size = Pt(8)
        rl.font.color.rgb = RGBColor.from_string(GREY.lstrip("#"))
        c1.paragraphs[0].alignment = c2.paragraphs[0].alignment = WD_ALIGN_PARAGRAPH.CENTER

    def h(text):
        hp = doc.add_paragraph()
        hp.paragraph_format.space_before = Pt(14)
        hp.paragraph_format.keep_with_next = True
        rr = hp.add_run(text)
        rr.bold = True
        rr.font.size = Pt(14)
        rr.font.color.rgb = RGBColor.from_string(NAVY.lstrip("#"))

    h("Executive summary")
    for para in result["summary"]:
        _add_md(doc.add_paragraph(), para, size=10)
    if result.get("representative"):
        _add_md(doc.add_paragraph(), "**Most representative statements** (extractive)", size=10)
        for q in result["representative"]:
            _add_md(doc.add_paragraph(), f"“{q}”", size=9.5, italic=True, color="#374151")

    h("Top themes")
    _docx_table(doc, ["Theme", "Responses", "Tone", "Trend", "Concentrated at"], _theme_rows(result), [2.5, 1.0, 0.6, 0.9, 1.4])
    if "themes" in charts:
        doc.add_paragraph().add_run().add_picture(io.BytesIO(charts["themes"]), width=Inches(6.6))

    h("Voice of the customer: example quotes")
    for t in result["themes"][:6]:
        pp = doc.add_paragraph()
        pp.paragraph_format.keep_with_next = True
        _add_md(pp, f"**{t['label']}**  ·  {t['mentions']} responses · tone {t['tone']:+.2f}", size=10)
        if t.get("description"):
            _add_md(doc.add_paragraph(), t["description"], size=8.5, color=GREY)
        for q in t["quotes"]:
            meta = " · ".join(x for x in (q["location"] if q["location"] != "All" else "", q["date"]) if x)
            qp = doc.add_paragraph()
            qp.paragraph_format.left_indent = Inches(0.2)
            _add_md(qp, f"“{q['text']}”", size=9.5, italic=True, color="#374151")
            rr = qp.add_run(f"  {meta}")
            rr.font.size = Pt(8)
            rr.font.color.rgb = RGBColor.from_string(GREY.lstrip("#"))

    h("Sentiment trends")
    if "time" in charts:
        doc.add_paragraph("Sentiment over time").runs[0].bold = True
        doc.add_paragraph().add_run().add_picture(io.BytesIO(charts["time"]), width=Inches(6.6))
    if "loc" in charts:
        doc.add_paragraph("Sentiment by location").runs[0].bold = True
        doc.add_paragraph().add_run().add_picture(io.BytesIO(charts["loc"]), width=Inches(6.6))

    h("Flagged urgent items")
    urg = result["urgent"][:12]
    if urg:
        rows = [[f"**{u['priority']}**", u["category"], " · ".join(x for x in (u["location"] if u["location"] != "All" else "", u["date"]) if x), u["text"]] for u in urg]
        _docx_table(doc, ["Priority", "Category", "Where / when", "Comment"], rows, [0.7, 1.2, 1.2, 3.8])
        if len(result["urgent"]) > len(urg):
            _add_md(doc.add_paragraph(), f"+ {len(result['urgent']) - len(urg)} more flagged items in the app.", size=8, color=GREY)
    else:
        doc.add_paragraph("No urgent items were flagged.")

    h("Recommended actions")
    _docx_table(doc, ["Priority", "When", "Action and why"],
                [[f"**{a['priority']}**", a["timeframe"], f"**{a['title']}**\n{a['rationale']}"] for a in result["actions"]], [0.8, 1.0, 5.1])

    h("Method and limitations")
    _add_md(doc.add_paragraph(), m["method"] + ".", size=8.5, color=GREY)
    if saved:
        _add_md(doc.add_paragraph(), f"Time-saved estimate: about {saved['manual_hours']:.1f} h of manual reading, tagging and write-up versus ~{saved['auto_hours'] * 60:.0f} min with automation. "
                "Sentiment is lexicon-based and can misread sarcasm or jargon; flags are triage aids, not decisions.", size=8.5, color=GREY)
    out = io.BytesIO()
    doc.save(out)
    return out.getvalue()
