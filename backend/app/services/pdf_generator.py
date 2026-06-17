"""Professional PDF report generator using ReportLab.

Generates enterprise-grade healthcare analytics PDF reports with:
- Cover page, executive summary, metrics tables, charts
- Cluster intelligence, anomaly detection, trend analysis
- AI interpretation, recommendations, technical appendix
- Disclaimer footer on every page
"""

import io
import datetime
from typing import List, Optional, Dict, Any

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import mm, inch
from reportlab.lib.enums import TA_CENTER, TA_LEFT, TA_RIGHT, TA_JUSTIFY
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle,
    PageBreak, HRFlowable, Image as RLImage
)
from reportlab.graphics.shapes import Drawing, Rect, String, Line
from reportlab.graphics.charts.lineplots import LinePlot
from reportlab.graphics.charts.barcharts import VerticalBarChart
from reportlab.graphics.widgets.markers import makeMarker
from reportlab.graphics import renderPDF

from backend.app.report_schemas import ReportRequest, GeminiReportResponse

# ── Color Palette ─────────────────────────────────────────
PRIMARY = colors.HexColor("#1e40af")
PRIMARY_LIGHT = colors.HexColor("#3b82f6")
ACCENT = colors.HexColor("#7c3aed")
SUCCESS = colors.HexColor("#059669")
WARNING = colors.HexColor("#d97706")
DANGER = colors.HexColor("#dc2626")
DARK = colors.HexColor("#0f172a")
GRAY = colors.HexColor("#64748b")
LIGHT_GRAY = colors.HexColor("#f1f5f9")
WHITE = colors.HexColor("#ffffff")
BORDER = colors.HexColor("#e2e8f0")

PIPELINE_VERSION = "1.0.0"


def _styles():
    """Build custom paragraph styles."""
    ss = getSampleStyleSheet()
    ss.add(ParagraphStyle("CoverTitle", parent=ss["Title"], fontSize=28,
                          textColor=PRIMARY, spaceAfter=6, alignment=TA_CENTER,
                          fontName="Helvetica-Bold"))
    ss.add(ParagraphStyle("CoverSub", parent=ss["Normal"], fontSize=13,
                          textColor=GRAY, alignment=TA_CENTER, spaceAfter=4))
    ss.add(ParagraphStyle("SectionHead", parent=ss["Heading1"], fontSize=16,
                          textColor=PRIMARY, spaceBefore=18, spaceAfter=8,
                          fontName="Helvetica-Bold", borderPadding=(0, 0, 4, 0)))
    ss.add(ParagraphStyle("SubHead", parent=ss["Heading2"], fontSize=12,
                          textColor=DARK, spaceBefore=10, spaceAfter=6,
                          fontName="Helvetica-Bold"))
    ss.add(ParagraphStyle("ReportBody", parent=ss["Normal"], fontSize=10,
                          textColor=DARK, leading=15, alignment=TA_JUSTIFY,
                          spaceAfter=6))
    ss.add(ParagraphStyle("SmallGray", parent=ss["Normal"], fontSize=8,
                          textColor=GRAY, alignment=TA_CENTER))
    ss.add(ParagraphStyle("Disclaimer", parent=ss["Normal"], fontSize=7,
                          textColor=GRAY, alignment=TA_CENTER, spaceBefore=4))
    ss.add(ParagraphStyle("MetricValue", parent=ss["Normal"], fontSize=20,
                          textColor=PRIMARY, fontName="Helvetica-Bold",
                          alignment=TA_CENTER))
    ss.add(ParagraphStyle("MetricLabel", parent=ss["Normal"], fontSize=8,
                          textColor=GRAY, alignment=TA_CENTER))
    ss.add(ParagraphStyle("Badge", parent=ss["Normal"], fontSize=9,
                          textColor=WHITE, fontName="Helvetica-Bold",
                          alignment=TA_CENTER))
    return ss


def _risk_color(level: str):
    return {"LOW": SUCCESS, "MEDIUM": WARNING, "HIGH": DANGER}.get(level, GRAY)


def _trend_symbol(trend: str) -> str:
    return {"Improving": "▲", "Declining": "▼", "Stable": "●",
            "Irregular": "◆", "Mixed": "◇"}.get(trend, "—")


def _header_footer(canvas, doc):
    """Draw header/footer on every page."""
    canvas.saveState()
    w, h = A4
    # Header line
    canvas.setStrokeColor(PRIMARY)
    canvas.setLineWidth(1.5)
    canvas.line(20 * mm, h - 18 * mm, w - 20 * mm, h - 18 * mm)
    canvas.setFont("Helvetica-Bold", 8)
    canvas.setFillColor(PRIMARY)
    canvas.drawString(20 * mm, h - 16 * mm, "HealthTraj AI — Analysis Report")
    canvas.setFont("Helvetica", 7)
    canvas.setFillColor(GRAY)
    canvas.drawRightString(w - 20 * mm, h - 16 * mm,
                           datetime.datetime.now().strftime("%Y-%m-%d %H:%M"))
    # Footer
    canvas.setStrokeColor(BORDER)
    canvas.setLineWidth(0.5)
    canvas.line(20 * mm, 14 * mm, w - 20 * mm, 14 * mm)
    canvas.setFont("Helvetica", 6)
    canvas.setFillColor(GRAY)
    canvas.drawString(20 * mm, 10 * mm,
                      "AI explanations are derived from computed ML outputs. "
                      "This report does not constitute medical advice.")
    canvas.drawRightString(w - 20 * mm, 10 * mm, f"Page {doc.page}")
    canvas.restoreState()


def _section_hr():
    return HRFlowable(width="100%", thickness=1, color=BORDER,
                      spaceBefore=6, spaceAfter=10)


def _build_cover(ss, req: ReportRequest, now: str) -> list:
    """Cover page elements."""
    elements = [Spacer(1, 60 * mm)]
    elements.append(Paragraph("HealthTraj AI", ss["CoverTitle"]))
    elements.append(Spacer(1, 4 * mm))
    elements.append(Paragraph("Health Trajectory Analysis Report", ss["CoverSub"]))
    elements.append(Spacer(1, 12 * mm))
    # Metadata table
    meta = [
        ["Dataset ID", req.dataset_id or "N/A"],
        ["Generated", now],
        ["Pipeline Version", PIPELINE_VERSION],
        ["Clustering Model", req.model or "N/A"],
        ["Risk Level", req.risk_level],
    ]
    t = Table(meta, colWidths=[55 * mm, 80 * mm])
    t.setStyle(TableStyle([
        ("FONTNAME", (0, 0), (0, -1), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, -1), 10),
        ("TEXTCOLOR", (0, 0), (0, -1), GRAY),
        ("TEXTCOLOR", (1, 0), (1, -1), DARK),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
        ("TOPPADDING", (0, 0), (-1, -1), 6),
        ("LINEBELOW", (0, 0), (-1, -2), 0.5, BORDER),
        ("ALIGN", (0, 0), (-1, -1), "LEFT"),
    ]))
    elements.append(t)
    elements.append(Spacer(1, 20 * mm))
    elements.append(Paragraph(
        "This report is generated from real ML pipeline outputs. "
        "All metrics, clusters, and anomaly scores are computed — not estimated.",
        ss["SmallGray"]))
    elements.append(PageBreak())
    return elements


def _build_executive(ss, insights: GeminiReportResponse) -> list:
    elements = [Paragraph("1. Executive Summary", ss["SectionHead"]), _section_hr()]
    if insights.executive_summary:
        elements.append(Paragraph(insights.executive_summary, ss["BodyText"]))
    else:
        elements.append(Paragraph("No executive summary available.", ss["BodyText"]))
    elements.append(Spacer(1, 4 * mm))
    return elements


def _build_metrics_table(ss, req: ReportRequest) -> list:
    """Health metrics summary table from real window data."""
    elements = [Paragraph("2. Health Metrics Summary", ss["SectionHead"]), _section_hr()]
    if not req.window_data:
        elements.append(Paragraph("No sensor data available.", ss["BodyText"]))
        return elements

    n = len(req.window_data)
    avg = lambda attr: round(sum(getattr(d, attr) for d in req.window_data) / n, 1)
    mn = lambda attr: round(min(getattr(d, attr) for d in req.window_data), 1)
    mx = lambda attr: round(max(getattr(d, attr) for d in req.window_data), 1)

    rows = [["Metric", "Average", "Min", "Max", "Unit"]]
    metrics_config = [
        ("TotalSteps", "Total Steps", "steps"),
        ("Calories", "Calories Burned", "kcal"),
        ("VeryActiveMinutes", "Very Active Minutes", "min"),
        ("SedentaryMinutes", "Sedentary Minutes", "min"),
        ("TotalMinutesAsleep", "Sleep Duration", "min"),
        ("hr_mean", "Resting Heart Rate", "bpm"),
        ("hr_std", "HR Variability (Std)", "bpm"),
    ]
    for attr, label, unit in metrics_config:
        rows.append([label, str(avg(attr)), str(mn(attr)), str(mx(attr)), unit])

    t = Table(rows, colWidths=[50 * mm, 30 * mm, 25 * mm, 25 * mm, 20 * mm])
    t.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), PRIMARY),
        ("TEXTCOLOR", (0, 0), (-1, 0), WHITE),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, -1), 9),
        ("ALIGN", (1, 0), (-1, -1), "CENTER"),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
        ("TOPPADDING", (0, 0), (-1, -1), 6),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [WHITE, LIGHT_GRAY]),
        ("LINEBELOW", (0, 0), (-1, -1), 0.5, BORDER),
        ("BOX", (0, 0), (-1, -1), 1, BORDER),
    ]))
    elements.append(t)
    elements.append(Spacer(1, 6 * mm))
    return elements


def _build_trend_chart(req: ReportRequest) -> Optional[Drawing]:
    """Line chart of 7-day trends for Steps, Sleep, HR."""
    if not req.window_data or len(req.window_data) < 2:
        return None

    d = Drawing(460, 180)
    lp = LinePlot()
    lp.x = 50
    lp.y = 30
    lp.width = 380
    lp.height = 130

    steps_data = [(i, w.TotalSteps / 1000) for i, w in enumerate(req.window_data)]
    sleep_data = [(i, w.TotalMinutesAsleep / 60) for i, w in enumerate(req.window_data)]
    hr_data = [(i, w.hr_mean) for i, w in enumerate(req.window_data)]

    lp.data = [steps_data, sleep_data, hr_data]
    lp.lines[0].strokeColor = PRIMARY_LIGHT
    lp.lines[0].strokeWidth = 2
    lp.lines[0].symbol = makeMarker("Circle")
    lp.lines[1].strokeColor = ACCENT
    lp.lines[1].strokeWidth = 2
    lp.lines[1].symbol = makeMarker("Square")
    lp.lines[2].strokeColor = DANGER
    lp.lines[2].strokeWidth = 2
    lp.lines[2].symbol = makeMarker("Diamond")

    lp.xValueAxis.valueMin = 0
    lp.xValueAxis.valueMax = len(req.window_data) - 1
    lp.xValueAxis.valueSteps = list(range(len(req.window_data)))
    lp.xValueAxis.labels.fontSize = 7
    lp.yValueAxis.labels.fontSize = 7

    d.add(lp)

    # Legend
    for i, (label, clr) in enumerate([("Steps (K)", PRIMARY_LIGHT),
                                       ("Sleep (hrs)", ACCENT),
                                       ("HR (bpm)", DANGER)]):
        x_pos = 80 + i * 140
        d.add(Rect(x_pos, 170, 10, 6, fillColor=clr, strokeColor=clr))
        d.add(String(x_pos + 14, 170, label, fontSize=7, fillColor=DARK))

    return d


def _build_anomaly_chart(req: ReportRequest) -> Optional[Drawing]:
    """Bar chart showing anomaly score breakdown."""
    scores = req.anomaly_scores
    data_vals = []
    labels = []
    clrs = []
    if scores.if_score is not None:
        data_vals.append(scores.if_score * 100)
        labels.append("IF")
        clrs.append(PRIMARY_LIGHT)
    if scores.dense_score is not None:
        data_vals.append(scores.dense_score * 100)
        labels.append("AE")
        clrs.append(ACCENT)
    if scores.lstm_score is not None:
        data_vals.append(scores.lstm_score * 100)
        labels.append("LSTM")
        clrs.append(WARNING)
    if scores.ensemble_score is not None:
        data_vals.append(scores.ensemble_score * 100)
        labels.append("Ensemble")
        clrs.append(DANGER)

    if len(data_vals) < 2:
        return None

    d = Drawing(300, 160)
    bc = VerticalBarChart()
    bc.x = 50
    bc.y = 30
    bc.width = 220
    bc.height = 110
    bc.data = [data_vals]
    bc.categoryAxis.categoryNames = labels
    bc.categoryAxis.labels.fontSize = 8
    bc.valueAxis.valueMin = 0
    bc.valueAxis.valueMax = 100
    bc.valueAxis.labels.fontSize = 7
    bc.valueAxis.labelTextFormat = "%d%%"
    bc.bars[0].fillColor = PRIMARY_LIGHT

    for i, c in enumerate(clrs):
        try:
            bc.bars[(0, i)].fillColor = c
        except Exception:
            pass

    d.add(bc)
    d.add(String(150, 150, "Anomaly Score Breakdown (%)", fontSize=8,
                 fillColor=DARK, textAnchor="middle"))
    return d


def _build_cluster_section(ss, req: ReportRequest,
                           insights: GeminiReportResponse) -> list:
    elements = [Paragraph("3. Cluster Intelligence", ss["SectionHead"]), _section_hr()]
    elements.append(Paragraph(
        f"<b>Assigned Cluster:</b> #{req.cluster_id} &nbsp;&nbsp; "
        f"<b>Algorithm:</b> {req.model or 'N/A'} &nbsp;&nbsp; "
        f"<b>K:</b> {req.k or 'N/A'} &nbsp;&nbsp; "
        f"<b>Silhouette:</b> {req.silhouette:.3f}" if req.silhouette else
        f"<b>Assigned Cluster:</b> #{req.cluster_id}",
        ss["BodyText"]))

    if req.cluster_summary:
        rows = [["Cluster", "Size", "Avg Steps", "Avg Calories", "Avg Sleep", "Avg HR"]]
        for cs in req.cluster_summary:
            marker = " ◄" if cs.cluster == req.cluster_id else ""
            rows.append([
                f"#{cs.cluster}{marker}", str(cs.size),
                str(cs.avg_steps or "—"), str(cs.avg_calories or "—"),
                str(cs.avg_sleep or "—"), str(cs.avg_hr or "—"),
            ])
        t = Table(rows, colWidths=[22 * mm, 18 * mm, 28 * mm, 28 * mm, 28 * mm, 22 * mm])
        t.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), PRIMARY),
            ("TEXTCOLOR", (0, 0), (-1, 0), WHITE),
            ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
            ("FONTSIZE", (0, 0), (-1, -1), 8),
            ("ALIGN", (0, 0), (-1, -1), "CENTER"),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
            ("TOPPADDING", (0, 0), (-1, -1), 5),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1), [WHITE, LIGHT_GRAY]),
            ("BOX", (0, 0), (-1, -1), 1, BORDER),
            ("LINEBELOW", (0, 0), (-1, -1), 0.5, BORDER),
        ]))
        elements.append(t)
        elements.append(Spacer(1, 4 * mm))

    if insights.cluster_interpretation:
        elements.append(Paragraph("<b>AI Interpretation:</b>", ss["SubHead"]))
        elements.append(Paragraph(insights.cluster_interpretation, ss["BodyText"]))

    return elements


def _build_anomaly_section(ss, req: ReportRequest,
                           insights: GeminiReportResponse) -> list:
    elements = [Paragraph("4. Anomaly Detection Results", ss["SectionHead"]),
                _section_hr()]
    rc = _risk_color(req.risk_level)
    elements.append(Paragraph(
        f"<b>Status:</b> {'ANOMALY DETECTED' if req.is_anomaly else 'Normal'} &nbsp;&nbsp; "
        f"<b>Risk Level:</b> <font color='{rc.hexval()}'>{req.risk_level}</font> &nbsp;&nbsp; "
        f"<b>Score:</b> {req.anomaly_score:.1%}",
        ss["BodyText"]))
    elements.append(Paragraph(f"<b>Pattern:</b> {req.pattern}", ss["BodyText"]))

    # Score breakdown table
    sc = req.anomaly_scores
    score_rows = [["Model", "Score", "Status"]]
    for name, val in [("Isolation Forest", sc.if_score),
                      ("Dense Autoencoder", sc.dense_score),
                      ("LSTM Autoencoder", sc.lstm_score),
                      ("Ensemble", sc.ensemble_score)]:
        if val is not None:
            status = "Flagged" if val > 0.65 else "Normal"
            score_rows.append([name, f"{val:.1%}", status])
    if len(score_rows) > 1:
        t = Table(score_rows, colWidths=[50 * mm, 30 * mm, 30 * mm])
        t.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), PRIMARY),
            ("TEXTCOLOR", (0, 0), (-1, 0), WHITE),
            ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
            ("FONTSIZE", (0, 0), (-1, -1), 9),
            ("ALIGN", (1, 0), (-1, -1), "CENTER"),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
            ("TOPPADDING", (0, 0), (-1, -1), 5),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1), [WHITE, LIGHT_GRAY]),
            ("BOX", (0, 0), (-1, -1), 1, BORDER),
        ]))
        elements.append(Spacer(1, 3 * mm))
        elements.append(t)

    # Anomaly chart
    chart = _build_anomaly_chart(req)
    if chart:
        elements.append(Spacer(1, 4 * mm))
        elements.append(chart)

    if insights.anomaly_interpretation:
        elements.append(Spacer(1, 3 * mm))
        elements.append(Paragraph("<b>AI Interpretation:</b>", ss["SubHead"]))
        elements.append(Paragraph(insights.anomaly_interpretation, ss["BodyText"]))

    return elements


def _build_trends_section(ss, req: ReportRequest,
                          insights: GeminiReportResponse) -> list:
    elements = [Paragraph("5. Trend Analysis", ss["SectionHead"]), _section_hr()]

    if req.trajectory_details and req.trajectory_details.metrics:
        rows = [["Metric", "Trend", "Direction", "Slope", "Mean"]]
        for name, m in req.trajectory_details.metrics.items():
            sym = _trend_symbol(m.trend)
            rows.append([name.capitalize(), m.trend, sym,
                         f"{m.slope:+.2f}", f"{m.mean:.0f}"])
        t = Table(rows, colWidths=[35 * mm, 30 * mm, 20 * mm, 25 * mm, 25 * mm])
        t.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), PRIMARY),
            ("TEXTCOLOR", (0, 0), (-1, 0), WHITE),
            ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
            ("FONTSIZE", (0, 0), (-1, -1), 9),
            ("ALIGN", (1, 0), (-1, -1), "CENTER"),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
            ("TOPPADDING", (0, 0), (-1, -1), 5),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1), [WHITE, LIGHT_GRAY]),
            ("BOX", (0, 0), (-1, -1), 1, BORDER),
        ]))
        elements.append(t)
        overall = req.trajectory_details.overall
        elements.append(Spacer(1, 3 * mm))
        elements.append(Paragraph(
            f"<b>Overall Trajectory:</b> {overall}", ss["BodyText"]))

    # Trend chart
    chart = _build_trend_chart(req)
    if chart:
        elements.append(Spacer(1, 4 * mm))
        elements.append(Paragraph("7-Day Sensor Trends", ss["SubHead"]))
        elements.append(chart)

    if insights.trend_summary:
        elements.append(Spacer(1, 3 * mm))
        elements.append(Paragraph(insights.trend_summary, ss["BodyText"]))

    return elements


def _build_ai_section(ss, insights: GeminiReportResponse) -> list:
    elements = [Paragraph("6. AI-Powered Interpretation", ss["SectionHead"]),
                _section_hr()]
    if insights.lifestyle_assessment:
        elements.append(Paragraph("<b>Lifestyle Assessment</b>", ss["SubHead"]))
        elements.append(Paragraph(insights.lifestyle_assessment, ss["BodyText"]))
    return elements


def _build_recommendations(ss, insights: GeminiReportResponse) -> list:
    elements = [Paragraph("7. Recommendations", ss["SectionHead"]), _section_hr()]
    elements.append(Paragraph(
        "<i>Based solely on computed ML outputs and detected patterns:</i>",
        ss["SmallGray"]))
    elements.append(Spacer(1, 3 * mm))
    if insights.recommendations:
        for i, rec in enumerate(insights.recommendations, 1):
            elements.append(Paragraph(f"<b>{i}.</b> {rec}", ss["BodyText"]))
    else:
        elements.append(Paragraph("No specific recommendations generated.", ss["BodyText"]))
    return elements


def _build_appendix(ss, req: ReportRequest, now: str) -> list:
    elements = [PageBreak(),
                Paragraph("8. Technical Appendix", ss["SectionHead"]), _section_hr()]
    rows = [
        ["Parameter", "Value"],
        ["Clustering Algorithm", req.model or "N/A"],
        ["Number of Clusters (K)", str(req.k or "N/A")],
        ["Silhouette Score", f"{req.silhouette:.4f}" if req.silhouette else "N/A"],
        ["PCA Components", str(req.pca_components or "N/A")],
        ["Feature Count", str(len(req.features_used))],
        ["Anomaly Strategy", "Weighted Ensemble (IF + AE + LSTM + Z-Score)"],
        ["Pipeline Version", PIPELINE_VERSION],
        ["Report Generated", now],
        ["Source Type", req.source_type or "N/A"],
    ]
    t = Table(rows, colWidths=[60 * mm, 80 * mm])
    t.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), PRIMARY),
        ("TEXTCOLOR", (0, 0), (-1, 0), WHITE),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTNAME", (0, 1), (0, -1), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, -1), 9),
        ("TEXTCOLOR", (0, 1), (0, -1), GRAY),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
        ("TOPPADDING", (0, 0), (-1, -1), 5),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [WHITE, LIGHT_GRAY]),
        ("BOX", (0, 0), (-1, -1), 1, BORDER),
        ("LINEBELOW", (0, 0), (-1, -1), 0.5, BORDER),
    ]))
    elements.append(t)

    if req.features_used:
        elements.append(Spacer(1, 6 * mm))
        elements.append(Paragraph("<b>Features Used in Pipeline:</b>", ss["SubHead"]))
        feat_text = ", ".join(req.features_used[:20])
        if len(req.features_used) > 20:
            feat_text += f" ... and {len(req.features_used) - 20} more"
        elements.append(Paragraph(feat_text, ss["BodyText"]))

    elements.append(Spacer(1, 10 * mm))
    elements.append(Paragraph(
        "DISCLAIMER: This report is generated by an automated ML pipeline. "
        "AI explanations are derived from computed ML outputs and do not constitute "
        "medical advice. Consult a healthcare professional for medical decisions.",
        ss["Disclaimer"]))
    return elements


def generate_pdf(req: ReportRequest,
                 insights: GeminiReportResponse) -> bytes:
    """Generate a complete PDF report and return raw bytes."""
    buf = io.BytesIO()
    now = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    doc = SimpleDocTemplate(
        buf, pagesize=A4,
        topMargin=22 * mm, bottomMargin=20 * mm,
        leftMargin=20 * mm, rightMargin=20 * mm,
        title="HealthTraj AI - Analysis Report",
        author="HealthTraj AI Pipeline",
    )

    ss = _styles()
    elements = []

    # 1. Cover page
    elements.extend(_build_cover(ss, req, now))
    # 2. Executive summary
    elements.extend(_build_executive(ss, insights))
    # 3. Health metrics table
    elements.extend(_build_metrics_table(ss, req))
    # 4. Cluster intelligence
    elements.extend(_build_cluster_section(ss, req, insights))
    elements.append(Spacer(1, 6 * mm))
    # 5. Anomaly detection
    elements.extend(_build_anomaly_section(ss, req, insights))
    elements.append(Spacer(1, 6 * mm))
    # 6. Trend analysis
    elements.extend(_build_trends_section(ss, req, insights))
    # 7. AI interpretation
    elements.extend(_build_ai_section(ss, insights))
    # 8. Recommendations
    elements.extend(_build_recommendations(ss, insights))
    # 9. Technical appendix
    elements.extend(_build_appendix(ss, req, now))

    doc.build(elements, onFirstPage=_header_footer, onLaterPages=_header_footer)
    return buf.getvalue()
