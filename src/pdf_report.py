from __future__ import annotations

from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import SimpleDocTemplate, Spacer, Paragraph, Table, TableStyle


def generate_pdf_report(output_path: Path, report: dict) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    document = SimpleDocTemplate(str(output_path), pagesize=A4, rightMargin=36, leftMargin=36, topMargin=36, bottomMargin=36)
    styles = getSampleStyleSheet()
    styles.add(ParagraphStyle(name="PlantTitle", parent=styles["Title"], fontSize=22, leading=26, textColor=colors.HexColor("#0F172A")))
    styles.add(ParagraphStyle(name="PlantBody", parent=styles["BodyText"], fontSize=11, leading=16))

    story = [
        Paragraph("PlantCare AI Prediction Report", styles["PlantTitle"]),
        Spacer(1, 0.2 * inch),
        Paragraph(f"<b>Predicted disease:</b> {report['disease']}", styles["PlantBody"]),
        Paragraph(f"<b>Confidence:</b> {report['confidence']:.2f}%", styles["PlantBody"]),
        Paragraph(f"<b>Model:</b> {report['model_name']}", styles["PlantBody"]),
        Spacer(1, 0.15 * inch),
        Paragraph(f"<b>Treatment advice:</b> {report['advice']}", styles["PlantBody"]),
        Spacer(1, 0.2 * inch),
    ]

    metrics = report.get("metrics", {})
    if metrics:
        data = [["Metric", "Value"]] + [[key, str(value)] for key, value in metrics.items()]
        table = Table(data, hAlign="LEFT", colWidths=[2.2 * inch, 3.5 * inch])
        table.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#14B8A6")),
                    ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                    ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5E1")),
                    ("BACKGROUND", (0, 1), (-1, -1), colors.HexColor("#F8FAFC")),
                    ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ]
            )
        )
        story.append(table)

    document.build(story)
    return output_path
