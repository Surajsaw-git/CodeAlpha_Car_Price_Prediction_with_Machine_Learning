"""
create_carousel.py
==================
Car Price Prediction using Machine Learning

Purpose:
    Generate a 6-page landscape PDF presentation for LinkedIn carousels.

Usage:
    python src/create_carousel.py

Author: Data Scientist
Date  : June 2025
"""

import sys
from pathlib import Path

# Config
PROJECT_ROOT = Path(__file__).resolve().parent.parent
LINKEDIN_DIR = PROJECT_ROOT / "linkedin"
LINKEDIN_DIR.mkdir(exist_ok=True)

try:
    from reportlab.lib.pagesizes import letter, landscape
    from reportlab.lib import colors
    from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
    from reportlab.lib.units import cm
    from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, PageBreak, Table, TableStyle, HRFlowable
except ImportError:
    print("reportlab not installed. Skipping carousel generation.")
    sys.exit(0)


def build_carousel():
    pdf_path = LINKEDIN_DIR / "carousel.pdf"
    
    # landscape letter size
    doc = SimpleDocTemplate(
        str(pdf_path), pagesize=landscape(letter),
        rightMargin=1.5*cm, leftMargin=1.5*cm,
        topMargin=1.5*cm, bottomMargin=1.5*cm
    )

    styles = getSampleStyleSheet()
    NAVY = colors.HexColor("#2C3E50")
    TEAL = colors.HexColor("#1ABC9C")
    WHITE = colors.white

    title_style = ParagraphStyle("Title", parent=styles["Heading1"], textColor=WHITE, fontSize=30, alignment=1, spaceAfter=20, fontName="Helvetica-Bold")
    header_style = ParagraphStyle("Header", parent=styles["Heading2"], textColor=NAVY, fontSize=24, spaceBefore=10, spaceAfter=15, fontName="Helvetica-Bold")
    body_style = ParagraphStyle("Body", parent=styles["Normal"], fontSize=14, leading=20, textColor=colors.HexColor("#34495E"))

    story = []

    # Slide 1: Cover (Dark Navy)
    # Since background colors require canvas draw, we can simulate layout or draw simple tables.
    # A large table spanning the whole page works beautifully for colored slides:
    cover_data = [
        [Paragraph("🚗 Car Price Prediction<br/>using Machine Learning", title_style)],
        [Paragraph("End-to-End Regression Pipeline & Deployments", ParagraphStyle("Sub", parent=title_style, fontSize=16, textColor=TEAL))]
    ]
    tbl_cover = Table(cover_data, colWidths=[24*cm], rowHeights=[7*cm, 3*cm])
    tbl_cover.setStyle(TableStyle([
        ("BACKGROUND", (0,0), (-1,-1), NAVY),
        ("ALIGN", (0,0), (-1,-1), "CENTER"),
        ("VALIGN", (0,0), (-1,-1), "MIDDLE")
    ]))
    story.append(tbl_cover)
    story.append(PageBreak())

    # Slide 2: Problem & Dataset (Light Theme)
    story.append(Paragraph("The Challenge & The Data", header_style))
    story.append(HRFlowable(width="100%", thickness=2, color=TEAL, spaceAfter=20))
    story.append(Paragraph(
        "✔ <b>Information Asymmetry</b>: Pricing used cars is subjective and non-linear.<br/><br/>"
        "✔ <b>Dataset</b>: 6,926 unique car listings covering 36 distinct brands.<br/><br/>"
        "✔ <b>Key Target</b>: <code>selling_price</code> (log-transformed during training).<br/><br/>"
        "✔ <b>Attributes</b>: Engine power, mileage, car age, fuel types, transmission.",
        body_style
    ))
    story.append(PageBreak())

    # Slide 3: Model Comparison
    story.append(Paragraph("Model Performance comparison", header_style))
    story.append(HRFlowable(width="100%", thickness=2, color=TEAL, spaceAfter=20))
    
    comp_headers = ["Regressor Model", "R2 Score", "MAE (INR)", "MAPE"]
    comp_rows = [
        ["Linear Regression", "86.64%", "₹ 92,075", "20.61%"],
        ["Decision Tree", "84.30%", "₹ 94,431", "21.86%"],
        ["Random Forest (Tuned)", "92.76%", "₹ 72,744", "17.39%"],
        ["XGBoost", "91.90%", "₹ 71,415", "16.64%"]
    ]
    tbl_comp = Table([comp_headers] + comp_rows, colWidths=[8*cm, 5*cm, 5*cm, 5*cm])
    tbl_comp.setStyle(TableStyle([
        ("BACKGROUND", (0,0), (-1,0), NAVY),
        ("TEXTCOLOR", (0,0), (-1,0), WHITE),
        ("FONTNAME", (0,0), (-1,0), "Helvetica-Bold"),
        ("GRID", (0,0), (-1,-1), 0.5, colors.HexColor("#BDC3C7")),
        ("PADDING", (0,0), (-1,-1), 10),
        ("FONTSIZE", (0,0), (-1,-1), 12),
        ("ALIGN", (1,0), (-1,-1), "CENTER"),
        ("ROWBACKGROUNDS", (0,1), (-1,-1), [colors.HexColor("#EBF5FB"), WHITE])
    ]))
    story.append(tbl_comp)
    story.append(PageBreak())

    # Slide 4: Interpretability (SHAP)
    story.append(Paragraph("Interpretability with SHAP Values", header_style))
    story.append(HRFlowable(width="100%", thickness=2, color=TEAL, spaceAfter=20))
    story.append(Paragraph(
        "✔ <b>max_power_bhp (Engine Power)</b>: Strongest positive feature pricing impact.<br/><br/>"
        "✔ <b>Car_Age</b>: Primary negative feature pricing impact (depreciation age).<br/><br/>"
        "✔ <b>km_driven</b>: Capture usage wear, showing negative price impacts.<br/><br/>"
        "✔ <b>SHAP Summary Plots</b> verified model logic matches economic principles.",
        body_style
    ))
    story.append(PageBreak())

    # Slide 5: FastAPI & Streamlit Dashboards
    story.append(Paragraph("FastAPI Web Service & Streamlit UI", header_style))
    story.append(HRFlowable(width="100%", thickness=2, color=TEAL, spaceAfter=20))
    story.append(Paragraph(
        "✔ <b>FastAPI API (api.py)</b>: Health checks, single and batch POST prediction schema validation.<br/><br/>"
        "✔ <b>Streamlit Dashboard (dashboard.py)</b>: Responsive brand & fuel filters, price distribution plots, prediction forms with history logs, and CSV download export.<br/><br/>"
        "✔ <b>Docker Support</b>: Containerized services orchestrated via Docker Compose.",
        body_style
    ))
    story.append(PageBreak())

    # Slide 6: Summary & Outro (Dark Navy)
    outro_data = [
        [Paragraph("🚀 Thank You! Check out the Codebase", title_style)],
        [Paragraph("Complete project files available on GitHub", ParagraphStyle("SubOut", parent=title_style, fontSize=16, textColor=TEAL))]
    ]
    tbl_outro = Table(outro_data, colWidths=[24*cm], rowHeights=[7*cm, 3*cm])
    tbl_outro.setStyle(TableStyle([
        ("BACKGROUND", (0,0), (-1,-1), NAVY),
        ("ALIGN", (0,0), (-1,-1), "CENTER"),
        ("VALIGN", (0,0), (-1,-1), "MIDDLE")
    ]))
    story.append(tbl_outro)

    doc.build(story)
    print(f"LinkedIn Carousel PDF generated successfully at: {pdf_path}")


if __name__ == "__main__":
    build_carousel()
