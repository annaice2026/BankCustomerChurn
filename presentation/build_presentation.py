"""
Build the PowerPoint presentation from the real experiment results.

Run from the project root AFTER `python src/eda.py` and `python src/train.py`:
    python presentation/build_presentation.py

Every number and chart on the result slides is read from the files in
results/. If a file is missing (the experiment has not run yet), the slide
shows a clearly labelled yellow PLACEHOLDER box instead of a made-up value.
Re-run this script after the experiment to replace the placeholders.
"""

import csv
import json
from pathlib import Path

from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.util import Inches, Pt

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = PROJECT_ROOT / "results"
FIGURES_DIR = RESULTS_DIR / "figures"
OUTPUT_PATH = PROJECT_ROOT / "presentation" / "Bank_Customer_Churn_Presentation.pptx"

PRESENTER = "Anna Elahi"
TITLE = "Bank Customer Churn Prediction"
SUBTITLE = "Using and Comparing Machine-Learning Algorithms"

# Colour palette
NAVY = "0B2545"
TEAL = "13A89E"
LIGHT_TEAL = "D9F2EF"
LIGHT = "F4F6FA"
DARK = "1F2933"
GREY = "6B7280"
WHITE = "FFFFFF"
BLUE = "2B8CBE"
ORANGE = "E8684C"
AMBER_FILL = "FFF4CC"
AMBER_LINE = "E0A800"
FONT = "Calibri"

# Right-to-left settings. They stay off for the English deck; the Persian
# builder (build_presentation_fa.py) switches them on.
RTL = False          # write paragraphs right-to-left and right-align them
FONT_CS = None       # font for "complex script" text such as Persian
LANG = None          # language tag for text runs, e.g. "fa-IR"

RUN_HINT = ("Run: python src/eda.py, then python src/train.py, "
            "then python presentation/build_presentation.py")

placeholders_used = []


# ---------------------------------------------------------------------------
# Reading results
# ---------------------------------------------------------------------------
def load_json(name):
    path = RESULTS_DIR / name
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def load_csv(name):
    path = RESULTS_DIR / name
    if not path.exists():
        return None
    with open(path, newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def fmt(value, digits=3):
    return "n/a" if value in (None, "") else f"{float(value):.{digits}f}"


def pct(value, digits=1):
    return "n/a" if value in (None, "") else f"{float(value) * 100:.{digits}f}%"


# ---------------------------------------------------------------------------
# Drawing helpers
# ---------------------------------------------------------------------------
def rgb(hex_code):
    return RGBColor.from_string(hex_code)


def style_run(run, size, color, bold=False, italic=False):
    run.font.name = FONT
    run.font.size = Pt(size)
    run.font.bold = bold
    run.font.italic = italic
    run.font.color.rgb = rgb(color)
    if FONT_CS or LANG:
        properties = run._r.get_or_add_rPr()
        if LANG:
            properties.set("lang", LANG)
        if FONT_CS:
            # PowerPoint draws Persian/Arabic letters with the "cs" font.
            complex_script = properties.find(qn("a:cs"))
            if complex_script is None:
                complex_script = properties.makeelement(qn("a:cs"), {})
                properties.append(complex_script)
            complex_script.set("typeface", FONT_CS)


def set_paragraph_direction(paragraph, align, rtl=None):
    """In an RTL deck, left alignment becomes right alignment.

    `rtl` controls the reading direction of this paragraph (default: RTL).
    Formulas in a Persian deck use rtl=False so they keep left-to-right order
    but are still right-aligned with the Persian text around them.
    """
    if rtl if rtl is not None else RTL:
        paragraph._p.get_or_add_pPr().set("rtl", "1")
    if RTL and align == PP_ALIGN.LEFT:
        align = PP_ALIGN.RIGHT
    paragraph.alignment = align


def write_paragraphs(text_frame, items, size=18, color=DARK, bold=False, align=PP_ALIGN.LEFT, space_after=6):
    """Write a list of paragraphs. An item is a string or a dict with overrides."""
    for index, item in enumerate(items):
        if isinstance(item, str):
            item = {"text": item}
        paragraph = text_frame.paragraphs[0] if index == 0 else text_frame.add_paragraph()
        text = item["text"]
        if item.get("bullet"):
            text = "•  " + text
        run = paragraph.add_run()
        run.text = text
        style_run(run, item.get("size", size), item.get("color", color), item.get("bold", bold), item.get("italic", False))
        set_paragraph_direction(paragraph, item.get("align", align), item.get("rtl"))
        paragraph.space_after = Pt(item.get("space_after", space_after))


def add_text(slide, x, y, w, h, items, size=18, color=DARK, bold=False, align=PP_ALIGN.LEFT,
             anchor=MSO_ANCHOR.TOP, space_after=6):
    box = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    frame = box.text_frame
    frame.word_wrap = True
    frame.vertical_anchor = anchor
    frame.margin_left = frame.margin_right = Inches(0.05)
    frame.margin_top = frame.margin_bottom = Inches(0.03)
    write_paragraphs(frame, items, size, color, bold, align, space_after)
    return box


def add_box(slide, x, y, w, h, fill=None, line=None, shape=MSO_SHAPE.RECTANGLE, line_width=1.0,
            items=None, size=16, color=DARK, bold=False, align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE):
    shape_obj = slide.shapes.add_shape(shape, Inches(x), Inches(y), Inches(w), Inches(h))
    if fill:
        shape_obj.fill.solid()
        shape_obj.fill.fore_color.rgb = rgb(fill)
    else:
        shape_obj.fill.background()
    if line:
        shape_obj.line.color.rgb = rgb(line)
        shape_obj.line.width = Pt(line_width)
    else:
        shape_obj.line.fill.background()
    shape_obj.shadow.inherit = False
    if items:
        frame = shape_obj.text_frame
        frame.word_wrap = True
        frame.vertical_anchor = anchor
        frame.margin_left = frame.margin_right = Inches(0.1)
        write_paragraphs(frame, items, size, color, bold, align, space_after=3)
    return shape_obj


def add_arrow(slide, x, y, w, h, direction="right", color=GREY):
    shape = {"right": MSO_SHAPE.RIGHT_ARROW, "left": MSO_SHAPE.LEFT_ARROW}.get(direction, MSO_SHAPE.DOWN_ARROW)
    return add_box(slide, x, y, w, h, fill=color, shape=shape)


def add_placeholder(slide, x, y, w, h, what):
    placeholders_used.append(what)
    add_box(slide, x, y, w, h, fill=AMBER_FILL, line=AMBER_LINE, line_width=1.5, items=[
        {"text": "PLACEHOLDER - no real result yet", "bold": True, "size": 16},
        {"text": what, "size": 14},
        {"text": RUN_HINT, "size": 11, "color": GREY},
    ])


def add_image_fit(slide, path, x, y, w, h):
    """Insert an image, scaled to fit inside the box while keeping its shape."""
    with Image.open(path) as image:
        width_px, height_px = image.size
    scale = min(w / width_px, h / height_px)
    draw_w, draw_h = width_px * scale, height_px * scale
    slide.shapes.add_picture(str(path), Inches(x + (w - draw_w) / 2), Inches(y + (h - draw_h) / 2),
                             Inches(draw_w), Inches(draw_h))


def image_or_placeholder(slide, filename, x, y, w, h, what):
    path = FIGURES_DIR / filename
    if path.exists():
        add_image_fit(slide, path, x, y, w, h)
    else:
        add_placeholder(slide, x, y, w, h, f"{what} (results/figures/{filename})")


def add_table(slide, data, x, y, w, h, col_widths=None, font_size=14, highlight_row=None):
    rows, cols = len(data), len(data[0])
    table = slide.shapes.add_table(rows, cols, Inches(x), Inches(y), Inches(w), Inches(h)).table
    if col_widths:
        for index, width in enumerate(col_widths):
            table.columns[index].width = Inches(width)
    for r in range(rows):
        for c in range(cols):
            cell = table.cell(r, c)
            cell.text = str(data[r][c])
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            cell.margin_left = cell.margin_right = Inches(0.08)
            paragraph = cell.text_frame.paragraphs[0]
            # The model/feature name column is the first one (last one in RTL decks).
            name_column = cols - 1 if RTL else 0
            set_paragraph_direction(paragraph, PP_ALIGN.LEFT if c == name_column else PP_ALIGN.CENTER)
            for run in paragraph.runs:
                style_run(run, font_size, WHITE if r == 0 else DARK, bold=(r == 0 or r == highlight_row))
            cell.fill.solid()
            if r == 0:
                cell.fill.fore_color.rgb = rgb(NAVY)
            elif r == highlight_row:
                cell.fill.fore_color.rgb = rgb(LIGHT_TEAL)
            else:
                cell.fill.fore_color.rgb = rgb(WHITE if r % 2 else LIGHT)
    return table


def add_stat_card(slide, x, y, w, h, value, label):
    add_box(slide, x, y, w, h, fill=LIGHT, line="D5DAE3", shape=MSO_SHAPE.ROUNDED_RECTANGLE, items=[
        {"text": value, "size": 26, "bold": True, "color": TEAL},
        {"text": label, "size": 13, "color": GREY},
    ])


def new_content_slide(prs, title, number, notes=""):
    slide = prs.slides.add_slide(prs.slide_layouts[6])  # blank layout
    add_box(slide, 0, 0, 13.333, 0.12, fill=TEAL)
    add_text(slide, 0.6, 0.35, 12.1, 0.8, [{"text": title, "size": 30, "bold": True, "color": NAVY}])
    add_box(slide, 0.6, 1.1, 1.2, 0.06, fill=TEAL)
    add_text(slide, 0.6, 7.0, 9, 0.35, [f"{PRESENTER}  |  {TITLE}"], size=11, color=GREY)
    add_text(slide, 11.7, 7.0, 1.0, 0.35, [str(number)], size=11, color=GREY, align=PP_ALIGN.RIGHT)
    if notes:
        slide.notes_slide.notes_text_frame.text = notes
    return slide


# ---------------------------------------------------------------------------
# Slides
# ---------------------------------------------------------------------------
def slide_title(prs):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    add_box(slide, 0, 0, 13.333, 7.5, fill=NAVY)
    add_box(slide, 9.6, -1.2, 5.2, 5.2, fill="13406B", shape=MSO_SHAPE.OVAL)
    add_box(slide, 10.8, 3.6, 3.6, 3.6, fill="0F6E73", shape=MSO_SHAPE.OVAL)
    add_box(slide, 0.8, 2.0, 0.12, 2.6, fill=TEAL)
    add_text(slide, 1.15, 1.9, 9.5, 1.2, [{"text": TITLE, "size": 44, "bold": True, "color": WHITE}])
    add_text(slide, 1.15, 3.0, 9.5, 0.8, [{"text": SUBTITLE, "size": 26, "color": "9FE3DC"}])
    add_text(slide, 1.15, 3.95, 9.5, 0.6, [{"text": "University Machine-Learning Course Project", "size": 18, "color": "C7D2E0"}])
    add_text(slide, 1.15, 5.3, 9.5, 0.6, [{"text": f"Presented by: {PRESENTER}", "size": 24, "bold": True, "color": WHITE}])
    slide.notes_slide.notes_text_frame.text = (
        f"Good morning. My name is {PRESENTER}. My project predicts which bank customers are likely to leave "
        "the bank, and compares several machine-learning algorithms for this task."
    )


def slide_introduction(prs):
    slide = new_content_slide(prs, "Introduction and Business Problem", 2,
                              "Explain what churn is and why a bank cares about predicting it early.")
    add_text(slide, 0.6, 1.5, 6.6, 5.2, [
        {"text": "Customer churn means a customer closes their relationship with the bank and leaves.", "bullet": True},
        {"text": "Every customer who leaves takes away future revenue. Keeping an existing customer "
                 "is usually cheaper than winning a new one.", "bullet": True},
        {"text": "Banks already store data about their customers: demographics, products, balance and activity.", "bullet": True},
        {"text": "Question of this project: can this data tell us in advance which customers are likely to leave?",
         "bullet": True, "bold": True, "color": NAVY},
    ], size=20, space_after=14)
    steps = [("1  Predict", "Estimate each customer's churn risk"),
             ("2  Target", "Focus retention offers on high-risk customers"),
             ("3  Retain", "Keep revenue and customer relationships")]
    for index, (head, text) in enumerate(steps):
        y = 1.6 + index * 1.75
        add_box(slide, 7.8, y, 4.9, 1.35, fill=LIGHT_TEAL if index != 1 else LIGHT, line=TEAL,
                shape=MSO_SHAPE.ROUNDED_RECTANGLE, items=[
                    {"text": head, "size": 20, "bold": True, "color": NAVY},
                    {"text": text, "size": 15},
                ])
        if index < 2:
            add_arrow(slide, 10.05, y + 1.38, 0.4, 0.34, direction="down", color=TEAL)


def slide_objective(prs):
    slide = new_content_slide(prs, "Project Objective and Classification Task", 3,
                              "Binary supervised classification: the label Exited is known for historical customers.")
    add_box(slide, 0.8, 1.6, 3.6, 1.8, fill=LIGHT, line=BLUE, shape=MSO_SHAPE.ROUNDED_RECTANGLE, items=[
        {"text": "Customer features", "bold": True, "size": 18, "color": NAVY},
        {"text": "credit score, country, gender, age, tenure, balance, products, activity, salary", "size": 13},
    ])
    add_arrow(slide, 4.6, 2.25, 0.9, 0.5, color=TEAL)
    add_box(slide, 5.7, 1.6, 2.9, 1.8, fill=NAVY, shape=MSO_SHAPE.ROUNDED_RECTANGLE, items=[
        {"text": "Machine-learning classifier", "bold": True, "size": 18, "color": WHITE},
        {"text": "learned from past customers", "size": 13, "color": "C7D2E0"},
    ])
    add_arrow(slide, 8.8, 2.25, 0.9, 0.5, color=TEAL)
    add_box(slide, 9.9, 1.6, 2.8, 1.8, fill=LIGHT_TEAL, line=TEAL, shape=MSO_SHAPE.ROUNDED_RECTANGLE, items=[
        {"text": "Exited?", "bold": True, "size": 20, "color": NAVY},
        {"text": "1 = leaves the bank", "size": 14, "color": ORANGE, "bold": True},
        {"text": "0 = stays", "size": 14, "color": BLUE, "bold": True},
    ])
    add_text(slide, 0.8, 3.9, 11.9, 3.0, [
        {"text": "Task type: binary supervised classification (each historical customer has a known label).", "bullet": True},
        {"text": "Target column: Exited. The positive class is Exited = 1 (the customer left).", "bullet": True},
        {"text": "Objective: compare Logistic Regression, Decision Tree, KNN and SVM (plus a neural network "
                 "as an additional model) with the same data, preprocessing and evaluation.", "bullet": True},
        {"text": "Choose the best model with cross-validation, then confirm it once on an untouched test set.", "bullet": True},
    ], size=19, space_after=10)


def slide_dataset(prs, dataset_summary):
    slide = new_content_slide(prs, "Dataset Overview and Target Variable", 4,
                              "Source: Kaggle - Churn Modelling / Bank Customer Churn Prediction.")
    if dataset_summary:
        target = dataset_summary["target"]
        cards = [
            (f"{dataset_summary['rows']:,}", "customers (rows)"),
            (str(dataset_summary["columns"]), "columns"),
            (pct(target["churn_rate"]), "churn rate (Exited = 1)"),
            (str(dataset_summary["total_missing_values"]), "missing values"),
        ]
        for index, (value, label) in enumerate(cards):
            add_stat_card(slide, 0.6 + index * 1.62, 1.45, 1.5, 1.15, value, label)
    else:
        add_placeholder(slide, 0.6, 1.45, 6.4, 1.15, "Dataset size, churn rate and missing values")

    features = [
        ["Feature", "Meaning"],
        ["CreditScore", "Credit score of the customer"],
        ["Geography / Gender", "Country and gender (categorical)"],
        ["Age / Tenure", "Age; years as a bank customer"],
        ["Balance", "Account balance"],
        ["NumOfProducts", "Number of bank products used"],
        ["HasCrCard / IsActiveMember", "Has a credit card; is an active member (0/1)"],
        ["EstimatedSalary", "Estimated yearly salary"],
        ["Exited (target)", "1 = left the bank, 0 = stayed"],
    ]
    add_table(slide, features, 0.6, 2.85, 6.4, 3.9, col_widths=[2.6, 3.8], font_size=12)
    image_or_placeholder(slide, "eda_target_distribution.png", 7.4, 1.4, 5.4, 4.7, "Target distribution chart")
    if dataset_summary:
        schema = dataset_summary["schema_check"]
        note = ("Columns match the commonly reported schema." if schema["matches_expected"]
                else f"Schema differences - missing: {schema['missing_columns'] or 'none'}; extra: {schema['extra_columns'] or 'none'}")
        add_text(slide, 7.4, 6.2, 5.4, 0.7, [note], size=12, color=GREY)


def slide_preprocessing(prs, dataset_summary):
    slide = new_content_slide(prs, "Data Exploration and Preprocessing", 5,
                              "All learning preprocessing steps sit inside a Pipeline, so they are fitted on training data only.")
    steps = [
        ("Explore", "Missing values, duplicates, distributions, invalid values"),
        ("Keep outliers", "Extreme ages and balances are real customers"),
        ("Drop identifiers", "RowNumber, CustomerId, Surname carry no signal"),
        ("One-hot encode", "Geography and Gender become 0/1 columns"),
        ("Scale numbers", "Standardise for LR, KNN, SVM and MLP"),
        ("Pipeline", "Fitted on training folds only - no leakage"),
    ]
    for index, (head, text) in enumerate(steps):
        y = 1.45 + index * 0.9
        add_box(slide, 0.6, y, 0.6, 0.72, fill=TEAL, shape=MSO_SHAPE.OVAL,
                items=[{"text": str(index + 1), "bold": True, "color": WHITE, "size": 16}])
        add_text(slide, 1.35, y - 0.02, 5.6, 0.8, [
            {"text": head, "bold": True, "size": 17, "color": NAVY, "space_after": 0},
            {"text": text, "size": 14, "color": DARK},
        ])
    image_or_placeholder(slide, "eda_churn_rate_by_category.png", 7.1, 1.35, 5.8, 4.6, "Churn rate by category chart")
    if dataset_summary:
        outliers = dataset_summary.get("potential_outliers", {})
        outlier_text = ", ".join(f"{k}: {v}" for k, v in outliers.items() if v) or "none"
        add_text(slide, 7.1, 6.05, 5.8, 0.9, [
            f"Duplicates: {dataset_summary['duplicate_rows']}  |  Missing values: {dataset_summary['total_missing_values']}",
            f"Potential outliers (1.5 x IQR, kept): {outlier_text}",
        ], size=12, color=GREY, space_after=2)


def slide_algorithms(prs, selection):
    slide = new_content_slide(prs, "Algorithms Compared", 6,
                              "All models are scikit-learn baselines with reasonable default hyperparameters.")
    cards = [
        ("Logistic Regression", "Weighted sum of features turned into a churn probability by an S-shaped (sigmoid) curve.", "Simple, fast, interpretable baseline"),
        ("Decision Tree", "Learns a flow-chart of yes/no questions (max depth 5).", "Easy to explain; no scaling needed"),
        ("K-Nearest Neighbors", "Predicts the majority outcome of the 15 most similar customers.", "Captures local patterns; needs scaling"),
        ("Support Vector Machine", "Finds the widest-margin boundary; the RBF kernel allows curved boundaries.", "Strong on mid-sized tabular data"),
        ("Neural Network (MLP)", "Two hidden layers (32 and 16 neurons) learn non-linear combinations.", "ADDITIONAL model - benchmark only"),
    ]
    positions = [(0.6, 1.45), (4.75, 1.45), (8.9, 1.45), (2.7, 4.15), (6.85, 4.15)]
    for (name, text, why), (x, y) in zip(cards, positions):
        additional = name.startswith("Neural")
        add_box(slide, x, y, 3.85, 2.45, fill=LIGHT if not additional else "FFF8EC",
                line=TEAL if not additional else AMBER_LINE, shape=MSO_SHAPE.ROUNDED_RECTANGLE,
                anchor=MSO_ANCHOR.TOP, items=[
                    {"text": name, "bold": True, "size": 18, "color": NAVY},
                    {"text": text, "size": 13},
                    {"text": why, "size": 12, "italic": True, "color": TEAL if not additional else "9A6B00"},
                ])
    add_text(slide, 0.6, 6.62, 12.1, 0.38, [
        "Also taught but not used: Linear Regression (regression) and K-Means / K-Medoids (clustering)."
    ], size=12, color=GREY)


def slide_experiment(prs, split_summary, dataset_summary):
    slide = new_content_slide(prs, "Experimental Design", 7,
                              "The test set is never used to choose a model. All models see identical folds.")
    total = (split_summary["train_rows"] + split_summary["test_rows"]) if split_summary else None
    add_box(slide, 0.6, 1.45, 6.4, 0.65, fill=NAVY, shape=MSO_SHAPE.ROUNDED_RECTANGLE, items=[
        {"text": f"Cleaned dataset ({total:,} rows)" if total else "Cleaned dataset", "bold": True, "color": WHITE, "size": 16}])
    add_arrow(slide, 2.4, 2.15, 0.35, 0.35, direction="down", color=TEAL)
    add_arrow(slide, 6.05, 2.15, 0.35, 0.35, direction="down", color=ORANGE)
    train_label = f"Training set 80% ({split_summary['train_rows']:,})" if split_summary else "Training set 80%"
    test_label = f"Test 20% ({split_summary['test_rows']:,})" if split_summary else "Test set 20%"
    add_box(slide, 0.6, 2.55, 4.85, 0.65, fill=BLUE, shape=MSO_SHAPE.ROUNDED_RECTANGLE,
            items=[{"text": train_label, "bold": True, "color": WHITE, "size": 15}])
    add_box(slide, 5.6, 2.55, 1.4, 0.65, fill=ORANGE, shape=MSO_SHAPE.ROUNDED_RECTANGLE,
            items=[{"text": test_label, "bold": True, "color": WHITE, "size": 11}])
    add_text(slide, 5.45, 3.25, 1.7, 0.6, ["locked until the final evaluation"], size=10, color=GREY, align=PP_ALIGN.CENTER)

    add_text(slide, 0.6, 3.3, 4.8, 0.4, [{"text": "Stratified 5-fold cross-validation", "bold": True, "size": 14, "color": NAVY}])
    for fold in range(5):
        y = 3.75 + fold * 0.5
        add_text(slide, 0.6, y, 0.8, 0.4, [f"Fold {fold + 1}"], size=12, color=GREY, anchor=MSO_ANCHOR.MIDDLE)
        for part in range(5):
            is_validation = part == fold
            add_box(slide, 1.45 + part * 0.8, y, 0.74, 0.4, fill=ORANGE if is_validation else "9ECAE1",
                    items=[{"text": "valid." if is_validation else "train", "size": 10,
                            "color": WHITE if is_validation else NAVY}])
    add_text(slide, 0.6, 6.3, 6.4, 0.5, ["Each fold is used once for validation; the score is the mean over 5 folds."],
             size=12, color=GREY)

    churn_note = (f"Churn rate is {pct(split_summary['train_churn_rate'])} in training and "
                  f"{pct(split_summary['test_churn_rate'])} in test thanks to stratify=y."
                  if split_summary else "Stratification keeps the churn rate equal in both parts.")
    add_text(slide, 7.5, 1.45, 5.3, 5.4, [
        {"text": "80/20 train-test split with stratify=y and random_state=42 (reproducible).", "bullet": True},
        {"text": churn_note, "bullet": True},
        {"text": "Stratified 5-fold cross-validation on the training set; every model uses the same folds.", "bullet": True},
        {"text": "Encoding and scaling live inside a scikit-learn Pipeline, re-fitted on each training fold: "
                 "no information leaks from the validation fold.", "bullet": True},
        {"text": "Model selection: highest mean cross-validation F1-score (ROC-AUC breaks ties).", "bullet": True, "bold": True},
        {"text": "The chosen model is re-trained on the full training set and tested once on the test set.", "bullet": True},
    ], size=16, space_after=10)


def slide_metrics(prs):
    slide = new_content_slide(prs, "Evaluation Metrics", 8,
                              "Positive class = Exited = 1. Accuracy alone is misleading because most customers stay.")
    add_text(slide, 1.85, 1.4, 4.6, 0.4, [{"text": "Predicted", "bold": True, "size": 14, "color": GREY}], align=PP_ALIGN.CENTER)
    add_text(slide, 1.85, 1.75, 2.3, 0.4, ["Stays (0)"], size=13, color=GREY, align=PP_ALIGN.CENTER)
    add_text(slide, 4.15, 1.75, 2.3, 0.4, ["Leaves (1)"], size=13, color=GREY, align=PP_ALIGN.CENTER)
    add_text(slide, 0.5, 2.2, 1.3, 1.6, ["Actually stays (0)"], size=13, color=GREY, anchor=MSO_ANCHOR.MIDDLE)
    add_text(slide, 0.5, 3.85, 1.3, 1.6, ["Actually leaves (1)"], size=13, color=GREY, anchor=MSO_ANCHOR.MIDDLE)
    cells = [
        (1.85, 2.2, "TN", "True Negative", "loyal customer correctly left alone", "DCEBF7"),
        (4.15, 2.2, "FP", "False Positive", "false alarm: retention offer wasted", "FBE3DC"),
        (1.85, 3.85, "FN", "False Negative", "churner missed: customer is lost", "FBE3DC"),
        (4.15, 3.85, "TP", "True Positive", "churner correctly flagged in time", "DCEBF7"),
    ]
    for x, y, short, name, meaning, fill in cells:
        add_box(slide, x, y, 2.2, 1.55, fill=fill, line="C9CED6", items=[
            {"text": short, "bold": True, "size": 24, "color": NAVY},
            {"text": name, "bold": True, "size": 12},
            {"text": meaning, "size": 11, "color": GREY},
        ])
    add_text(slide, 0.6, 5.6, 6.0, 1.3, [
        {"text": "Trade-off: raising Recall catches more churners but usually adds false alarms (lower Precision). "
                 "The bank must balance lost customers against wasted retention budget.", "size": 13, "color": NAVY},
    ])
    add_text(slide, 7.0, 1.45, 5.8, 5.4, [
        {"text": "Accuracy = (TP + TN) / all", "bold": True, "color": NAVY, "space_after": 0},
        {"text": "Share of all predictions that are correct.", "size": 14},
        {"text": "Precision = TP / (TP + FP)", "bold": True, "color": NAVY, "space_after": 0},
        {"text": "Of the customers we flag, how many really leave?", "size": 14},
        {"text": "Recall = TP / (TP + FN)", "bold": True, "color": NAVY, "space_after": 0},
        {"text": "Of the customers who really leave, how many do we catch?", "size": 14},
        {"text": "F1-score = 2 x P x R / (P + R)", "bold": True, "color": NAVY, "space_after": 0},
        {"text": "Balance of Precision and Recall - our selection metric.", "size": 14},
        {"text": "ROC-AUC", "bold": True, "color": NAVY, "space_after": 0},
        {"text": "How well the model ranks churners above stayers over all thresholds (0.5 = random, 1 = perfect).", "size": 14},
    ], size=17, space_after=10)


def slide_results(prs, cv_rows, selection, test_metrics):
    slide = new_content_slide(prs, "Model Comparison Results", 9,
                              "Cross-validation scores on the training set (mean ± standard deviation over 5 folds).")
    if not cv_rows:
        add_placeholder(slide, 0.6, 1.5, 12.1, 4.0, "Cross-validation comparison table (results/cv_results.csv)")
    else:
        best = selection["selected_model"] if selection else None
        header = ["Model", "Accuracy", "Precision", "Recall", "F1-score", "ROC-AUC"]
        keys = ["accuracy", "precision", "recall", "f1", "roc_auc"]
        data, highlight = [header], None
        for index, row in enumerate(cv_rows, start=1):
            name = row["model"] + (" (additional)" if row.get("additional_model") == "True" else "")
            data.append([name] + [f"{fmt(row[k + '_mean'])} ± {fmt(row[k + '_std'])}" for k in keys])
            if row["model"] == best:
                highlight = index
        add_table(slide, data, 0.6, 1.45, 12.1, 0.5 * len(data), col_widths=[3.1, 1.8, 1.8, 1.8, 1.8, 1.8],
                  font_size=13, highlight_row=highlight)
        if best:
            add_text(slide, 0.6, 1.6 + 0.5 * len(data), 12.1, 0.5, [
                {"text": f"Selected: {best} (highest mean CV F1"
                         + (")" if selection.get("additional_models_eligible") else " of the 4 main algorithms)"),
                 "bold": True, "color": TEAL, "size": 16}])

    if test_metrics:
        labels = [("accuracy", "Accuracy"), ("precision", "Precision"), ("recall", "Recall"), ("f1", "F1-score"), ("roc_auc", "ROC-AUC")]
        add_text(slide, 0.6, 5.0, 12.1, 0.4, [{"text": f"{test_metrics['model']} on the untouched test set "
                                                        f"({test_metrics['n_samples']:,} customers):", "bold": True, "size": 15, "color": NAVY}])
        for index, (key, label) in enumerate(labels):
            add_stat_card(slide, 0.6 + index * 2.45, 5.45, 2.25, 1.3, fmt(test_metrics[key]), label)
    else:
        add_placeholder(slide, 0.6, 5.0, 12.1, 1.75, "Test-set metrics of the selected model (results/test_metrics.json)")


def slide_confusion(prs, test_metrics):
    slide = new_content_slide(prs, "Confusion Matrix and Interpretation", 10,
                              "Read the matrix as: rows = what really happened, columns = what the model predicted.")
    image_or_placeholder(slide, "test_confusion_matrix.png", 0.6, 1.4, 5.8, 5.4, "Confusion matrix of the selected model")
    if not test_metrics:
        add_placeholder(slide, 6.9, 1.5, 5.9, 5.0, "Interpretation of TP, FP, TN, FN from the real test predictions")
        return
    m = test_metrics
    churners, flagged = m["tp"] + m["fn"], m["tp"] + m["fp"]
    baseline = (m["tn"] + m["fp"]) / m["n_samples"]
    add_text(slide, 6.9, 1.45, 5.9, 5.4, [
        {"text": f"TP = {m['tp']}: churners correctly flagged.", "bullet": True},
        {"text": f"FN = {m['fn']}: churners the model missed - the costliest error for retention.", "bullet": True},
        {"text": f"FP = {m['fp']}: loyal customers flagged - wasted retention effort.", "bullet": True},
        {"text": f"TN = {m['tn']}: loyal customers correctly recognised.", "bullet": True},
        {"text": f"Recall {pct(m['recall'])}: the model finds {m['tp']} of the {churners} real churners.", "bullet": True, "bold": True, "color": NAVY},
        {"text": f"Precision {pct(m['precision'])}: {m['tp']} of the {flagged} flagged customers really left.", "bullet": True, "bold": True, "color": NAVY},
        {"text": f"Baseline: predicting 'stays' for everyone gives {pct(baseline)} accuracy but finds no churners - "
                 "this is why Accuracy alone is not enough.", "bullet": True, "color": GREY},
    ], size=16, space_after=9)


def slide_discussion(prs, cv_rows, selection, test_metrics, depth_rows, importance_rows):
    slide = new_content_slide(prs, "Discussion, Limitations and Conclusion", 11,
                              "Findings are taken directly from the generated result files.")
    findings = []
    if cv_rows and selection and test_metrics:
        best = selection["selected_model"]
        best_row = next(row for row in cv_rows if row["model"] == best)
        cv_f1, test_f1 = float(best_row["f1_mean"]), test_metrics["f1"]
        findings.append(f"{best} had the best mean CV F1 ({cv_f1:.3f}).")
        eligible = [r for r in cv_rows if r["model"] != best
                    and (selection.get("additional_models_eligible") or r.get("additional_model") != "True")]
        if eligible:
            runner_up = max(eligible, key=lambda r: float(r["f1_mean"]))
            gap = cv_f1 - float(runner_up["f1_mean"])
            if gap < float(best_row["f1_std"]):
                findings.append(f"Runner-up {runner_up['model']} is only {gap:.3f} behind - "
                                "within one standard deviation, practically a tie.")
        for row in cv_rows:
            if row.get("additional_model") == "True" and float(row["f1_mean"]) > cv_f1 \
                    and not selection.get("additional_models_eligible"):
                findings.append(f"The additional {row['model']} scored higher (CV F1 {float(row['f1_mean']):.3f}) "
                                "but was not eligible under the pre-set selection rule.")
        difference = test_f1 - cv_f1
        consistency = "consistent with" if abs(difference) < 0.03 else "different from"
        findings.append(f"Test F1 {test_f1:.3f} is {consistency} the CV estimate ({difference:+.3f}).")
        findings.append(f"Train vs validation F1 for {best}: {float(best_row['train_f1_mean']):.3f} vs {cv_f1:.3f}.")
    if depth_rows:
        best_depth = max(depth_rows, key=lambda r: float(r["validation_f1_mean"]))
        deepest = depth_rows[-1]
        findings.append(f"Decision Tree: best validation F1 at depth {best_depth['max_depth']}; at depth "
                        f"{deepest['max_depth']} train F1 {float(deepest['train_f1_mean']):.2f} vs validation "
                        f"{float(deepest['validation_f1_mean']):.2f} (overfitting).")
    if importance_rows:
        top = ", ".join(row["feature"] for row in importance_rows[:3])
        findings.append(f"Most influential features (permutation importance): {top}.")

    add_box(slide, 0.6, 1.45, 4.0, 5.35, fill=LIGHT, line=TEAL, shape=MSO_SHAPE.ROUNDED_RECTANGLE, anchor=MSO_ANCHOR.TOP,
            items=[{"text": "Discussion", "bold": True, "size": 18, "color": NAVY}]
            + ([{"text": text, "size": 12, "align": PP_ALIGN.LEFT, "bullet": True} for text in findings]
               if findings else [{"text": "PLACEHOLDER - run the experiment to fill in the findings.", "size": 13, "color": "9A6B00"}]))
    if not findings:
        placeholders_used.append("Discussion findings")
    add_box(slide, 4.75, 1.45, 4.0, 5.35, fill=LIGHT, line=ORANGE, shape=MSO_SHAPE.ROUNDED_RECTANGLE, anchor=MSO_ANCHOR.TOP, items=[
        {"text": "Limitations", "bold": True, "size": 18, "color": NAVY},
        *[{"text": text, "size": 12, "align": PP_ALIGN.LEFT, "bullet": True} for text in [
            "One dataset of about 10,000 customers from a single source and time period.",
            "Baseline hyperparameters only; no systematic tuning.",
            "Default 0.5 decision threshold; class imbalance not specifically treated.",
            "Feature importance shows association, not cause.",
            "Business costs of FP and FN were not quantified.",
        ]],
    ])
    add_box(slide, 8.9, 1.45, 3.85, 5.35, fill=LIGHT_TEAL, line=NAVY, shape=MSO_SHAPE.ROUNDED_RECTANGLE, anchor=MSO_ANCHOR.TOP, items=[
        {"text": "Conclusion & future work", "bold": True, "size": 18, "color": NAVY},
        *[{"text": text, "size": 12, "align": PP_ALIGN.LEFT, "bullet": True} for text in [
            "Machine learning can rank customers by churn risk much better than chance.",
            "F1, Recall and Precision - not Accuracy - should guide the choice.",
            "Next: tune hyperparameters with cross-validated grid search.",
            "Next: adjust the threshold or class weights to raise Recall.",
            "Next: try ensembles (Random Forest, Gradient Boosting) and cost-based evaluation.",
        ]],
    ])


def slide_thanks(prs):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    add_box(slide, 0, 0, 13.333, 7.5, fill=NAVY)
    add_box(slide, 10.2, 3.9, 4.4, 4.4, fill="13406B", shape=MSO_SHAPE.OVAL)
    add_text(slide, 0, 2.4, 13.333, 1.2, [{"text": "Thank you!", "size": 54, "bold": True, "color": WHITE}], align=PP_ALIGN.CENTER)
    add_text(slide, 0, 3.6, 13.333, 0.8, [{"text": "Questions?", "size": 30, "color": "9FE3DC"}], align=PP_ALIGN.CENTER)
    add_text(slide, 0, 5.0, 13.333, 0.6, [{"text": PRESENTER, "size": 20, "color": "C7D2E0"}], align=PP_ALIGN.CENTER)


def slide_appendix(prs):
    slide = new_content_slide(prs, "Appendix: Under- and Overfitting, Full Comparison", 13,
                              "Backup slide for questions about overfitting and the full CV comparison.")
    image_or_placeholder(slide, "decision_tree_depth_curve.png", 0.6, 1.45, 5.6, 5.3, "Decision Tree depth curve")
    image_or_placeholder(slide, "cv_model_comparison.png", 6.5, 1.45, 6.3, 5.3, "Cross-validation comparison chart")


def main():
    dataset_summary = load_json("dataset_summary.json")
    split_summary = load_json("split_summary.json")
    selection = load_json("model_selection.json")
    test_metrics = load_json("test_metrics.json")
    cv_rows = load_csv("cv_results.csv")
    depth_rows = load_csv("decision_tree_depth_curve.csv")
    importance_rows = load_csv("permutation_importance.csv")

    prs = Presentation()
    prs.core_properties.title = f"{TITLE}: {SUBTITLE}"
    prs.core_properties.author = PRESENTER
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)

    slide_title(prs)
    slide_introduction(prs)
    slide_objective(prs)
    slide_dataset(prs, dataset_summary)
    slide_preprocessing(prs, dataset_summary)
    slide_algorithms(prs, selection)
    slide_experiment(prs, split_summary, dataset_summary)
    slide_metrics(prs)
    slide_results(prs, cv_rows, selection, test_metrics)
    slide_confusion(prs, test_metrics)
    slide_discussion(prs, cv_rows, selection, test_metrics, depth_rows, importance_rows)
    slide_thanks(prs)
    slide_appendix(prs)

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    prs.save(OUTPUT_PATH)
    print(f"Saved {OUTPUT_PATH.relative_to(PROJECT_ROOT)} with {len(prs.slides)} slides.")
    if placeholders_used:
        print("WARNING - placeholders were used because these results are missing:")
        for item in placeholders_used:
            print("  -", item)
    else:
        print("All result slides contain real results from the results/ folder.")


if __name__ == "__main__":
    main()
