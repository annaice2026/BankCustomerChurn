"""
Build the PERSIAN (Farsi) version of the presentation from the real results.

Run from the project root AFTER `python src/eda.py` and `python src/train.py`:
    python presentation/build_presentation_fa.py

Output: presentation/Bank_Customer_Churn_Presentation_FA.pptx

Exploration decks (the presentation version of `train.py --model`):
    python presentation/build_presentation_fa.py --model svm
builds presentation/Bank_Customer_Churn_Presentation_FA_svm.pptx, whose
result slides (9-11) show the chosen model instead of the official one. Every
slide that shows it carries an amber "exploration" label, and the official
deck is not changed. Keys: logistic, tree, knn, svm, mlp.

Both decks end with a backup slide comparing all five models on the test
set. Its numbers come from `python src/train.py --model all`
(results/compare/), which this script runs automatically when the file is
missing or older than the official results.

This script reuses the drawing helpers of build_presentation.py and switches
them to right-to-left (RTL) mode. Slide layouts are mirrored, so text and
diagrams read from right to left. All numbers are read from results/, exactly
like the English deck. The charts are redrawn with Persian labels by
src/charts_fa.py (run automatically) and saved to results/figures_fa/. If they
cannot be created, the English charts from results/figures/ are used instead.

Font: Tahoma is used because it contains Persian letters and is available
on Windows and macOS. If you prefer another installed Persian font (for
example "B Nazanin" or "Vazirmatn"), change PERSIAN_FONT below.
"""

import argparse
import csv
import json
import sys

from pptx import Presentation
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches

import build_presentation as bp
from build_presentation import (
    AMBER_FILL, AMBER_LINE, BLUE, DARK, GREY, LIGHT, LIGHT_TEAL, NAVY, ORANGE, TEAL, WHITE,
    add_arrow, add_box, add_stat_card, add_table, add_text,
)

sys.path.insert(0, str(bp.PROJECT_ROOT / "src"))
import charts_fa  # noqa: E402  (needs the src/ folder on the import path)
import train  # noqa: E402

PERSIAN_FONT = "Tahoma"
OUTPUT_PATH = bp.PROJECT_ROOT / "presentation" / "Bank_Customer_Churn_Presentation_FA.pptx"

PRESENTER_FA = "آنا الهی"
TITLE_FA = "پیش‌بینی ریزش مشتریان بانک"
SUBTITLE_FA = "استفاده و مقایسهٔ الگوریتم‌های یادگیری ماشین"

MODEL_NAMES_FA = {
    "Logistic Regression": "رگرسیون لجستیک",
    "Decision Tree": "درخت تصمیم",
    "KNN": "KNN",
    "SVM": "SVM",
    "Neural Network (MLP)": "شبکهٔ عصبی (MLP)",
}

# Persian digits for numbers shown in Persian sentences and tables.
_DIGITS = str.maketrans("0123456789.,%", "۰۱۲۳۴۵۶۷۸۹٫٬٪")


def fa(text):
    """Convert Latin digits, decimal point, thousands separator and % to Persian."""
    return str(text).translate(_DIGITS)


def fa_num(value, digits=3):
    return "n/a" if value in (None, "") else fa(f"{float(value):.{digits}f}")


def fa_int(value):
    return fa(f"{int(value):,}")


def fa_pct(value, digits=1):
    return "n/a" if value in (None, "") else fa(f"{float(value) * 100:.{digits}f}%")


def image_or_placeholder(slide, filename, x, y, w, h, what):
    """Use the Persian chart if it exists, otherwise the English one."""
    persian_chart = charts_fa.FIGURES_FA_DIR / filename
    if persian_chart.exists():
        bp.add_image_fit(slide, persian_chart, x, y, w, h)
    else:
        bp.image_or_placeholder(slide, filename, x, y, w, h, what)


def add_explore_banner(slide, model_name):
    """Amber label on every slide of an exploration deck that shows the explored model."""
    add_box(slide, 0.6, 0.42, 4.6, 0.5, fill=AMBER_FILL, line=AMBER_LINE, shape=MSO_SHAPE.ROUNDED_RECTANGLE, items=[
        {"text": f"نسخهٔ کاوش: {model_fa(model_name)} - انتخاب رسمی نیست", "size": 12, "bold": True, "color": "9A6B00"}])


def model_fa(name):
    return MODEL_NAMES_FA.get(name, name)


def new_content_slide(prs, title, number, notes=""):
    """Content slide with a right-aligned title, mirrored accent line and footer."""
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    add_box(slide, 0, 0, 13.333, 0.12, fill=TEAL)
    add_text(slide, 0.6, 0.35, 12.1, 0.8, [{"text": title, "size": 28, "bold": True, "color": NAVY}])
    add_box(slide, 11.53, 1.1, 1.2, 0.06, fill=TEAL)
    add_text(slide, 3.7, 7.0, 9.0, 0.35, [f"{PRESENTER_FA}  |  {TITLE_FA}"], size=11, color=GREY)
    add_text(slide, 0.6, 7.0, 1.0, 0.35, [fa(number)], size=11, color=GREY, align=PP_ALIGN.LEFT)
    if notes:
        slide.notes_slide.notes_text_frame.text = notes
    return slide


# ---------------------------------------------------------------------------
# Slides
# ---------------------------------------------------------------------------
def slide_title(prs, explore_name=None, official_name=None):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    add_box(slide, 0, 0, 13.333, 7.5, fill=NAVY)
    add_box(slide, -1.5, -1.2, 5.2, 5.2, fill="13406B", shape=MSO_SHAPE.OVAL)
    add_box(slide, -1.1, 3.6, 3.6, 3.6, fill="0F6E73", shape=MSO_SHAPE.OVAL)
    add_box(slide, 12.4, 1.9, 0.12, 2.8, fill=TEAL)
    add_text(slide, 2.6, 1.75, 9.6, 1.2, [{"text": TITLE_FA, "size": 42, "bold": True, "color": WHITE}])
    add_text(slide, 2.6, 2.95, 9.6, 0.8, [{"text": SUBTITLE_FA, "size": 24, "color": "9FE3DC"}])
    add_text(slide, 2.6, 3.8, 9.6, 0.9, [
        {"text": "Bank Customer Churn Prediction Using and Comparing Machine-Learning Algorithms",
         "size": 14, "color": "C7D2E0", "rtl": False},
    ])
    add_text(slide, 2.6, 4.45, 9.6, 0.6, [{"text": "پروژهٔ درس یادگیری ماشین", "size": 18, "color": "C7D2E0"}])
    add_text(slide, 2.6, 5.3, 9.6, 0.7, [{"text": f"ارائه‌دهنده: {PRESENTER_FA} ({bp.PRESENTER})",
                                          "size": 24, "bold": True, "color": WHITE}])
    if explore_name:
        add_box(slide, 2.6, 6.2, 9.6, 0.75, fill=AMBER_FILL, line=AMBER_LINE, shape=MSO_SHAPE.ROUNDED_RECTANGLE, items=[
            {"text": f"نسخهٔ کاوش برای یادگیری: نتایج مدل {model_fa(explore_name)}. مدل رسمی پروژه "
                     f"{model_fa(official_name)} است که با اعتبارسنجی متقابل انتخاب شد.", "size": 14, "bold": True,
             "color": "9A6B00"}])
    slide.notes_slide.notes_text_frame.text = (
        "سلام، من آنا الهی هستم. موضوع پروژهٔ من پیش‌بینی مشتریانی است که احتمال دارد بانک را ترک کنند، "
        "و مقایسهٔ چند الگوریتم یادگیری ماشین برای این کار."
    )


def slide_introduction(prs):
    slide = new_content_slide(prs, "مقدمه و مسئلهٔ کسب‌وکار", 2,
                              "توضیح دهید ریزش مشتری چیست و چرا بانک می‌خواهد آن را زودتر پیش‌بینی کند.")
    add_text(slide, 6.1, 1.5, 6.6, 5.2, [
        {"text": "ریزش مشتری یعنی مشتری رابطهٔ خود را با بانک قطع می‌کند و از آن جدا می‌شود.", "bullet": True},
        {"text": "هر مشتری که می‌رود، درآمد آینده را هم با خود می‌برد. حفظ مشتری فعلی معمولاً "
                 "کم‌هزینه‌تر از جذب مشتری جدید است.", "bullet": True},
        {"text": "بانک‌ها از قبل دربارهٔ مشتریان خود داده دارند: ویژگی‌های جمعیت‌شناختی، محصولات، "
                 "موجودی حساب و میزان فعالیت.", "bullet": True},
        {"text": "پرسش این پروژه: آیا می‌توان با این داده‌ها از قبل پیش‌بینی کرد کدام مشتریان "
                 "احتمالاً بانک را ترک می‌کنند؟", "bullet": True, "bold": True, "color": NAVY},
    ], size=19, space_after=14)
    steps = [("۱  پیش‌بینی", "تخمین ریسک ریزش هر مشتری"),
             ("۲  هدف‌گیری", "تمرکز پیشنهادهای حفظ مشتری بر مشتریان پرریسک"),
             ("۳  حفظ", "حفظ درآمد و رابطه با مشتری")]
    for index, (head, text) in enumerate(steps):
        y = 1.6 + index * 1.75
        add_box(slide, 0.6, y, 4.9, 1.35, fill=LIGHT_TEAL if index != 1 else LIGHT, line=TEAL,
                shape=MSO_SHAPE.ROUNDED_RECTANGLE, items=[
                    {"text": head, "size": 19, "bold": True, "color": NAVY},
                    {"text": text, "size": 14},
                ])
        if index < 2:
            add_arrow(slide, 2.85, y + 1.38, 0.4, 0.34, direction="down", color=TEAL)


def slide_objective(prs):
    slide = new_content_slide(prs, "هدف پروژه و نوع مسئله", 3,
                              "طبقه‌بندی دودویی نظارت‌شده: برچسب Exited برای مشتریان گذشته مشخص است.")
    add_box(slide, 8.9, 1.6, 3.8, 1.8, fill=LIGHT, line=BLUE, shape=MSO_SHAPE.ROUNDED_RECTANGLE, items=[
        {"text": "ویژگی‌های مشتری", "bold": True, "size": 17, "color": NAVY},
        {"text": "امتیاز اعتباری، کشور، جنسیت، سن، سابقه، موجودی، محصولات، فعالیت، حقوق", "size": 12},
    ])
    add_arrow(slide, 7.85, 2.25, 0.9, 0.5, direction="left", color=TEAL)
    add_box(slide, 4.75, 1.6, 2.95, 1.8, fill=NAVY, shape=MSO_SHAPE.ROUNDED_RECTANGLE, items=[
        {"text": "طبقه‌بند یادگیری ماشین", "bold": True, "size": 17, "color": WHITE},
        {"text": "آموزش‌دیده با داده‌های مشتریان گذشته", "size": 12, "color": "C7D2E0"},
    ])
    add_arrow(slide, 3.7, 2.25, 0.9, 0.5, direction="left", color=TEAL)
    add_box(slide, 0.6, 1.6, 2.95, 1.8, fill=LIGHT_TEAL, line=TEAL, shape=MSO_SHAPE.ROUNDED_RECTANGLE, items=[
        {"text": "Exited?", "bold": True, "size": 20, "color": NAVY, "rtl": False},
        {"text": "۱ = بانک را ترک می‌کند", "size": 14, "color": ORANGE, "bold": True},
        {"text": "۰ = می‌ماند", "size": 14, "color": BLUE, "bold": True},
    ])
    add_text(slide, 0.6, 3.9, 12.1, 3.0, [
        {"text": "نوع مسئله: طبقه‌بندی دودویی نظارت‌شده (برچسب هر مشتری در داده‌های گذشته مشخص است).", "bullet": True},
        {"text": "ستون هدف: Exited؛ کلاس مثبت Exited = 1 است (مشتری بانک را ترک کرده است).", "bullet": True},
        {"text": "هدف: مقایسهٔ رگرسیون لجستیک، درخت تصمیم، KNN و SVM (و یک شبکهٔ عصبی به‌عنوان مدل اضافی) "
                 "با داده، پیش‌پردازش و ارزیابی یکسان.", "bullet": True},
        {"text": "انتخاب بهترین مدل با اعتبارسنجی متقابل و سپس تأیید یک‌بارهٔ آن روی دادهٔ آزمونِ دست‌نخورده.",
         "bullet": True},
    ], size=18, space_after=10)


def slide_dataset(prs, dataset_summary):
    slide = new_content_slide(prs, "معرفی مجموعه‌داده و متغیر هدف", 4,
                              "منبع: Kaggle - Churn Modelling / Bank Customer Churn Prediction.")
    if dataset_summary:
        target = dataset_summary["target"]
        cards = [
            (fa_int(dataset_summary["rows"]), "مشتری (سطر)"),
            (fa_int(dataset_summary["columns"]), "ستون"),
            (fa_pct(target["churn_rate"]), "نرخ ریزش (Exited = 1)"),
            (fa_int(dataset_summary["total_missing_values"]), "مقدار گمشده"),
        ]
        for index, (value, label) in enumerate(cards):
            add_stat_card(slide, 11.2 - index * 1.62, 1.45, 1.5, 1.15, value, label)
    else:
        bp.add_placeholder(slide, 6.3, 1.45, 6.4, 1.15, "Dataset size, churn rate and missing values")

    features = [
        ["توضیح", "ویژگی"],
        ["امتیاز اعتباری مشتری", "CreditScore"],
        ["کشور و جنسیت (دسته‌ای)", "Geography / Gender"],
        ["سن؛ تعداد سال‌های مشتری بودن", "Age / Tenure"],
        ["موجودی حساب", "Balance"],
        ["تعداد محصولات بانکی", "NumOfProducts"],
        ["کارت اعتباری دارد؛ عضو فعال است (۰/۱)", "HasCrCard / IsActiveMember"],
        ["حقوق سالانهٔ تخمینی", "EstimatedSalary"],
        ["۱ = بانک را ترک کرده، ۰ = مانده", "Exited (هدف)"],
    ]
    add_table(slide, features, 6.3, 2.85, 6.4, 3.9, col_widths=[3.6, 2.8], font_size=11)
    image_or_placeholder(slide, "eda_target_distribution.png", 0.5, 1.4, 5.4, 4.7, "Target distribution chart")
    if dataset_summary:
        schema = dataset_summary["schema_check"]
        note = ("ستون‌ها دقیقاً با ساختار رایج این مجموعه‌داده مطابقت دارند." if schema["matches_expected"]
                else f"تفاوت ساختار - ستون‌های غایب: {schema['missing_columns'] or '-'}؛ "
                     f"ستون‌های اضافه: {schema['extra_columns'] or '-'}")
        add_text(slide, 0.5, 6.2, 5.4, 0.7, [note], size=12, color=GREY)


def slide_preprocessing(prs, dataset_summary):
    slide = new_content_slide(prs, "کاوش داده‌ها و پیش‌پردازش", 5,
                              "همهٔ مراحل پیش‌پردازشی که از داده یاد می‌گیرند داخل Pipeline هستند و فقط روی دادهٔ آموزش برازش می‌شوند.")
    steps = [
        ("کاوش", "مقادیر گمشده، رکوردهای تکراری، توزیع‌ها و مقادیر نامعتبر"),
        ("حفظ داده‌های پرت", "سن‌ها و موجودی‌های بسیار بالا متعلق به مشتریان واقعی‌اند"),
        ("حذف شناسه‌ها", "RowNumber، CustomerId و Surname اطلاعات پیش‌بین ندارند"),
        ("کدگذاری One-Hot", "Geography و Gender به ستون‌های ۰/۱ تبدیل می‌شوند"),
        ("استانداردسازی", "مقیاس‌بندی ویژگی‌های عددی برای LR، KNN، SVM و MLP"),
        ("Pipeline", "فقط روی بخش آموزش برازش می‌شود؛ بدون نشت داده"),
    ]
    for index, (head, text) in enumerate(steps):
        y = 1.45 + index * 0.9
        add_box(slide, 12.1, y, 0.6, 0.72, fill=TEAL, shape=MSO_SHAPE.OVAL,
                items=[{"text": fa(index + 1), "bold": True, "color": WHITE, "size": 15}])
        add_text(slide, 6.3, y - 0.02, 5.65, 0.8, [
            {"text": head, "bold": True, "size": 16, "color": NAVY, "space_after": 0},
            {"text": text, "size": 13, "color": DARK},
        ])
    image_or_placeholder(slide, "eda_churn_rate_by_category.png", 0.4, 1.35, 5.8, 4.6, "Churn rate by category chart")
    if dataset_summary:
        outliers = dataset_summary.get("potential_outliers", {})
        outlier_text = "، ".join(f"{k}: {fa(v)}" for k, v in outliers.items() if v) or "ندارد"
        add_text(slide, 0.4, 6.05, 5.8, 0.9, [
            f"رکورد تکراری: {fa(dataset_summary['duplicate_rows'])}  |  مقدار گمشده: "
            f"{fa(dataset_summary['total_missing_values'])}",
            f"داده‌های پرتِ احتمالی (قاعدهٔ IQR، حذف نشدند): {outlier_text}",
        ], size=11, color=GREY, space_after=2)


def slide_algorithms(prs):
    slide = new_content_slide(prs, "الگوریتم‌های مقایسه‌شده", 6,
                              "همهٔ مدل‌ها مدل‌های پایهٔ scikit-learn با ابرپارامترهای معقول هستند.")
    cards = [
        ("رگرسیون لجستیک", "مجموع وزن‌دار ویژگی‌ها با تابع سیگموید به احتمال ریزش تبدیل می‌شود.",
         "ساده، سریع و تفسیرپذیر؛ مدل پایه"),
        ("درخت تصمیم", "مجموعه‌ای از پرسش‌های بله/خیر که از داده یاد گرفته می‌شود (حداکثر عمق ۵).",
         "توضیح آسان؛ نیازی به مقیاس‌بندی ندارد"),
        ("K-نزدیک‌ترین همسایه (KNN)", "برچسب اکثریتِ ۱۵ مشتریِ مشابه را پیش‌بینی می‌کند.",
         "الگوهای محلی را می‌گیرد؛ به مقیاس‌بندی نیاز دارد"),
        ("ماشین بردار پشتیبان (SVM)", "مرزی با بیشترین حاشیه پیدا می‌کند؛ هستهٔ RBF مرز منحنی را ممکن می‌کند.",
         "عملکرد خوب روی داده‌های جدولی با اندازهٔ متوسط"),
        ("شبکهٔ عصبی (MLP)", "دو لایهٔ پنهان (۳۲ و ۱۶ نورون) ترکیب‌های غیرخطی را یاد می‌گیرند.",
         "مدل اضافی - فقط برای مقایسه"),
    ]
    positions = [(8.85, 1.45), (4.7, 1.45), (0.55, 1.45), (6.75, 4.15), (2.6, 4.15)]
    for (name, text, why), (x, y) in zip(cards, positions):
        additional = name.startswith("شبکه")
        add_box(slide, x, y, 3.9, 2.45, fill=LIGHT if not additional else "FFF8EC",
                line=TEAL if not additional else AMBER_LINE, shape=MSO_SHAPE.ROUNDED_RECTANGLE,
                anchor=MSO_ANCHOR.TOP, items=[
                    {"text": name, "bold": True, "size": 16, "color": NAVY},
                    {"text": text, "size": 12},
                    {"text": why, "size": 11, "italic": True, "color": TEAL if not additional else "9A6B00"},
                ])
    add_text(slide, 0.6, 6.62, 12.1, 0.38, [
        "در درس تدریس شده‌اند اما استفاده نشدند: رگرسیون خطی (رگرسیون) و K-Means / K-Medoids (خوشه‌بندی)."
    ], size=12, color=GREY)


def slide_experiment(prs, split_summary):
    slide = new_content_slide(prs, "طراحی آزمایش", 7,
                              "دادهٔ آزمون هرگز برای انتخاب مدل استفاده نمی‌شود. همهٔ مدل‌ها بخش‌های یکسانی می‌بینند.")
    total = (split_summary["train_rows"] + split_summary["test_rows"]) if split_summary else None
    add_box(slide, 6.3, 1.45, 6.4, 0.65, fill=NAVY, shape=MSO_SHAPE.ROUNDED_RECTANGLE, items=[
        {"text": f"مجموعه‌دادهٔ پاک‌شده ({fa_int(total)} سطر)" if total else "مجموعه‌دادهٔ پاک‌شده",
         "bold": True, "color": WHITE, "size": 15}])
    add_arrow(slide, 10.1, 2.15, 0.35, 0.35, direction="down", color=TEAL)
    add_arrow(slide, 6.85, 2.15, 0.35, 0.35, direction="down", color=ORANGE)
    train_label = (f"مجموعهٔ آموزش ۸۰٪ ({fa_int(split_summary['train_rows'])})" if split_summary
                   else "مجموعهٔ آموزش ۸۰٪")
    test_label = f"آزمون ۲۰٪ ({fa_int(split_summary['test_rows'])})" if split_summary else "آزمون ۲۰٪"
    add_box(slide, 7.85, 2.55, 4.85, 0.65, fill=BLUE, shape=MSO_SHAPE.ROUNDED_RECTANGLE,
            items=[{"text": train_label, "bold": True, "color": WHITE, "size": 14}])
    add_box(slide, 6.3, 2.55, 1.45, 0.65, fill=ORANGE, shape=MSO_SHAPE.ROUNDED_RECTANGLE,
            items=[{"text": test_label, "bold": True, "color": WHITE, "size": 10}])
    add_text(slide, 6.15, 3.25, 1.75, 0.6, ["تا ارزیابی نهایی قفل است"], size=10, color=GREY, align=PP_ALIGN.CENTER)

    add_text(slide, 7.85, 3.3, 4.85, 0.4, [{"text": "اعتبارسنجی متقابل لایه‌ای ۵ بخشی", "bold": True,
                                            "size": 14, "color": NAVY}])
    for fold in range(5):
        y = 3.75 + fold * 0.5
        add_text(slide, 11.9, y, 0.8, 0.4, [f"بخش {fa(fold + 1)}"], size=11, color=GREY, anchor=MSO_ANCHOR.MIDDLE)
        for part in range(5):
            is_validation = part == fold
            add_box(slide, 11.05 - part * 0.8, y, 0.74, 0.4, fill=ORANGE if is_validation else "9ECAE1",
                    items=[{"text": "اعتبار" if is_validation else "آموزش", "size": 9,
                            "color": WHITE if is_validation else NAVY}])
    add_text(slide, 6.3, 6.3, 6.4, 0.5, ["هر بخش یک بار برای اعتبارسنجی استفاده می‌شود؛ امتیاز نهایی میانگین ۵ بخش است."],
             size=11, color=GREY)

    churn_note = (f"به لطف stratify=y نرخ ریزش در آموزش {fa_pct(split_summary['train_churn_rate'])} "
                  f"و در آزمون {fa_pct(split_summary['test_churn_rate'])} است."
                  if split_summary else "لایه‌بندی، نرخ ریزش را در هر دو بخش یکسان نگه می‌دارد.")
    add_text(slide, 0.5, 1.45, 5.5, 5.4, [
        {"text": "تقسیم ۸۰/۲۰ آموزش-آزمون با stratify=y و random_state=42 (تکرارپذیر).", "bullet": True},
        {"text": churn_note, "bullet": True},
        {"text": "اعتبارسنجی متقابل لایه‌ای ۵ بخشی روی دادهٔ آموزش؛ همهٔ مدل‌ها از بخش‌های یکسان استفاده می‌کنند.",
         "bullet": True},
        {"text": "کدگذاری و مقیاس‌بندی داخل Pipeline هستند و در هر بخش فقط روی دادهٔ آموزش برازش می‌شوند؛ "
                 "هیچ اطلاعاتی از بخش اعتبارسنجی نشت نمی‌کند.", "bullet": True},
        {"text": "انتخاب مدل: بیشترین میانگین F1 در اعتبارسنجی متقابل (ROC-AUC در حالت تساوی).",
         "bullet": True, "bold": True},
        {"text": "مدل انتخاب‌شده روی کل دادهٔ آموزش دوباره آموزش می‌بیند و فقط یک بار روی دادهٔ آزمون سنجیده می‌شود.",
         "bullet": True},
    ], size=15, space_after=9)


def slide_metrics(prs):
    slide = new_content_slide(prs, "معیارهای ارزیابی", 8,
                              "کلاس مثبت Exited = 1 است. چون بیشتر مشتریان می‌مانند، Accuracy به‌تنهایی گمراه‌کننده است.")
    # Same orientation as the confusion-matrix chart: rows = actual, columns = predicted (0 then 1).
    add_text(slide, 7.0, 1.4, 4.6, 0.4, [{"text": "پیش‌بینی مدل", "bold": True, "size": 14, "color": GREY}],
             align=PP_ALIGN.CENTER)
    add_text(slide, 7.0, 1.75, 2.3, 0.4, ["می‌ماند (۰)"], size=12, color=GREY, align=PP_ALIGN.CENTER)
    add_text(slide, 9.3, 1.75, 2.3, 0.4, ["می‌رود (۱)"], size=12, color=GREY, align=PP_ALIGN.CENTER)
    add_text(slide, 11.65, 2.2, 1.2, 1.6, ["در واقع می‌ماند (۰)"], size=12, color=GREY, anchor=MSO_ANCHOR.MIDDLE)
    add_text(slide, 11.65, 3.85, 1.2, 1.6, ["در واقع می‌رود (۱)"], size=12, color=GREY, anchor=MSO_ANCHOR.MIDDLE)
    cells = [
        (7.0, 2.2, "TN", "منفی درست", "مشتری وفادار درست تشخیص داده شد", "DCEBF7"),
        (9.3, 2.2, "FP", "مثبت کاذب", "هشدار اشتباه: پیشنهاد حفظ هدر رفت", "FBE3DC"),
        (7.0, 3.85, "FN", "منفی کاذب", "مشتری در حال ریزش از دست رفت", "FBE3DC"),
        (9.3, 3.85, "TP", "مثبت درست", "مشتری در حال ریزش به‌موقع شناسایی شد", "DCEBF7"),
    ]
    for x, y, short, name, meaning, fill in cells:
        add_box(slide, x, y, 2.2, 1.55, fill=fill, line="C9CED6", items=[
            {"text": short, "bold": True, "size": 22, "color": NAVY, "rtl": False},
            {"text": name, "bold": True, "size": 12},
            {"text": meaning, "size": 10, "color": GREY},
        ])
    add_text(slide, 6.8, 5.6, 6.0, 1.3, [
        {"text": "بده‌بستان: افزایش Recall مشتریان در حال ریزش بیشتری را پیدا می‌کند اما معمولاً هشدار اشتباه بیشتری "
                 "هم دارد (Precision کمتر). بانک باید هزینهٔ مشتریان از دست رفته را با هزینهٔ پیشنهادهای هدررفته بسنجد.",
         "size": 12, "color": NAVY},
    ])
    formula = {"bold": True, "color": NAVY, "space_after": 0, "rtl": False}
    add_text(slide, 0.5, 1.45, 5.9, 5.4, [
        {**formula, "text": "Accuracy = (TP + TN) / (TP + TN + FP + FN)", "size": 15},
        {"text": "سهم همهٔ پیش‌بینی‌های درست.", "size": 13},
        {**formula, "text": "Precision = TP / (TP + FP)"},
        {"text": "از مشتریانی که مدل علامت زد، چند نفر واقعاً رفتند؟", "size": 13},
        {**formula, "text": "Recall = TP / (TP + FN)"},
        {"text": "از مشتریانی که واقعاً رفتند، چند نفر را پیدا کردیم؟", "size": 13},
        {**formula, "text": "F1 = 2 × Precision × Recall / (Precision + Recall)", "size": 14},
        {"text": "توازن Precision و Recall - معیار انتخاب مدل در این پروژه.", "size": 13},
        {**formula, "text": "ROC-AUC"},
        {"text": "توانایی مدل در رتبه‌بندی مشتریان در حال ریزش بالاتر از بقیه در همهٔ آستانه‌ها "
                 "(۰٫۵ = تصادفی، ۱ = کامل).", "size": 13},
    ], size=16, space_after=9)


def slide_results(prs, cv_rows, selection, test_metrics, explore_name=None):
    slide = new_content_slide(prs, "نتایج مقایسهٔ مدل‌ها", 9,
                              "امتیازهای اعتبارسنجی متقابل روی دادهٔ آموزش (میانگین ± انحراف معیار در ۵ بخش).")
    if explore_name:
        add_explore_banner(slide, explore_name)
    keys = ["accuracy", "precision", "recall", "f1", "roc_auc"]
    if not cv_rows:
        bp.add_placeholder(slide, 0.6, 1.5, 12.1, 4.0, "Cross-validation comparison table (results/cv_results.csv)")
    else:
        best = selection["selected_model"] if selection else None
        header = ["ROC-AUC", "F1", "Recall", "Precision", "Accuracy", "مدل"]
        data, highlight = [header], None
        for index, row in enumerate(cv_rows, start=1):
            name = model_fa(row["model"]) + (" (اضافی)" if row.get("additional_model") == "True" else "")
            values = [f"{fa_num(row[k + '_mean'])} ± {fa_num(row[k + '_std'])}" for k in reversed(keys)]
            data.append(values + [name])
            if row["model"] == (explore_name or best):
                highlight = index
        add_table(slide, data, 0.6, 1.45, 12.1, 0.5 * len(data), col_widths=[1.8, 1.8, 1.8, 1.8, 1.8, 3.1],
                  font_size=12, highlight_row=highlight)
        if explore_name:
            add_text(slide, 0.6, 1.6 + 0.5 * len(data), 12.1, 0.5, [
                {"text": f"مدل بررسی‌شده در این نسخه: {model_fa(explore_name)}. انتخاب رسمی: {model_fa(best)} "
                         "(بیشترین میانگین F1 در اعتبارسنجی متقابل)", "bold": True, "color": "9A6B00", "size": 15}])
        elif best:
            suffix = ")" if selection.get("additional_models_eligible") else " در میان ۴ الگوریتم اصلی)"
            add_text(slide, 0.6, 1.6 + 0.5 * len(data), 12.1, 0.5, [
                {"text": f"مدل انتخاب‌شده: {model_fa(best)} (بیشترین میانگین F1{suffix}",
                 "bold": True, "color": TEAL, "size": 16}])
    if test_metrics:
        labels = [("accuracy", "Accuracy"), ("precision", "Precision"), ("recall", "Recall"),
                  ("f1", "F1"), ("roc_auc", "ROC-AUC")]
        add_text(slide, 0.6, 5.0, 12.1, 0.4, [{
            "text": f"{model_fa(test_metrics['model'])} روی دادهٔ آزمونِ دست‌نخورده "
                    f"({fa_int(test_metrics['n_samples'])} مشتری):", "bold": True, "size": 14, "color": NAVY}])
        for index, (key, label) in enumerate(labels):
            add_stat_card(slide, 10.45 - index * 2.45, 5.45, 2.25, 1.3, fa_num(test_metrics[key]), label)
    else:
        bp.add_placeholder(slide, 0.6, 5.0, 12.1, 1.75, "Test-set metrics of the selected model (results/test_metrics.json)")


def slide_confusion(prs, test_metrics, explore_name=None, chart_path=None):
    slide = new_content_slide(prs, "ماتریس درهم‌ریختگی و تفسیر آن", 10,
                              "سطرها = آنچه واقعاً اتفاق افتاد، ستون‌ها = پیش‌بینی مدل.")
    if explore_name:
        add_explore_banner(slide, explore_name)
    if chart_path and chart_path.exists():
        bp.add_image_fit(slide, chart_path, 0.5, 1.4, 5.8, 5.4)
    else:
        image_or_placeholder(slide, "test_confusion_matrix.png", 0.5, 1.4, 5.8, 5.4,
                             "Confusion matrix of the selected model")
    if not test_metrics:
        bp.add_placeholder(slide, 6.6, 1.5, 6.1, 5.0, "Interpretation of TP, FP, TN, FN from the real test predictions")
        return
    m = test_metrics
    churners, flagged = m["tp"] + m["fn"], m["tp"] + m["fp"]
    baseline = (m["tn"] + m["fp"]) / m["n_samples"]
    add_text(slide, 6.6, 1.45, 6.1, 5.4, [
        {"text": f"TP = {fa(m['tp'])}: مشتریان در حال ریزش که درست شناسایی شدند.", "bullet": True},
        {"text": f"FN = {fa(m['fn'])}: مشتریان در حال ریزش که مدل از دست داد - پرهزینه‌ترین خطا برای حفظ مشتری.",
         "bullet": True},
        {"text": f"FP = {fa(m['fp'])}: مشتریان وفاداری که اشتباهاً علامت خوردند - هدررفت هزینهٔ حفظ مشتری.",
         "bullet": True},
        {"text": f"TN = {fa(m['tn'])}: مشتریان وفاداری که درست تشخیص داده شدند.", "bullet": True},
        {"text": f"Recall برابر {fa_pct(m['recall'])}: مدل {fa(m['tp'])} نفر از {fa(churners)} مشتریِ واقعاً رفته را پیدا می‌کند.",
         "bullet": True, "bold": True, "color": NAVY},
        {"text": f"Precision برابر {fa_pct(m['precision'])}: از {fa(flagged)} مشتریِ علامت‌خورده، {fa(m['tp'])} نفر واقعاً رفتند.",
         "bullet": True, "bold": True, "color": NAVY},
        {"text": f"مبنا: اگر برای همه «می‌ماند» پیش‌بینی کنیم، Accuracy برابر {fa_pct(baseline)} می‌شود اما هیچ "
                 "مشتری در حال ریزشی پیدا نمی‌شود؛ به همین دلیل Accuracy به‌تنهایی کافی نیست.",
         "bullet": True, "color": GREY},
    ], size=14, space_after=8)


def slide_discussion(prs, cv_rows, selection, test_metrics, depth_rows, importance_rows, explore_name=None):
    slide = new_content_slide(prs, "بحث، محدودیت‌ها و نتیجه‌گیری", 11,
                              "یافته‌ها مستقیماً از فایل‌های نتایج تولیدشده خوانده شده‌اند.")
    findings = []
    if explore_name:
        add_explore_banner(slide, explore_name)
    if explore_name and cv_rows and selection and test_metrics:
        row = next(r for r in cv_rows if r["model"] == explore_name)
        cv_f1, test_f1 = float(row["f1_mean"]), test_metrics["f1"]
        findings.append(f"این نسخه {model_fa(explore_name)} را بررسی می‌کند؛ مدل رسمی "
                        f"{model_fa(selection['selected_model'])} است که با اعتبارسنجی متقابل انتخاب شد.")
        findings.append(f"{model_fa(explore_name)}: F1 اعتبارسنجی متقابل {fa_num(cv_f1)} و F1 آزمون "
                        f"{fa_num(test_f1)} (اختلاف {fa_num(abs(test_f1 - cv_f1))}).")
        findings.append(f"روی دادهٔ آزمون: Recall برابر {fa_num(test_metrics['recall'])} و Precision برابر "
                        f"{fa_num(test_metrics['precision'])}.")
    elif cv_rows and selection and test_metrics:
        best = selection["selected_model"]
        best_row = next(row for row in cv_rows if row["model"] == best)
        cv_f1, test_f1 = float(best_row["f1_mean"]), test_metrics["f1"]
        findings.append(f"{model_fa(best)} بهترین میانگین F1 را در اعتبارسنجی متقابل داشت ({fa_num(cv_f1)}).")
        eligible = [r for r in cv_rows if r["model"] != best
                    and (selection.get("additional_models_eligible") or r.get("additional_model") != "True")]
        if eligible:
            runner_up = max(eligible, key=lambda r: float(r["f1_mean"]))
            gap = cv_f1 - float(runner_up["f1_mean"])
            if gap < float(best_row["f1_std"]):
                findings.append(f"رتبهٔ دوم، {model_fa(runner_up['model'])}، فقط {fa_num(gap)} عقب‌تر است؛ "
                                "کمتر از یک انحراف معیار، یعنی عملاً مساوی.")
        for row in cv_rows:
            if row.get("additional_model") == "True" and float(row["f1_mean"]) > cv_f1 \
                    and not selection.get("additional_models_eligible"):
                findings.append(f"مدل اضافی {model_fa(row['model'])} امتیاز بالاتری گرفت (F1 برابر "
                                f"{fa_num(row['f1_mean'])}) اما طبق قاعدهٔ ازپیش‌تعیین‌شده قابل انتخاب نبود.")
        difference = abs(test_f1 - cv_f1)
        consistency = "سازگار است" if difference < 0.03 else "تفاوت دارد"
        findings.append(f"F1 آزمون ({fa_num(test_f1)}) با برآورد اعتبارسنجی متقابل {consistency} "
                        f"(اختلاف {fa_num(difference)}).")
    if depth_rows:
        best_depth = max(depth_rows, key=lambda r: float(r["validation_f1_mean"]))
        deepest = depth_rows[-1]
        findings.append(f"درخت تصمیم: بهترین F1 اعتبارسنجی در عمق {fa(best_depth['max_depth'])}؛ در عمق "
                        f"{fa(deepest['max_depth'])}، F1 آموزش {fa_num(deepest['train_f1_mean'], 2)} و "
                        f"اعتبارسنجی {fa_num(deepest['validation_f1_mean'], 2)} است (بیش‌برازش).")
    if importance_rows:
        top = "، ".join(row["feature"] for row in importance_rows[:3])
        findings.append(f"مهم‌ترین ویژگی‌ها (اهمیت جایگشتی): {top}.")

    bullet = {"size": 11, "bullet": True, "align": PP_ALIGN.RIGHT}
    add_box(slide, 8.7, 1.45, 4.05, 5.35, fill=LIGHT, line=TEAL, shape=MSO_SHAPE.ROUNDED_RECTANGLE,
            anchor=MSO_ANCHOR.TOP, items=[{"text": "بحث", "bold": True, "size": 17, "color": NAVY}]
            + ([{**bullet, "text": text} for text in findings] if findings else
               [{"text": "PLACEHOLDER - run the experiment to fill in the findings.", "size": 12, "color": "9A6B00"}]))
    add_box(slide, 4.6, 1.45, 3.95, 5.35, fill=LIGHT, line=ORANGE, shape=MSO_SHAPE.ROUNDED_RECTANGLE,
            anchor=MSO_ANCHOR.TOP, items=[
                {"text": "محدودیت‌ها", "bold": True, "size": 17, "color": NAVY},
                *[{**bullet, "size": 12, "text": text} for text in [
                    "فقط یک مجموعه‌داده با حدود ۱۰٬۰۰۰ مشتری از یک منبع و یک بازهٔ زمانی.",
                    "فقط ابرپارامترهای پایه؛ بدون تنظیم سیستماتیک.",
                    "آستانهٔ تصمیم پیش‌فرض ۰٫۵؛ عدم توازن کلاس‌ها به‌طور خاص مدیریت نشد.",
                    "اهمیت ویژگی‌ها همبستگی را نشان می‌دهد، نه علیت را.",
                    "هزینهٔ واقعی FP و FN برای کسب‌وکار اندازه‌گیری نشد.",
                ]],
            ])
    add_box(slide, 0.55, 1.45, 3.9, 5.35, fill=LIGHT_TEAL, line=NAVY, shape=MSO_SHAPE.ROUNDED_RECTANGLE,
            anchor=MSO_ANCHOR.TOP, items=[
                {"text": "نتیجه‌گیری و کارهای آینده", "bold": True, "size": 17, "color": NAVY},
                *[{**bullet, "size": 12, "text": text} for text in [
                    "یادگیری ماشین می‌تواند مشتریان را بسیار بهتر از حالت تصادفی بر اساس ریسک ریزش رتبه‌بندی کند.",
                    "انتخاب مدل باید بر اساس F1، Recall و Precision باشد، نه Accuracy.",
                    "گام بعد: تنظیم ابرپارامترها با جست‌وجوی شبکه‌ای و اعتبارسنجی متقابل.",
                    "گام بعد: تغییر آستانه یا وزن کلاس‌ها برای افزایش Recall.",
                    "گام بعد: آزمودن روش‌های گروهی (Random Forest و Gradient Boosting) و ارزیابی مبتنی بر هزینه.",
                ]],
            ])


def slide_thanks(prs):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    add_box(slide, 0, 0, 13.333, 7.5, fill=NAVY)
    add_box(slide, -1.3, 3.9, 4.4, 4.4, fill="13406B", shape=MSO_SHAPE.OVAL)
    add_text(slide, 0, 2.3, 13.333, 1.3, [{"text": "سپاس از توجه شما", "size": 50, "bold": True, "color": WHITE}],
             align=PP_ALIGN.CENTER)
    add_text(slide, 0, 3.65, 13.333, 0.8, [{"text": "پرسش و پاسخ", "size": 28, "color": "9FE3DC"}], align=PP_ALIGN.CENTER)
    add_text(slide, 0, 5.0, 13.333, 0.6, [{"text": f"{PRESENTER_FA} ({bp.PRESENTER})", "size": 20, "color": "C7D2E0"}],
             align=PP_ALIGN.CENTER)


def slide_appendix(prs):
    slide = new_content_slide(prs, "پیوست: کم‌برازش و بیش‌برازش، مقایسهٔ کامل مدل‌ها", 13,
                              "اسلاید پشتیبان برای پرسش‌های مربوط به بیش‌برازش و مقایسهٔ کامل اعتبارسنجی متقابل.")
    image_or_placeholder(slide, "decision_tree_depth_curve.png", 7.1, 1.45, 5.6, 5.3, "Decision Tree depth curve")
    image_or_placeholder(slide, "cv_model_comparison.png", 0.5, 1.45, 6.3, 5.3, "Cross-validation comparison chart")


def slide_all_models(prs, compare_rows, selection, number):
    """Backup slide: every model's CV F1 and test-set scores (from train.py --model all)."""
    slide = new_content_slide(prs, "پیوست: همهٔ مدل‌ها روی دادهٔ آزمون (برای یادگیری)", number,
                              "این جدول فقط برای یادگیری است. مدل رسمی با اعتبارسنجی متقابل انتخاب شد، نه با دادهٔ آزمون.")
    if not compare_rows:
        bp.add_placeholder(slide, 0.6, 1.5, 12.1, 4.0, "All-models comparison (python src/train.py --model all)")
        return
    official = selection["selected_model"] if selection else None
    header = ["ROC-AUC آزمون", "F1 آزمون", "Recall آزمون", "Precision آزمون", "Accuracy آزمون",
              "F1 اعتبارسنجی", "مدل"]
    keys = ["test_roc_auc", "test_f1", "test_recall", "test_precision", "test_accuracy", "cv_f1"]
    data, highlight = [header], None
    for index, row in enumerate(compare_rows, start=1):
        data.append([fa_num(row[k]) for k in keys] + [model_fa(row["model"])])
        if row["model"] == official:
            highlight = index
    add_table(slide, data, 0.6, 1.45, 12.1, 0.5 * len(data),
              col_widths=[1.55, 1.45, 1.55, 1.7, 1.7, 1.55, 2.6], font_size=12, highlight_row=highlight)
    best_cv = max(compare_rows, key=lambda r: float(r["cv_f1"]))
    best_test = max(compare_rows, key=lambda r: float(r["test_f1"]))
    lines = [
        {"text": f"بیشترین F1 اعتبارسنجی: {model_fa(best_cv['model'])} ({fa_num(best_cv['cv_f1'])})؛ "
                 f"بیشترین F1 آزمون: {model_fa(best_test['model'])} ({fa_num(best_test['test_f1'])}).", "bullet": True},
    ]
    if best_cv["model"] != best_test["model"]:
        lines.append({"text": "ترتیب مدل‌ها روی دادهٔ آزمون با اعتبارسنجی متقابل فرق دارد: روی یک مجموعهٔ ۲٬۰۰۰ نفری، "
                              "تفاوت‌های کوچک ممکن است به‌طور تصادفی جابه‌جا شوند.", "bullet": True})
    lines.append({"text": f"به همین دلیل مدل رسمی ({model_fa(official)}) فقط با اعتبارسنجی متقابل انتخاب شد و "
                          "دادهٔ آزمون فقط یک بار برای تأیید آن به کار رفت.", "bullet": True, "bold": True,
                  "color": NAVY})
    lines.append({"text": "ساخت دوبارهٔ این جدول:", "size": 12, "color": GREY, "space_after": 0})
    lines.append({"text": "python src/train.py --model all", "size": 12, "color": GREY, "rtl": False})
    add_text(slide, 0.6, 1.65 + 0.5 * len(data), 12.1, 2.4, lines, size=14, space_after=6)


def ensure_model_comparison():
    """Return the rows of results/compare/all_models.csv, creating or refreshing it if needed."""
    path = train.COMPARE_DIR / "all_models.csv"
    official = bp.RESULTS_DIR / "test_metrics.json"
    if not path.exists() or (official.exists() and official.stat().st_mtime > path.stat().st_mtime):
        print("Creating the all-models comparison (same as: python src/train.py --model all) ...")
        train.run_model_comparison(list(train.MODEL_KEYS))
    with open(path, newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Build the Persian (Farsi) presentation.")
    parser.add_argument(
        "--model", choices=list(train.MODEL_KEYS),
        help="Build a separate EXPLORATION deck whose result slides show this model "
             "(logistic, tree, knn, svm or mlp). The official Persian deck is not changed.",
    )
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    # Switch the shared helpers to right-to-left Persian mode.
    bp.RTL = True
    bp.FONT = PERSIAN_FONT
    bp.FONT_CS = PERSIAN_FONT
    bp.LANG = "fa-IR"

    try:
        charts_fa.main()
    except Exception as error:  # e.g. the dataset CSV or a result file is missing
        print(f"WARNING - Persian charts could not be created ({error}); using the English charts.")

    dataset_summary = bp.load_json("dataset_summary.json")
    split_summary = bp.load_json("split_summary.json")
    selection = bp.load_json("model_selection.json")
    test_metrics = bp.load_json("test_metrics.json")
    cv_rows = bp.load_csv("cv_results.csv")
    depth_rows = bp.load_csv("decision_tree_depth_curve.csv")
    importance_rows = bp.load_csv("permutation_importance.csv")

    try:
        compare_rows = ensure_model_comparison()
    except Exception as error:  # e.g. the dataset CSV is missing
        print(f"WARNING - the all-models comparison could not be created ({error}).")
        compare_rows = None

    official_name = selection["selected_model"] if selection else None
    explore_name, confusion_chart, output_path = None, None, OUTPUT_PATH
    if args.model:
        explore_name = train.MODEL_KEYS[args.model]
        if explore_name == official_name:
            print(f"'{args.model}' is the officially selected model, so the official deck is built.")
            explore_name = None
        else:
            folder = train.COMPARE_DIR / args.model
            if not (folder / "metrics.json").exists():
                train.run_model_comparison([args.model])
            explored = json.loads((folder / "metrics.json").read_text(encoding="utf-8"))
            test_metrics = {"model": explore_name, **explored["test"]}
            with open(folder / "permutation_importance.csv", newline="", encoding="utf-8") as file:
                importance_rows = list(csv.DictReader(file))
            confusion_chart = folder / "figures_fa" / "test_confusion_matrix.png"
            confusion_chart.parent.mkdir(parents=True, exist_ok=True)
            charts_fa.plot_confusion_matrix_fa(test_metrics, confusion_chart)
            output_path = OUTPUT_PATH.with_name(f"{OUTPUT_PATH.stem}_{args.model}.pptx")

    prs = Presentation()
    prs.core_properties.title = TITLE_FA
    prs.core_properties.author = bp.PRESENTER
    prs.core_properties.language = "fa-IR"
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)

    slide_title(prs, explore_name, official_name)
    slide_introduction(prs)
    slide_objective(prs)
    slide_dataset(prs, dataset_summary)
    slide_preprocessing(prs, dataset_summary)
    slide_algorithms(prs)
    slide_experiment(prs, split_summary)
    slide_metrics(prs)
    slide_results(prs, cv_rows, selection, test_metrics, explore_name)
    slide_confusion(prs, test_metrics, explore_name, confusion_chart)
    slide_discussion(prs, cv_rows, selection, test_metrics, depth_rows, importance_rows, explore_name)
    slide_thanks(prs)
    slide_appendix(prs)
    slide_all_models(prs, compare_rows, selection, 14)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    prs.save(output_path)
    print(f"Saved {output_path.relative_to(bp.PROJECT_ROOT)} with {len(prs.slides)} slides.")
    if explore_name:
        print(f"This is an EXPLORATION deck for {explore_name}; the official deck {OUTPUT_PATH.name} was not changed.")
    if bp.placeholders_used:
        print("WARNING - placeholders were used because these results are missing:")
        for item in bp.placeholders_used:
            print("  -", item)
    else:
        print("All result slides contain real results from the results/ folder.")


if __name__ == "__main__":
    main()
