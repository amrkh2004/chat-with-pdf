"""
ingest.py
قراءة ملفات PDF واستخراج النص منها وتنضيفه.
المخرج: قائمة من الصفحات، كل صفحة فيها رقم الصفحة والنص بتاعها.
"""

import re
import unicodedata
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import pymupdf


@dataclass
class Page:
    """صفحة واحدة من الـ PDF بعد الاستخراج."""
    number: int   # رقم الصفحة (بيبدأ من 1)
    text: str     # النص المستخرج


# ---------------------------------------------------------------
# 1) استخراج النص الخام
# ---------------------------------------------------------------
def _is_rtl_char(ch: str) -> bool:
    code = ord(ch)
    return (
        0x0600 <= code <= 0x06FF
        or 0x0750 <= code <= 0x077F
        or 0xFB50 <= code <= 0xFDFF
        or 0xFE70 <= code <= 0xFEFF
    )


def _reconstruct_line(line: dict) -> str:
    """يعيد ترتيب حروف السطر حسب الإحداثيات البصرية لتفادي مسافات العربي المبعثرة."""
    chars: list[tuple[float, float, str]] = []
    for span in line.get("spans", []):
        for ch in span.get("chars", []):
            x0, _, x1, _ = ch["bbox"]
            chars.append((x0, x1, ch["c"]))

    if not chars:
        return "".join(span.get("text", "") for span in line.get("spans", []))

    if not any(_is_rtl_char(c) for _, _, c in chars):
        chars.sort(key=lambda item: item[0])
        return "".join(c for _, _, c in chars)

    # في السطر العربي: نرتّب من اليمين لليسار، ونعكس المقاطع الإنجليزية/الرقمية لتعود من اليسار لليمين
    chars.sort(key=lambda item: -item[1])
    out: list[str] = []
    ltr_buf: list[str] = []
    for _, _, c in chars:
        if c.isascii() and (c.isalnum() or c in "%.,+-/"):
            ltr_buf.append(c)
        else:
            if ltr_buf:
                out.extend(reversed(ltr_buf))
                ltr_buf.clear()
            out.append(c)
    if ltr_buf:
        out.extend(reversed(ltr_buf))

    text = "".join(out)
    return re.sub(r"\)([A-Za-z0-9%][A-Za-z0-9%.,+\-/ ]*)\(", r"(\1)", text)


def _join_row_segments(segments: list[tuple[tuple[float, float, float, float], str]]) -> str:
    """يدمج أجزاء السطر الواحد الواقعة على نفس المستوى الأفقي."""
    if len(segments) == 1:
        return segments[0][1]

    row_has_rtl = any(_is_rtl_char(c) for _, txt in segments for c in txt)
    segments = sorted(
        segments,
        key=lambda seg: -seg[0][2] if row_has_rtl else seg[0][0],
    )

    merged = segments[0][1]
    prev_bbox = segments[0][0]
    for bbox, text in segments[1:]:
        if not text:
            continue
        if not merged:
            merged = text
            prev_bbox = bbox
            continue

        gap = (prev_bbox[0] - bbox[2]) if row_has_rtl else (bbox[0] - prev_bbox[2])
        has_edge_space = merged[-1].isspace() or text[0].isspace()
        # دمج الكلمة المقطوعة بين جزأين متلاصقين (مثل "ال" + "صراع" أو "الفلسطيني" + "ة")
        ends_with_al = bool(re.search(r"(?:^|\s)ال$", merged))
        continues_word = (
            ends_with_al
            or text[0] == "ة"
            or (
                row_has_rtl
                and gap <= 0.5
                and merged[-1] not in "ةى.,:;،؛!؟"
                and not text.startswith("و")
            )
        )
        sep = "" if (has_edge_space or continues_word) else " "
        merged = f"{merged}{sep}{text}"
        prev_bbox = bbox
    return merged


def _extract_page_text(page: pymupdf.Page) -> str:
    """يستخرج نص الصفحة مع تجميع السطور المتصلة في فقرات وتجاهل العلامات المائية العمودية."""
    raw_dict = page.get_text("rawdict")
    all_lines = [
        line
        for block in raw_dict.get("blocks", [])
        for line in block.get("lines", [])
    ]
    has_horizontal = any(abs(line["dir"][0]) >= 0.5 for line in all_lines)

    rows: list[list[tuple[tuple[float, float, float, float], str]]] = []
    for block in raw_dict.get("blocks", []):
        for line in block.get("lines", []):
            if has_horizontal and abs(line["dir"][0]) < 0.5:
                continue
            text = _reconstruct_line(line)
            if not text.strip():
                continue
            bbox = line["bbox"]
            if rows:
                prev_bbox = rows[-1][-1][0]
                same_row = abs(bbox[1] - prev_bbox[1]) <= 3.0 and abs(bbox[3] - prev_bbox[3]) <= 3.0
                if same_row:
                    rows[-1].append((bbox, text))
                    continue
            rows.append([(bbox, text)])

    if not rows:
        return ""

    parts: list[str] = []
    prev_y0, prev_y1 = rows[0][0][0][1], rows[0][0][0][3]
    parts.append(_join_row_segments(rows[0]))

    for row in rows[1:]:
        row_text = _join_row_segments(row)
        y0 = min(seg[0][1] for seg in row)
        y1 = max(seg[0][3] for seg in row)
        line_height = max(prev_y1 - prev_y0, 1.0)
        gap = y0 - prev_y1
        is_bullet = row_text.lstrip().startswith(("•", "\uf0b7", "\uf0a7", "\uf0d8", "\uf0fc", "- "))
        is_new_para = gap > line_height * 0.55 or gap < -line_height or is_bullet
        parts.append(("\n\n" if is_new_para else "\n") + row_text)
        prev_y0, prev_y1 = y0, y1

    return "".join(parts)


def extract_pages(pdf_path: str | Path) -> list[Page]:
    """يقرأ الـ PDF ويرجّع النص الخام لكل صفحة."""
    pdf_path = Path(pdf_path)
    if not pdf_path.exists():
        raise FileNotFoundError(f"الملف مش موجود: {pdf_path}")

    pages: list[Page] = []
    with pymupdf.open(pdf_path) as doc:
        for i, page in enumerate(doc, start=1):
            pages.append(Page(number=i, text=_extract_page_text(page)))
    return pages


# ---------------------------------------------------------------
# 2) تطبيع النص (Normalization) - مهم جداً للعربي
# ---------------------------------------------------------------
# التشكيل: فتحة، ضمة، كسرة، سكون، شدة، تنوين... إلخ
ARABIC_DIACRITICS = re.compile(r"[\u064B-\u0652\u0670]")
# التطويل (ـ) مجرد زخرفة بصرية
TATWEEL = "\u0640"
# رموز نقاط التعداد من خطوط Wingdings/Symbol (Private Use Area)
PUA_BULLETS = re.compile(r"[\uf0b7\uf0a7\uf0d8\uf0fc]")
INVISIBLE_MARKS = re.compile(r"[\u200b\u200e\u200f\ufeff]")
# إصلاح مقاطع لام-ألف المعكوسة في بعض ملفات الـ PDF: "اال" -> "الا"، "األ" -> "الأ"
REVERSED_LAM_ALEF = re.compile(r"([اأإآ])([اأإآ])ل")


ARABIC_CHAR_MAP = str.maketrans({
    "ی": "ي",  # الفارسية -> الياء العربية
    "ک": "ك",  # الكاف الفارسية -> الكاف العربية
    "ھ": "ه",  # الهاء المشقوقة -> الهاء العربية
})


def normalize_text(text: str) -> str:
    """
    تطبيع النص:
    - NFKC: بيحوّل الأشكال المتصلة للحروف العربية (Presentation Forms)
      للشكل الأساسي، وده بيصلّح مشكلة الحروف الغريبة في الـ PDF.
    - بنصلّح رموز التعداد الخاصة ومقاطع لام-ألف المعكوسة وتوحيد الياء/الكاف/الهاء.
    - بنشيل التطويل والتشكيل وعلامات الاتجاه الخفية.
    """
    text = unicodedata.normalize("NFKC", text)
    text = text.translate(ARABIC_CHAR_MAP)
    text = PUA_BULLETS.sub("• ", text)
    text = INVISIBLE_MARKS.sub("", text)
    text = text.replace(TATWEEL, "")
    text = ARABIC_DIACRITICS.sub("", text)
    text = REVERSED_LAM_ALEF.sub(r"\1ل\2", text)
    return text


# ---------------------------------------------------------------
# 3) تنضيف النص
# ---------------------------------------------------------------
def clean_text(text: str) -> str:
    """تنضيف أساسي: مسافات زيادة، أسطر فاضية، وكلمات متقطعة بشرطة."""
    # كلمة اتقطعت في آخر السطر بشرطة (إنجليزي): "informa-\ntion" -> "information"
    text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)
    # سطر واحد مفصول في نص الفقرة نحوله لمسافة، ونحافظ على الفقرات الحقيقية
    text = re.sub(r"(?<!\n)\n(?!\n)", " ", text)
    # مسافات متعددة -> مسافة واحدة
    text = re.sub(r"[ \t]+", " ", text)
    # ضبط المسافات حول علامات الترقيم
    text = re.sub(r"[ \t]+([،؛])(\S)", r"\1 \2", text)
    text = re.sub(r"[ \t]+([،؛؟!])", r"\1", text)
    text = re.sub(r"[ \t]+([.:])(?=\s|$)", r"\1", text)
    # أكتر من سطرين فاضيين -> سطرين بس
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()

# ---------------------------------------------------------------
# 3.5) إصلاح عيوب الـ PDF العربي المضمونة
# ---------------------------------------------------------------
AR = r"\u0621-\u064A"  # نطاق الحروف العربية


def fix_arabic_artifacts(text: str) -> str:
    """
    إصلاحات مضمونة بس (نسبة الخطأ فيها قريبة من الصفر):
    1) "ال" لوحدها -> "لا"، وكمان "فال"/"وال" لوحدهم -> "فلا"/"ولا"
    2) ألف زيادة مفصولة بمسافة عن الكلمة: "بعيد ا" -> "بعيدا"
    3) علامة النسبة قبل الرقم: "%87" -> "87%"
    4) نقطة قبل رقم: " .2019" -> " 2019."
    5) أقواس مقلوبة: ")بالملايين(" -> "(بالملايين)"
    الكلمات اللي فيها "لا" جوه (دوالرات، خالل...) مش بنلمسها هنا.
    """
    # 1) "لا" المقلوبة وهي كلمة لوحدها
    text = re.sub(rf"(?<![{AR}])([فو]?)ال(?![{AR}])", r"\1لا", text)
    # 2) ألف متقطعة
    text = re.sub(rf"(?<=[{AR}]) ا(?=\s|[.،:؛)]|$)", "ا", text)
    # 3) علامة النسبة
    text = re.sub(r"%\s*(\d+(?:[.,]\d+)?)", r"\1%", text)
    # 4) نقطة جاية قبل الرقم بدل بعده
    text = re.sub(r"(?<=\s)\.(\d+)(?=\s|$)", r"\1.", text)
    # 5) أقواس مقلوبة
    text = re.sub(r"\)([^()\n]{1,40})\(", r"(\1)", text)
    return text

# ---------------------------------------------------------------
# 4) شيل الـ Headers والـ Footers المتكررة
# ---------------------------------------------------------------
def remove_repeated_lines(pages: list[Page], min_ratio: float = 0.5) -> list[Page]:
    """
    أي سطر بيظهر في أكتر من نص عدد الصفحات غالباً Header أو Footer
    (عنوان الكتاب، اسم الشركة، رقم الصفحة...) فنشيله.
    بنستبدل الأرقام بـ # عشان "Page 1" و "Page 2" يتحسبوا نفس السطر.
    """
    if len(pages) < 4:  # الملفات الصغيرة مش هنقدر نحكم عليها
        return pages

    def signature(line: str) -> str:
        return re.sub(r"\d+", "#", line.strip())

    counter: Counter[str] = Counter()
    for p in pages:
        # set عشان السطر يتعد مرة واحدة لكل صفحة
        unique = {signature(l) for l in p.text.splitlines() if l.strip()}
        counter.update(unique)

    threshold = len(pages) * min_ratio
    repeated = {sig for sig, c in counter.items() if c >= threshold}

    cleaned: list[Page] = []
    for p in pages:
        kept = [l for l in p.text.splitlines() if signature(l) not in repeated]
        cleaned.append(Page(number=p.number, text="\n".join(kept)))
    return cleaned


# ---------------------------------------------------------------
# 5) اكتشاف الـ PDF الممسوح
# ---------------------------------------------------------------
def is_probably_scanned(pages: list[Page], min_chars_per_page: int = 30) -> bool:
    """لو أغلب الصفحات فيها نص قليل جداً، يبقى الملف غالباً صور (Scanned)."""
    if not pages:
        return True
    empty = sum(1 for p in pages if len(p.text.strip()) < min_chars_per_page)
    return empty / len(pages) > 0.8

# ---------------------------------------------------------------
# 5.5) اكتشاف النص التالف (مشاكل ترميز الخطوط في الـ PDF)
# ---------------------------------------------------------------
def garbled_ratio(pages: list[Page]) -> float:
    """
    نسبة الحروف "الغريبة" (مش عربية ولا ASCII) من إجمالي الحروف.
    النص السليم قريب من الصفر، والاستخراج التالف بيطلع نسبة عالية.
    بنطبّق NFKC الأول عشان الأشكال المتصلة والـ ligatures متتحسبش غلط.
    """
    letters = weird = 0
    for p in pages:
        for ch in unicodedata.normalize("NFKC", p.text):
            if not ch.isalpha():
                continue
            letters += 1
            code = ord(ch)
            if not (code < 128 or 0x0600 <= code <= 0x06FF or 0x0750 <= code <= 0x077F):
                weird += 1
    return weird / letters if letters else 0.0

def drop_chart_noise(pages: list[Page]) -> list[Page]:
    """يشيل السطور اللي كلها أرقام (غالباً محاور رسوم بيانية)."""
    number_only = re.compile(r"[\d.,%()+\-–\s]+")
    cleaned: list[Page] = []
    for p in pages:
        kept = [l for l in p.text.splitlines()
                if not number_only.fullmatch(l.strip() or "x")]
        cleaned.append(Page(number=p.number, text="\n".join(kept)))
    return cleaned

# ---------------------------------------------------------------
# الدالة الرئيسية اللي باقي المشروع هيستخدمها
# ---------------------------------------------------------------
def load_pdf(pdf_path: str | Path) -> list[Page]:
    pages = extract_pages(pdf_path)

    if is_probably_scanned(pages):
        raise ValueError(
            "الملف ده غالباً ممسوح ضوئياً (صور من غير نص). "
            "محتاج OCR وده لسه مش مدعوم."
        )
    if garbled_ratio(pages) > 0.2:
        raise ValueError(
            "النص المستخرج من الملف ده تالف (غالباً مشكلة ترميز خطوط في الـ PDF). "
            "جرّب نسخة تانية من الملف أو استخدم OCR."
        )

    pages = remove_repeated_lines(pages)
    pages = drop_chart_noise(pages)   # <-- السطر الجديد

    result: list[Page] = []
    for p in pages:
        text = fix_arabic_artifacts(clean_text(normalize_text(p.text)))
        if text:  # نتجاهل الصفحات الفاضية بعد التنضيف
            result.append(Page(number=p.number, text=text))
    return result


if __name__ == "__main__":
    import sys

    if len(sys.argv) < 2:
        print("الاستخدام: python -m app.ingest data/file.pdf")
        sys.exit(1)

    pages = load_pdf(sys.argv[1])
    total_chars = sum(len(p.text) for p in pages)
    print(f"عدد الصفحات اللي فيها نص: {len(pages)}")
    print(f"إجمالي الحروف: {total_chars}")
    print("-" * 50)
    for p in pages[:2]:
        print(f"[صفحة {p.number}]")
        print(p.text[:500])
        print("-" * 50)