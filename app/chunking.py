"""
chunking.py
تقسيم النص لـ Chunks على حدود الجمل، مع overlap، مع الاحتفاظ برقم الصفحة.
"""

import re
from dataclasses import dataclass

from app.ingest import Page


@dataclass
class Chunk:
    id: int
    text: str
    page_start: int  # الصفحة اللي بدأ منها الـ Chunk
    page_end: int    # الصفحة اللي انتهى فيها


# نقسّم عند: نهاية جملة (. ! ? ؟) متبوعة بمسافة، أو عند سطرين فاضيين (فقرة جديدة)
SENTENCE_SPLIT = re.compile(r"(?<=[.!?؟])\s+|\n{2,}")


def _split_long(sentence: str, max_chars: int) -> list[str]:
    """جملة أطول من الحد الأقصى؟ نقسّمها على الكلمات."""
    parts: list[str] = []
    current = ""
    for word in sentence.split():
        if current and len(current) + 1 + len(word) > max_chars:
            parts.append(current)
            current = word
        else:
            current = f"{current} {word}".strip()
    if current:
        parts.append(current)
    return parts


def _sentences(pages: list[Page], max_chars: int) -> list[tuple[str, int]]:
    """يرجّع قائمة (جملة، رقم_الصفحة) بترتيب المستند."""
    result: list[tuple[str, int]] = []
    for page in pages:
        for sent in SENTENCE_SPLIT.split(page.text):
            sent = sent.strip()
            if not sent:
                continue
            if len(sent) > max_chars:
                result.extend((part, page.number) for part in _split_long(sent, max_chars))
            else:
                result.append((sent, page.number))
    return result


def _joined_len(items: list[tuple[str, int]]) -> int:
    """طول النص لو ضمينا الجمل بمسافة بينهم."""
    return sum(len(t) for t, _ in items) + max(len(items) - 1, 0)


def _make_chunk(chunks: list[Chunk], items: list[tuple[str, int]]) -> None:
    chunks.append(
        Chunk(
            id=len(chunks),
            text=" ".join(t for t, _ in items),
            page_start=items[0][1],
            page_end=items[-1][1],
        )
    )


def chunk_pages(
    pages: list[Page],
    max_chars: int = 900,
    overlap_chars: int = 150,
) -> list[Chunk]:
    """
    بنشتغل على المستند كله (مش صفحة بصفحة) عشان الجمل اللي بتتقطع بين
    صفحتين تفضل كاملة. كل Chunk بيعرف بدأ من أنهي صفحة.
    """
    sentences = _sentences(pages, max_chars)
    chunks: list[Chunk] = []
    current: list[tuple[str, int]] = []
    has_new = False  # هل فيه جملة جديدة غير الـ overlap؟

    for sent, page in sentences:
        too_big = current and _joined_len(current) + 1 + len(sent) > max_chars
        if too_big and has_new:
            _make_chunk(chunks, current)

            # الـ overlap: آخر جمل من الـ Chunk اللي فات، بحد أقصى overlap_chars
            tail: list[tuple[str, int]] = []
            for item in reversed(current):
                if _joined_len([item] + tail) > overlap_chars:
                    break
                tail.insert(0, item)
            # لو الـ overlap + الجملة الجديدة أكبر من الحد، نقلّل الـ overlap
            while tail and _joined_len(tail) + 1 + len(sent) > max_chars:
                tail.pop(0)

            current = tail
            has_new = False

        current.append((sent, page))
        has_new = True

    if current and has_new:
        _make_chunk(chunks, current)

    return chunks