"""
bm25.py
بحث بالكلمات (BM25) بدون مكتبات خارجية، ومعاه تنضيف مخصوص للعربي.

ليه محتاجينه جنب البحث بالمعنى؟ الـ embeddings ممتازة في المعنى، لكن ضعيفة في الكلمات
النادرة والأرقام والأكواد (زي "SKU" أو "Recall@5" أو "HyDE"). BM25 بالعكس: بيلقط الكلمة
النادرة فوراً. ودمجهم بيغطي نقطة ضعف كل واحد.
"""

import math
import re
import unicodedata
from collections import Counter

_DIACRITICS = re.compile(r"[\u064B-\u0652\u0670\u0640]")  # التشكيل والتطويل
# توحيد الحروف المتشابهة (الألف بأشكالها، ى/ي، ة/ه، ؤ/و، ئ/ي) والأرقام العربية الهندية.
# مهم لأن نص الدستور مكتوب بالإملاء الرسمي (فى بدل في)، والسؤال بيتكتب بالعادي.
_TRANSLATE = str.maketrans(
    {
        "أ": "ا", "إ": "ا", "آ": "ا", "ٱ": "ا",
        "ى": "ي", "ة": "ه", "ؤ": "و", "ئ": "ي",
        "٠": "0", "١": "1", "٢": "2", "٣": "3", "٤": "4",
        "٥": "5", "٦": "6", "٧": "7", "٨": "8", "٩": "9",
    }
)
# كلمة = حروف/أرقام، وممكن يتخللها . أو , أو @ (زي 0.816 و14,569 و recall@5)
_TOKEN = re.compile(r"\w+(?:[.,@]\w+)*")
_PREFIXES = ("وال", "بال", "كال", "فال", "لل", "ال")  # أدوات التعريف وحروف الجر الملزوقة


def _strip_prefix(token: str) -> str:
    if not ("\u0600" <= token[0] <= "\u06FF"):
        return token
    for prefix in _PREFIXES:
        if token.startswith(prefix) and len(token) - len(prefix) >= 3:
            return token[len(prefix):]
    return token


def tokenize(text: str) -> list[str]:
    text = unicodedata.normalize("NFKC", text).lower()
    text = _DIACRITICS.sub("", text).translate(_TRANSLATE)
    return [_strip_prefix(tok) for tok in _TOKEN.findall(text)]


class BM25:
    def __init__(self, documents: list[str], k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b
        tokens = [tokenize(d) for d in documents]
        self.tf = [Counter(t) for t in tokens]
        self.doc_len = [len(t) for t in tokens]
        self.avgdl = (sum(self.doc_len) / len(self.doc_len)) if self.doc_len else 1.0
        df: Counter = Counter()
        for tf in self.tf:
            df.update(tf.keys())
        n = len(documents)
        # idf بصيغة بتفضل موجبة حتى لو الكلمة موجودة في كل المستندات
        self.idf = {t: math.log(1 + (n - d + 0.5) / (d + 0.5)) for t, d in df.items()}

    def search(self, query: str, k: int = 20) -> list[tuple[int, float]]:
        """يرجّع (ترتيب المستند، السكور) للمستندات اللي فيها كلمة من السؤال على الأقل."""
        terms = [t for t in tokenize(query) if t in self.idf]
        scores: list[tuple[int, float]] = []
        for i, tf in enumerate(self.tf):
            score = 0.0
            norm = self.k1 * (1 - self.b + self.b * self.doc_len[i] / self.avgdl)
            for term in terms:
                f = tf.get(term, 0)
                if f:
                    score += self.idf[term] * f * (self.k1 + 1) / (f + norm)
            if score > 0:
                scores.append((i, score))
        scores.sort(key=lambda x: -x[1])
        return scores[:k]
