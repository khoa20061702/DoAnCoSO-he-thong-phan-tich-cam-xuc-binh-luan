"""Tiền xử lý văn bản tiếng Việt (bản cơ bản, mở rộng dần)."""
import re

# Một số teencode phổ biến; bổ sung thêm khi làm dữ liệu thật.
TEENCODE = {
    "ko": "không", "k": "không", "kg": "không", "hok": "không",
    "dc": "được", "đc": "được", "vs": "với", "j": "gì",
    "r": "rồi", "m": "mình", "mn": "mọi người", "sp": "sản phẩm",
    "bt": "bình thường", "ok": "tốt", "oke": "tốt",
}

URL_RE = re.compile(r"https?://\S+|www\.\S+")
REPEAT_RE = re.compile(r"(.)\1{2,}")      # "tuyệtttt" -> "tuyệt"
NON_WORD_RE = re.compile(r"[^\w\s]", flags=re.UNICODE)
SPACE_RE = re.compile(r"\s+")


def clean_text(text: str) -> str:
    text = str(text).lower()
    text = URL_RE.sub(" ", text)
    text = REPEAT_RE.sub(r"\1", text)
    text = NON_WORD_RE.sub(" ", text)
    tokens = [TEENCODE.get(t, t) for t in text.split()]
    return SPACE_RE.sub(" ", " ".join(tokens)).strip()
