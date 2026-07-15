"""이미지/스캔 문서용 OCR (선택 기능).

우선순위: pytesseract(+Tesseract 엔진) → easyocr.
어느 것도 없으면 사용 불가로 처리하고 조용히 건너뛴다(파일명 기준 분류).
기본 언어는 한국어+영어(kor+eng).
"""

from __future__ import annotations

import functools
from pathlib import Path

DEFAULT_LANG = "kor+eng"


@functools.lru_cache(maxsize=1)
def available() -> bool:
    """OCR 백엔드를 실제로 사용할 수 있는지 확인(엔진 바이너리 포함)."""
    return _tesseract_ready() or _easyocr_ready()


@functools.lru_cache(maxsize=1)
def backend_name() -> str:
    if _tesseract_ready():
        return "pytesseract"
    if _easyocr_ready():
        return "easyocr"
    return "none"


def _tesseract_ready() -> bool:
    try:
        import pytesseract  # type: ignore
        from PIL import Image  # noqa: F401  # type: ignore
    except ImportError:
        return False
    try:
        pytesseract.get_tesseract_version()
        return True
    except Exception:
        return False


def _easyocr_ready() -> bool:
    try:
        import easyocr  # type: ignore  # noqa: F401
        return True
    except ImportError:
        return False


@functools.lru_cache(maxsize=1)
def _easyocr_reader():
    import easyocr  # type: ignore

    return easyocr.Reader(["ko", "en"], gpu=False)


def image_to_text(path: Path, lang: str = DEFAULT_LANG) -> str:
    """이미지 파일에서 텍스트를 추출. 실패/미지원 시 ''."""
    if _tesseract_ready():
        try:
            import pytesseract  # type: ignore
            from PIL import Image  # type: ignore

            with Image.open(path) as im:
                return pytesseract.image_to_string(im, lang=lang) or ""
        except Exception:
            return ""
    if _easyocr_ready():
        try:
            lines = _easyocr_reader().readtext(str(path), detail=0)
            return " ".join(lines)
        except Exception:
            return ""
    return ""


def image_bytes_to_text(data: bytes, lang: str = DEFAULT_LANG) -> str:
    """메모리상의 이미지 바이트(예: PDF 렌더 결과)에서 텍스트 추출."""
    if not _tesseract_ready():
        return ""
    try:
        import io

        import pytesseract  # type: ignore
        from PIL import Image  # type: ignore

        with Image.open(io.BytesIO(data)) as im:
            return pytesseract.image_to_string(im, lang=lang) or ""
    except Exception:
        return ""
