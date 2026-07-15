"""파일에서 분류에 쓸 본문 텍스트를 추출한다.

가능하면 전용 라이브러리(python-docx, python-pptx, openpyxl, pypdf)를 쓰고,
설치돼 있지 않으면 OOXML(zip+xml) 구조를 표준 라이브러리로 직접 파싱해
최대한 텍스트를 뽑아낸다. 어떤 방법으로도 못 읽으면 빈 문자열을 반환한다.
"""

from __future__ import annotations

import csv
import io
import re
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

# 분류에는 앞부분 일부만으로 충분하므로 상한을 둔다(성능/메모리).
MAX_CHARS = 20000


def extract_text(path: Path) -> str:
    """path 의 확장자에 맞춰 텍스트를 추출한다. 실패 시 ''."""
    ext = path.suffix.lower()
    try:
        if ext in (".txt", ".md", ".rtf"):
            return _read_plain(path)
        if ext == ".csv":
            return _read_csv(path)
        if ext == ".docx":
            return _read_docx(path)
        if ext == ".pptx":
            return _read_pptx(path)
        if ext == ".xlsx":
            return _read_xlsx(path)
        if ext == ".pdf":
            return _read_pdf(path)
    except Exception:
        # 손상 파일/암호화 등은 조용히 건너뛴다(분류만 못 할 뿐).
        return ""
    return ""


def _clip(text: str) -> str:
    text = re.sub(r"\s+", " ", text).strip()
    return text[:MAX_CHARS]


def _read_plain(path: Path) -> str:
    for enc in ("utf-8", "cp949", "utf-16", "latin-1"):
        try:
            return _clip(path.read_text(encoding=enc))
        except (UnicodeDecodeError, UnicodeError):
            continue
    return ""


def _read_csv(path: Path) -> str:
    parts: list[str] = []
    for enc in ("utf-8-sig", "cp949", "utf-8"):
        try:
            with path.open("r", encoding=enc, newline="") as f:
                reader = csv.reader(f)
                for i, row in enumerate(reader):
                    parts.append(" ".join(row))
                    if i > 200:
                        break
            return _clip(" ".join(parts))
        except (UnicodeDecodeError, UnicodeError):
            parts.clear()
            continue
    return ""


# ── OOXML 공통 헬퍼 ──────────────────────────────────────────────────────

def _strip_ns(tag: str) -> str:
    return tag.rsplit("}", 1)[-1]


def _xml_text(data: bytes) -> str:
    """OOXML 파트의 모든 <...:t> 텍스트 노드를 이어붙인다."""
    try:
        root = ET.fromstring(data)
    except ET.ParseError:
        return ""
    out: list[str] = []
    for el in root.iter():
        if _strip_ns(el.tag) == "t" and el.text:
            out.append(el.text)
    return " ".join(out)


def _read_docx(path: Path) -> str:
    try:
        import docx  # type: ignore

        doc = docx.Document(str(path))
        return _clip("\n".join(p.text for p in doc.paragraphs))
    except ImportError:
        pass
    # 폴백: word/document.xml 직접 파싱
    with zipfile.ZipFile(path) as z:
        try:
            return _clip(_xml_text(z.read("word/document.xml")))
        except KeyError:
            return ""


def _read_pptx(path: Path) -> str:
    try:
        from pptx import Presentation  # type: ignore

        prs = Presentation(str(path))
        out: list[str] = []
        for slide in prs.slides:
            for shape in slide.shapes:
                if shape.has_text_frame:
                    out.append(shape.text_frame.text)
        return _clip("\n".join(out))
    except ImportError:
        pass
    # 폴백: 모든 슬라이드 파트의 텍스트
    with zipfile.ZipFile(path) as z:
        names = [n for n in z.namelist() if re.match(r"ppt/slides/slide\d+\.xml$", n)]
        names.sort()
        return _clip(" ".join(_xml_text(z.read(n)) for n in names))


def _read_xlsx(path: Path) -> str:
    try:
        import openpyxl  # type: ignore

        wb = openpyxl.load_workbook(str(path), read_only=True, data_only=True)
        out: list[str] = []
        for ws in wb.worksheets:
            out.append(str(ws.title))
            for i, row in enumerate(ws.iter_rows(values_only=True)):
                out.append(" ".join(str(c) for c in row if c is not None))
                if i > 300:
                    break
        wb.close()
        return _clip("\n".join(out))
    except ImportError:
        pass
    # 폴백: 공유 문자열 + 시트 이름
    with zipfile.ZipFile(path) as z:
        parts: list[str] = []
        try:
            parts.append(_xml_text(z.read("xl/sharedStrings.xml")))
        except KeyError:
            pass
        for n in z.namelist():
            if re.match(r"xl/worksheets/sheet\d+\.xml$", n):
                parts.append(_xml_text(z.read(n)))
        return _clip(" ".join(parts))


def _read_pdf(path: Path) -> str:
    try:
        from pypdf import PdfReader  # type: ignore
    except ImportError:
        try:
            from PyPDF2 import PdfReader  # type: ignore
        except ImportError:
            return ""
    reader = PdfReader(str(path))
    out: list[str] = []
    for i, page in enumerate(reader.pages):
        out.append(page.extract_text() or "")
        if i > 30:  # 앞쪽 페이지로 충분
            break
    return _clip("\n".join(out))
