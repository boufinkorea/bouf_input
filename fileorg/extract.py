"""파일에서 분류에 쓸 본문 텍스트를 추출한다.

가능하면 전용 라이브러리(python-docx, python-pptx, openpyxl, pypdf)를 쓰고,
설치돼 있지 않으면 OOXML(zip+xml) 구조를 표준 라이브러리로 직접 파싱해
최대한 텍스트를 뽑아낸다. 어떤 방법으로도 못 읽으면 빈 문자열을 반환한다.
"""

from __future__ import annotations

import csv
import re
import struct
import xml.etree.ElementTree as ET
import zlib
import zipfile
from pathlib import Path

from .config import IMAGE_EXTS

# 분류에는 앞부분 일부만으로 충분하므로 상한을 둔다(성능/메모리).
MAX_CHARS = 20000


def extract_text(path: Path, ocr: bool = False) -> str:
    """path 의 확장자에 맞춰 텍스트를 추출한다. 실패 시 ''.

    ocr=True 면 이미지 파일과 텍스트가 거의 없는 PDF에 OCR을 시도한다.
    """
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
            return _read_pdf(path, ocr=ocr)
        if ext == ".hwpx":
            return _read_hwpx(path)
        if ext == ".hwp":
            return _read_hwp(path)
        if ocr and ext in IMAGE_EXTS:
            from . import ocr as ocr_mod

            return _clip(ocr_mod.image_to_text(path))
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


def _read_pdf(path: Path, ocr: bool = False) -> str:
    text = ""
    try:
        try:
            from pypdf import PdfReader  # type: ignore
        except ImportError:
            from PyPDF2 import PdfReader  # type: ignore
        reader = PdfReader(str(path))
        out: list[str] = []
        for i, page in enumerate(reader.pages):
            out.append(page.extract_text() or "")
            if i > 30:  # 앞쪽 페이지로 충분
                break
        text = _clip("\n".join(out))
    except ImportError:
        text = ""

    # 텍스트가 거의 없는(스캔) PDF는 OCR 폴백을 시도한다.
    if ocr and len(text) < 30:
        ocr_text = _ocr_pdf(path)
        if ocr_text:
            return _clip(ocr_text)
    return text


def _ocr_pdf(path: Path) -> str:
    """PyMuPDF(fitz)로 페이지를 렌더링해 OCR. fitz 없으면 ''."""
    try:
        import fitz  # type: ignore  # PyMuPDF
    except ImportError:
        return ""
    from . import ocr as ocr_mod

    if not ocr_mod.available():
        return ""
    out: list[str] = []
    with fitz.open(str(path)) as doc:
        for i, page in enumerate(doc):
            pix = page.get_pixmap(dpi=200)
            out.append(ocr_mod.image_bytes_to_text(pix.tobytes("png")))
            if i > 10:
                break
    return "\n".join(out)


# ── HWP / HWPX (한글) ────────────────────────────────────────────────────

def _read_hwpx(path: Path) -> str:
    """신형 한글 .hwpx (OWPML, zip+xml). Contents/section*.xml 의 텍스트."""
    with zipfile.ZipFile(path) as z:
        names = sorted(
            n for n in z.namelist()
            if re.search(r"Contents/section\d+\.xml$", n, re.IGNORECASE)
        )
        if not names:
            names = [n for n in z.namelist() if n.lower().endswith(".xml")]
        return _clip(" ".join(_xml_text(z.read(n)) for n in names))


# HWP5 레코드 태그: HWPTAG_BEGIN(0x10) + 51 = 67
_HWPTAG_PARA_TEXT = 67
# 추가 데이터(12바이트)를 갖는 제어 문자 → WCHAR 8개(16바이트) 차지.
_HWP_EXT_CONTROLS = frozenset(
    {1, 2, 3, 4, 5, 6, 7, 8, 9, 11, 12, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23}
)
# 단독(WCHAR 1개) 제어 문자.
_HWP_CHAR_CONTROLS = frozenset({0, 10, 13, 24, 25, 26, 27, 28, 29, 30, 31})


def _read_hwp(path: Path) -> str:
    """구형 한글 .hwp (OLE 복합 파일). BodyText 섹션의 문단 텍스트."""
    header, sections = _hwp_open(path)
    if header is None:
        return ""
    compressed = bool(struct.unpack_from("<I", header, 36)[0] & 0x01) if len(header) >= 40 else False

    out: list[str] = []
    for sec in sections:
        buf = sec
        if compressed:
            try:
                buf = zlib.decompress(sec, -15)  # raw deflate
            except zlib.error:
                continue
        for tag, _level, data in _hwp_records(buf):
            if tag == _HWPTAG_PARA_TEXT:
                out.append(_hwp_decode_para(data))
    return _clip("\n".join(out))


def _hwp_open(path: Path):
    """(FileHeader bytes, [Section bytes...]) 반환. 실패 시 (None, [])."""
    # 1순위: olefile
    try:
        import olefile  # type: ignore

        if olefile.isOleFile(str(path)):
            ole = olefile.OleFileIO(str(path))
            try:
                header = ole.openstream("FileHeader").read()
                streams = [s for s in ole.listdir() if s and s[-1].lower().startswith("section")]
                streams.sort(key=lambda s: s[-1].lower())
                sections = [ole.openstream(s).read() for s in streams]
                return header, sections
            finally:
                ole.close()
    except ImportError:
        pass
    except Exception:
        return None, []

    # 폴백: 내장 CFB 리더
    try:
        from .ole import CompoundFile

        cf = CompoundFile(path.read_bytes())
        header = cf.open("FileHeader")
        names = sorted(n for n in cf.stream_names() if n.lower().startswith("section"))
        sections = [cf.open(n) for n in names]
        return header, sections
    except Exception:
        return None, []


def _hwp_records(buf: bytes):
    """HWP5 레코드 스트림을 (tag, level, data) 로 순회."""
    i, n = 0, len(buf)
    while i + 4 <= n:
        header = struct.unpack_from("<I", buf, i)[0]
        i += 4
        tag = header & 0x3FF
        level = (header >> 10) & 0x3FF
        size = (header >> 20) & 0xFFF
        if size == 0xFFF:
            if i + 4 > n:
                break
            size = struct.unpack_from("<I", buf, i)[0]
            i += 4
        yield tag, level, buf[i:i + size]
        i += size


def _hwp_decode_para(data: bytes) -> str:
    """PARA_TEXT 레코드(UTF-16LE + 제어문자)를 일반 텍스트로."""
    out: list[str] = []
    i, n = 0, len(data)
    while i + 2 <= n:
        code = struct.unpack_from("<H", data, i)[0]
        if code in _HWP_EXT_CONTROLS:
            i += 16  # 제어 문자 + 추가 데이터
            out.append(" ")
        elif code in _HWP_CHAR_CONTROLS:
            i += 2
            out.append("\n" if code in (10, 13) else " ")
        else:
            out.append(chr(code))
            i += 2
    return "".join(out)
