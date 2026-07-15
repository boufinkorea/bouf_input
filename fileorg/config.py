"""설정 로딩 및 데이터 모델."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import List

# 텍스트를 추출해 내용 기반 분류 대상으로 삼는 확장자.
TEXT_EXTRACTABLE = {
    ".docx", ".doc",
    ".pptx", ".ppt",
    ".xlsx", ".xls", ".csv",
    ".pdf",
    ".txt", ".md", ".rtf",
    ".hwp", ".hwpx",
}

# OCR(--ocr)이 켜졌을 때만 내용 분류 대상으로 삼는 이미지 확장자.
IMAGE_EXTS = {
    ".jpg", ".jpeg", ".png", ".gif", ".bmp", ".tiff", ".tif", ".webp",
}

# 문서 성격에 따른 대분류(파일 종류) 라벨. 내용 분류와 별개로 참고용.
KIND_BY_EXT = {
    ".docx": "문서", ".doc": "문서", ".pdf": "문서", ".txt": "문서",
    ".md": "문서", ".rtf": "문서", ".hwp": "문서", ".hwpx": "문서",
    ".pptx": "슬라이드", ".ppt": "슬라이드",
    ".xlsx": "엑셀", ".xls": "엑셀", ".csv": "엑셀",
    ".jpg": "이미지", ".jpeg": "이미지", ".png": "이미지", ".gif": "이미지",
    ".bmp": "이미지", ".tiff": "이미지", ".webp": "이미지",
    ".mp4": "동영상", ".avi": "동영상", ".mov": "동영상", ".mkv": "동영상",
    ".mp3": "오디오", ".wav": "오디오", ".flac": "오디오",
    ".zip": "압축", ".rar": "압축", ".7z": "압축", ".tar": "압축", ".gz": "압축",
}


@dataclass
class Category:
    name: str
    keywords: List[str]
    weight: float = 1.0


@dataclass
class Config:
    categories: List[Category] = field(default_factory=list)
    # 분류 신뢰도가 이 값보다 낮으면 '미분류'로 보냄.
    min_score: float = 1.0
    uncategorized_name: str = "_미분류"
    duplicates_name: str = "_중복파일"

    @classmethod
    def load(cls, path: str | Path) -> "Config":
        path = Path(path)
        data = json.loads(path.read_text(encoding="utf-8"))
        categories = [
            Category(
                name=c["name"],
                keywords=[k.lower() for k in c.get("keywords", [])],
                weight=float(c.get("weight", 1.0)),
            )
            for c in data.get("categories", [])
        ]
        return cls(
            categories=categories,
            min_score=float(data.get("min_score", 1.0)),
            uncategorized_name=data.get("uncategorized_name", "_미분류"),
            duplicates_name=data.get("duplicates_name", "_중복파일"),
        )

    @staticmethod
    def default_path() -> Path:
        return Path(__file__).with_name("categories.json")
