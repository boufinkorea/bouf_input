"""키워드 규칙 기반 오프라인 분류기.

본문 텍스트와 파일명에서 각 카테고리 키워드의 등장 정도를 점수화한다.
파일명 매치는 본문보다 강한 신호로 취급한다.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import List

from .config import Category, Config

FILENAME_WEIGHT = 3.0  # 파일명 안의 키워드는 본문보다 3배 가중


@dataclass
class Classification:
    category: str
    score: float
    # 근거가 된 (키워드, 횟수) 상위 목록
    matched: List[tuple[str, int]]


def _count(haystack: str, needle: str) -> int:
    if not needle:
        return 0
    # 영문/숫자 키워드는 단어 경계로, 그 외(한글 등)는 부분 문자열로 센다.
    if re.fullmatch(r"[a-z0-9][a-z0-9 \-]*", needle):
        return len(re.findall(r"(?<![a-z0-9])" + re.escape(needle) + r"(?![a-z0-9])", haystack))
    return haystack.count(needle)


def classify(text: str, filename: str, config: Config) -> Classification:
    body = text.lower()
    name = filename.lower()

    best: Classification | None = None
    for cat in config.categories:
        score = 0.0
        matched: List[tuple[str, int]] = []
        for kw in cat.keywords:
            in_body = _count(body, kw)
            in_name = _count(name, kw)
            if in_body or in_name:
                hit = in_body + in_name * FILENAME_WEIGHT
                score += hit
                matched.append((kw, in_body + in_name))
        score *= cat.weight
        if score > 0:
            matched.sort(key=lambda x: x[1], reverse=True)
            cand = Classification(cat.name, round(score, 2), matched[:5])
            if best is None or cand.score > best.score:
                best = cand

    if best is None or best.score < config.min_score:
        return Classification(config.uncategorized_name, 0.0, [])
    return best


def classify_file(path: Path, text: str, config: Config) -> Classification:
    return classify(text, path.name, config)
