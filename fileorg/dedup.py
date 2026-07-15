"""콘텐츠 해시 기반 중복 파일 탐지."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterable, List

_CHUNK = 1024 * 1024  # 1 MiB


def file_hash(path: Path) -> str:
    """파일 내용의 SHA-256 16진 문자열."""
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(_CHUNK), b""):
            h.update(chunk)
    return h.hexdigest()


@dataclass
class DuplicateGroup:
    digest: str
    size: int
    paths: List[Path] = field(default_factory=list)

    @property
    def keeper(self) -> Path:
        """대표로 남길 파일: 경로가 가장 짧고(얕고) 이름이 사전순으로 앞선 것."""
        return min(self.paths, key=lambda p: (len(p.parts), str(p).lower()))

    @property
    def redundant(self) -> List[Path]:
        keeper = self.keeper
        return [p for p in self.paths if p != keeper]


def find_duplicates(paths: Iterable[Path]) -> tuple[Dict[Path, str], List[DuplicateGroup]]:
    """중복을 찾는다.

    반환:
      digest_by_path: 각 파일 경로 -> 콘텐츠 해시
      groups: 같은 해시를 가진 파일이 2개 이상인 그룹 목록
    """
    paths = list(paths)

    # 1차: 크기로 후보를 좁혀 불필요한 해시 계산을 줄인다.
    by_size: Dict[int, List[Path]] = {}
    sizes: Dict[Path, int] = {}
    for p in paths:
        try:
            sz = p.stat().st_size
        except OSError:
            continue
        sizes[p] = sz
        by_size.setdefault(sz, []).append(p)

    digest_by_path: Dict[Path, str] = {}
    groups_by_digest: Dict[str, DuplicateGroup] = {}

    for sz, candidates in by_size.items():
        if len(candidates) == 1:
            continue  # 같은 크기 파일이 없으면 중복일 수 없음
        for p in candidates:
            try:
                d = file_hash(p)
            except OSError:
                continue
            digest_by_path[p] = d
            grp = groups_by_digest.get(d)
            if grp is None:
                grp = DuplicateGroup(digest=d, size=sz)
                groups_by_digest[d] = grp
            grp.paths.append(p)

    groups = [g for g in groups_by_digest.values() if len(g.paths) > 1]
    groups.sort(key=lambda g: g.size * (len(g.paths) - 1), reverse=True)
    return digest_by_path, groups
