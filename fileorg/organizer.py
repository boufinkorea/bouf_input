"""스캔 → 중복 탐지 → 텍스트 추출 → 분류 → 복사 파이프라인."""

from __future__ import annotations

import shutil
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional

from .classify import Classification, classify_file
from .config import IMAGE_EXTS, KIND_BY_EXT, TEXT_EXTRACTABLE, Config
from .dedup import DuplicateGroup, find_duplicates
from .extract import extract_text

# 스캔에서 제외할 디렉터리(대소문자 무시).
IGNORE_DIRS = {
    ".git", "__pycache__", ".idea", ".vscode", "node_modules",
    "$recycle.bin", "system volume information", ".ds_store",
}
ProgressFn = Callable[[str], None]


@dataclass
class FileRecord:
    path: Path
    size: int
    kind: str                       # 문서 / 슬라이드 / 엑셀 / 이미지 ...
    digest: Optional[str] = None
    is_duplicate: bool = False      # 대표가 아닌 잉여 중복본
    keeper_of_group: Optional[Path] = None  # 이 파일이 잉여일 때 대표 파일 경로
    category: str = ""
    score: float = 0.0
    matched: List[tuple] = field(default_factory=list)
    dest: Optional[Path] = None     # 복사된 목적지(실행된 경우)
    note: str = ""


@dataclass
class Result:
    records: List[FileRecord]
    duplicate_groups: List[DuplicateGroup]
    output_dir: Path
    dry_run: bool

    @property
    def wasted_bytes(self) -> int:
        return sum(g.size * (len(g.paths) - 1) for g in self.duplicate_groups)

    def category_counts(self) -> Dict[str, int]:
        counts: Dict[str, int] = {}
        for r in self.records:
            if r.is_duplicate:
                continue
            counts[r.category] = counts.get(r.category, 0) + 1
        return counts


def scan_files(root: Path, exclude: Path) -> List[Path]:
    """root 하위 파일을 재귀 수집한다. exclude(출력 폴더) 하위는 건너뛴다."""
    root = root.resolve()
    exclude = exclude.resolve()
    files: List[Path] = []
    for p in root.rglob("*"):
        try:
            if p.is_dir():
                continue
            if any(part.lower() in IGNORE_DIRS for part in p.parts):
                continue
            if exclude == p or exclude in p.parents:
                continue
            files.append(p)
        except OSError:
            continue
    return files


def _unique_dest(dest_dir: Path, filename: str, taken: set) -> Path:
    """목적지 폴더 내 이름 충돌 시 ' (2)', ' (3)' … 를 붙인다."""
    dest_dir.mkdir(parents=True, exist_ok=True)
    stem = Path(filename).stem
    suffix = Path(filename).suffix
    candidate = dest_dir / filename
    n = 2
    while candidate in taken or candidate.exists():
        candidate = dest_dir / f"{stem} ({n}){suffix}"
        n += 1
    taken.add(candidate)
    return candidate


def run(
    source: Path,
    output: Path,
    config: Config,
    dry_run: bool = True,
    keep_duplicates: bool = False,
    ocr: bool = False,
    progress: Optional[ProgressFn] = None,
) -> Result:
    """정리 파이프라인 실행.

    dry_run=True 면 파일을 복사하지 않고 계획만 만든다.
    keep_duplicates=True 면 잉여 중복본도 '_중복파일' 폴더로 복사한다.
    ocr=True 면 이미지/스캔 PDF에 OCR을 시도한다(느림).
    """
    def report(msg: str) -> None:
        if progress:
            progress(msg)

    source = source.resolve()
    output = output.resolve()

    report("파일 스캔 중…")
    paths = scan_files(source, exclude=output)
    report(f"파일 {len(paths)}개 발견")

    report("중복 검사 중…")
    digest_by_path, groups = find_duplicates(paths)

    redundant: Dict[Path, Path] = {}  # 잉여본 -> 대표
    for g in groups:
        keeper = g.keeper
        for r in g.redundant:
            redundant[r] = keeper

    records: List[FileRecord] = []
    taken: set = set()

    for i, p in enumerate(paths, 1):
        if i % 200 == 0:
            report(f"처리 {i}/{len(paths)}")
        try:
            size = p.stat().st_size
        except OSError:
            continue
        ext = p.suffix.lower()
        rec = FileRecord(
            path=p,
            size=size,
            kind=KIND_BY_EXT.get(ext, "기타"),
            digest=digest_by_path.get(p),
        )

        if p in redundant:
            rec.is_duplicate = True
            rec.keeper_of_group = redundant[p]
            rec.category = config.duplicates_name
            rec.note = "중복본(원본 유지)"
            if not keep_duplicates:
                records.append(rec)
                continue
            dest = _unique_dest(output / config.duplicates_name, p.name, taken)
            rec.dest = dest
            if not dry_run:
                shutil.copy2(p, dest)
            records.append(rec)
            continue

        # 대표(또는 유일) 파일: 내용 기반 분류
        is_ocr_target = ocr and ext in IMAGE_EXTS
        if ext in TEXT_EXTRACTABLE or is_ocr_target:
            text = extract_text(p, ocr=ocr)
            cls: Classification = classify_file(p, text, config)
            if not text:
                rec.note = (
                    "OCR 텍스트 없음 → 파일명만으로 분류"
                    if is_ocr_target
                    else "본문 추출 실패 → 파일명만으로 분류"
                )
        else:
            cls = Classification(config.uncategorized_name, 0.0, [])
            rec.note = "텍스트 추출 대상 아님"

        rec.category = cls.category
        rec.score = cls.score
        rec.matched = cls.matched

        dest = _unique_dest(output / rec.category, p.name, taken)
        rec.dest = dest
        if not dry_run:
            shutil.copy2(p, dest)
        records.append(rec)

    report("완료")
    return Result(records=records, duplicate_groups=groups, output_dir=output, dry_run=dry_run)
