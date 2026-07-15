"""명령줄 인터페이스."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .config import Config
from .organizer import run
from .report import write_csv, write_html


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="fileorg",
        description="폴더 내 파일을 중복 정리하고 내용 기반으로 분류합니다(원본 보존, 복사 방식).",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "예시:\n"
            "  # 먼저 미리보기(파일을 건드리지 않고 계획/리포트만 생성)\n"
            '  python -m fileorg "D:\\\\정리대상" -o "D:\\\\정리결과"\n\n'
            "  # 실제로 복사 실행\n"
            '  python -m fileorg "D:\\\\정리대상" -o "D:\\\\정리결과" --apply\n'
        ),
    )
    p.add_argument("source", help="정리할 원본 폴더 경로")
    p.add_argument("-o", "--output", help="정리 결과를 담을 폴더 (기본: <source>_정리결과)")
    p.add_argument("-c", "--config", help="카테고리 규칙 JSON 경로 (기본: 내장 categories.json)")
    p.add_argument(
        "--apply", action="store_true",
        help="실제로 파일을 복사한다. 지정하지 않으면 미리보기(dry-run)만 수행.",
    )
    p.add_argument(
        "--keep-duplicates", action="store_true",
        help="잉여 중복본도 '_중복파일' 폴더로 복사해 검토할 수 있게 한다.",
    )
    p.add_argument(
        "--ocr", action="store_true",
        help="이미지(jpg/png 등)와 스캔 PDF에 OCR을 시도한다. 느리며 Tesseract가 필요.",
    )
    p.add_argument(
        "--report-dir",
        help="CSV/HTML 리포트를 저장할 폴더 (기본: 출력 폴더)",
    )
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    source = Path(args.source)
    if not source.is_dir():
        print(f"오류: 원본 폴더를 찾을 수 없습니다: {source}", file=sys.stderr)
        return 2

    output = Path(args.output) if args.output else source.parent / f"{source.name}_정리결과"
    config_path = Path(args.config) if args.config else Config.default_path()
    config = Config.load(config_path)

    dry_run = not args.apply
    mode = "미리보기(dry-run)" if dry_run else "복사 실행"
    print(f"[fileorg] 모드: {mode}")
    print(f"[fileorg] 원본: {source}")
    print(f"[fileorg] 출력: {output}")
    print(f"[fileorg] 규칙: {config_path} (카테고리 {len(config.categories)}개)")
    if args.ocr:
        from . import ocr as ocr_mod

        if ocr_mod.available():
            print(f"[fileorg] OCR: 사용 ({ocr_mod.backend_name()})")
        else:
            print("[fileorg] OCR: 요청됐지만 백엔드 없음 → 이미지는 파일명으로만 분류")
            print("         (설치: pip install pytesseract Pillow + Tesseract 엔진, 한국어 데이터 'kor')")
    print("-" * 50)

    result = run(
        source=source,
        output=output,
        config=config,
        dry_run=dry_run,
        keep_duplicates=args.keep_duplicates,
        ocr=args.ocr,
        progress=lambda m: print(f"  {m}"),
    )

    print("-" * 50)
    n_dup = sum(1 for r in result.records if r.is_duplicate)
    print(f"전체 파일: {len(result.records)}개")
    print(f"중복본: {n_dup}개 (낭비 용량 약 {result.wasted_bytes / (1024*1024):.1f} MB)")
    print("카테고리별 파일 수:")
    for cat, n in sorted(result.category_counts().items(), key=lambda x: x[1], reverse=True):
        print(f"  - {cat}: {n}개")

    report_dir = Path(args.report_dir) if args.report_dir else output
    csv_path = report_dir / "정리리포트.csv"
    html_path = report_dir / "정리리포트.html"
    write_csv(result, csv_path)
    write_html(result, html_path)
    print("-" * 50)
    print(f"리포트(CSV):  {csv_path}")
    print(f"리포트(HTML): {html_path}")
    if dry_run:
        print("\n※ 미리보기만 수행했습니다. 실제 복사하려면 --apply 를 붙이세요.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
