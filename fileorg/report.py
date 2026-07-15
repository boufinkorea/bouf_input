"""정리 결과를 CSV / HTML 리포트로 저장."""

from __future__ import annotations

import csv
import html
from pathlib import Path

from .organizer import Result


def _human(n: int) -> str:
    v = float(n)
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if v < 1024 or unit == "TB":
            return f"{v:.1f} {unit}" if unit != "B" else f"{int(v)} B"
        v /= 1024
    return f"{v:.1f} TB"


def write_csv(result: Result, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow([
            "원본경로", "종류", "크기", "중복여부", "대표파일",
            "분류", "점수", "근거키워드", "복사위치", "비고",
        ])
        for r in result.records:
            w.writerow([
                str(r.path),
                r.kind,
                r.size,
                "중복" if r.is_duplicate else "",
                str(r.keeper_of_group) if r.keeper_of_group else "",
                r.category,
                r.score,
                ", ".join(f"{k}({c})" for k, c in r.matched),
                str(r.dest) if r.dest else "",
                r.note,
            ])


def write_html(result: Result, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    counts = result.category_counts()
    n_files = len(result.records)
    n_dup = sum(1 for r in result.records if r.is_duplicate)
    mode = "미리보기(dry-run)" if result.dry_run else "복사 실행됨"

    rows = []
    for r in sorted(result.records, key=lambda x: (x.is_duplicate, x.category, str(x.path))):
        cls = "dup" if r.is_duplicate else ""
        rows.append(
            "<tr class='{cls}'><td>{path}</td><td>{kind}</td><td class='num'>{size}</td>"
            "<td>{cat}</td><td class='num'>{score}</td><td>{kw}</td><td>{note}</td></tr>".format(
                cls=cls,
                path=html.escape(str(r.path)),
                kind=html.escape(r.kind),
                size=_human(r.size),
                cat=html.escape(r.category),
                score=r.score if not r.is_duplicate else "",
                kw=html.escape(", ".join(f"{k}({c})" for k, c in r.matched)),
                note=html.escape(r.note),
            )
        )

    cat_rows = "".join(
        f"<tr><td>{html.escape(c)}</td><td class='num'>{n}</td></tr>"
        for c, n in sorted(counts.items(), key=lambda x: x[1], reverse=True)
    )

    doc = f"""<!doctype html>
<html lang="ko"><head><meta charset="utf-8">
<title>파일 정리 리포트</title>
<style>
  body {{ font-family: 'Segoe UI', 'Malgun Gothic', sans-serif; margin: 24px; color:#1a1a1a; }}
  h1 {{ font-size: 20px; }}
  .cards {{ display:flex; gap:16px; flex-wrap:wrap; margin:16px 0; }}
  .card {{ background:#f4f6f8; border-radius:10px; padding:14px 18px; min-width:150px; }}
  .card .v {{ font-size:22px; font-weight:700; }}
  .card .l {{ font-size:12px; color:#555; }}
  table {{ border-collapse:collapse; width:100%; margin-top:12px; font-size:13px; }}
  th,td {{ border-bottom:1px solid #e2e6ea; padding:6px 8px; text-align:left; vertical-align:top; }}
  th {{ background:#fafbfc; position:sticky; top:0; }}
  td.num {{ text-align:right; white-space:nowrap; }}
  tr.dup {{ color:#999; }}
  .wrap {{ max-width:100%; overflow-x:auto; }}
</style></head>
<body>
<h1>파일 정리 리포트</h1>
<p>모드: <b>{mode}</b> · 출력 폴더: <code>{html.escape(str(result.output_dir))}</code></p>
<div class="cards">
  <div class="card"><div class="v">{n_files}</div><div class="l">전체 파일</div></div>
  <div class="card"><div class="v">{n_dup}</div><div class="l">중복본</div></div>
  <div class="card"><div class="v">{_human(result.wasted_bytes)}</div><div class="l">중복으로 낭비된 용량</div></div>
  <div class="card"><div class="v">{len(counts)}</div><div class="l">분류 카테고리 수</div></div>
</div>
<h2>카테고리별 파일 수</h2>
<div class="wrap"><table><thead><tr><th>카테고리</th><th>개수</th></tr></thead><tbody>{cat_rows}</tbody></table></div>
<h2>파일 상세</h2>
<div class="wrap"><table><thead>
<tr><th>원본경로</th><th>종류</th><th>크기</th><th>분류</th><th>점수</th><th>근거키워드</th><th>비고</th></tr>
</thead><tbody>{''.join(rows)}</tbody></table></div>
</body></html>"""
    path.write_text(doc, encoding="utf-8")
