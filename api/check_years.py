"""연도별 정상 수집 점검.

각 오퍼레이션 × 각 연도(기본 2018~올해)의 한 달(기본 1월)을 전체 페이지까지 받아
  - resultCode 00 응답
  - 행 수 > 0
  - 받은 행 수 == totalCount
를 확인하고, 받은 자료를 data/api_sample/{endpoint}_{yyyymm}.csv, 첫 페이지 원문을 .xml로 저장한다.
올해는 자료가 있는 가장 최근 달도 찾아서 함께 점검한다.

    python api/check_years.py                    # 기본 표본 코드
    python api/check_years.py --month 06 --start-year 2018
"""
from __future__ import annotations

import argparse
import sys
from datetime import date
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from api.hira_msup import ENDPOINTS, HiraApiError, fetch_month  # noqa: E402

SAMPLE_CODES = {"cmpn": "100701ACH", "meft": "117", "atc3": "A07B", "atc4": "A02AA"}
SAMPLE_DIR = Path(__file__).with_name("sample")


def check_one(endpoint: str, code: str, ym: str, save: bool = True) -> dict:
    raw: list[bytes] = []
    row = {"endpoint": endpoint, "code": code, "diagYm": ym}
    try:
        df = fetch_month(endpoint, code, ym, raw_sink=raw)
    except HiraApiError as e:
        return {**row, "rows": 0, "totalCount": None, "ok": False, "note": str(e)[:150]}
    total = df.attrs["total_count"]
    ok = len(df) > 0 and len(df) == total
    note = "" if ok else ("자료 없음" if len(df) == 0 else f"건수 불일치 {len(df)}/{total}")
    if save and len(df):
        df.to_csv(SAMPLE_DIR / f"{endpoint}_{ym}.csv", index=False, encoding="utf-8-sig")
        (SAMPLE_DIR / f"{endpoint}_{ym}_p1.xml").write_bytes(raw[0])
    if len(df):
        row.update(qty_sum=df["totUseQty"].sum(), amt_sum=df["msupUseAmt"].sum(),
                   n_sick=df["st3SickSym"].nunique(), insup=",".join(sorted(df["insupTpCd"].unique())))
    return {**row, "rows": len(df), "totalCount": total, "ok": ok, "note": note}


def latest_month(endpoint: str, code: str, year: int) -> str | None:
    """해당 연도에서 자료가 있는 가장 늦은 달(12월부터 거꾸로)."""
    last = 12 if year < date.today().year else date.today().month
    for m in range(last, 0, -1):
        ym = f"{year}{m:02d}"
        try:
            if len(fetch_month(endpoint, code, ym)):
                return ym
        except HiraApiError:
            pass
    return None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--start-year", type=int, default=2018)
    ap.add_argument("--end-year", type=int, default=date.today().year)
    ap.add_argument("--month", default="01")
    a = ap.parse_args()
    SAMPLE_DIR.mkdir(exist_ok=True)

    rows = []
    for ep in ENDPOINTS:
        code = SAMPLE_CODES[ep]
        for y in range(a.start_year, a.end_year + 1):
            r = check_one(ep, code, f"{y}{a.month}")
            print(r, flush=True)
            rows.append(r)
        lm = latest_month(ep, code, a.end_year)
        if lm and lm != f"{a.end_year}{a.month}":
            r = check_one(ep, code, lm)
            r["note"] = (r["note"] + " 최근월").strip()
            print(r, flush=True)
            rows.append(r)

    res = pd.DataFrame(rows)
    res.to_csv(SAMPLE_DIR / "check_summary.csv", index=False, encoding="utf-8-sig")
    print()
    print(res[["endpoint", "code", "diagYm", "rows", "totalCount", "ok", "note"]].to_string(index=False))


if __name__ == "__main__":
    main()
