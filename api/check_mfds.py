"""식약처 목록 API 정상 수집 점검.

API마다 전체 목록을 받아
  - 받은 행 수 == totalCount
  - 중복 키 행 수
  - 날짜 열 기준 연도별 건수(2018~), 날짜 비어 있는 행 수
를 확인하고 data/api_sample/mfds_{이름}.csv 와 data/api_sample/mfds_check_*.csv 로 저장한다.
stop·lack은 data/shortage/에 이미 받아 둔 파일과 행 수도 비교한다.

    python api/check_mfds.py                 # 전부
    python api/check_mfds.py admin rare
"""
from __future__ import annotations

import sys
from datetime import date
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from api.mfds import SERVICES, MfdsApiError, fetch_all  # noqa: E402

SAMPLE_DIR = Path(__file__).with_name("sample")
OLD = {"stop": ROOT / "data/shortage/supply_stop.parquet", "lack": ROOT / "data/shortage/supply_lack.parquet"}
START_YEAR = 2018


def main(names: list[str]) -> None:
    SAMPLE_DIR.mkdir(exist_ok=True)
    years = list(range(START_YEAR, date.today().year + 1))
    summary, by_year = [], {}
    for name in names:
        svc = SERVICES[name]
        try:
            df = fetch_all(name)
        except MfdsApiError as e:
            summary.append({"name": name, "ok": False, "note": str(e)[:150]})
            continue
        df.to_csv(SAMPLE_DIR / f"mfds_{name}.csv", index=False, encoding="utf-8-sig")
        total = df.attrs["total_count"]
        keys = [c for c in svc.key_cols if c in df] or list(df.columns)
        dup = int(df.duplicated(keys).sum())
        yr = pd.to_numeric(df[svc.date_col].str[:4], errors="coerce") if svc.date_col in df else pd.Series(dtype=float)
        cnt = yr.value_counts()
        by_year[name] = [int(cnt.get(y, 0)) for y in years]
        row = {"name": name, "desc": svc.desc, "rows": len(df), "totalCount": total,
               "dup_keys": dup, "date_col": svc.date_col, "date_missing": int(yr.isna().sum()),
               "min_date": df[svc.date_col].dropna().min() if svc.date_col in df else None,
               "max_date": df[svc.date_col].dropna().max() if svc.date_col in df else None,
               "n_cols": df.shape[1]}
        if name in OLD and OLD[name].exists():
            row["old_rows"] = len(pd.read_parquet(OLD[name]))
        row["ok"] = len(df) == total and len(df) > 0
        summary.append(row)

    s = pd.DataFrame(summary)
    y = pd.DataFrame(by_year, index=years).T
    y.index.name = "name"
    s.to_csv(SAMPLE_DIR / "mfds_check_summary.csv", index=False, encoding="utf-8-sig")
    y.to_csv(SAMPLE_DIR / "mfds_check_by_year.csv", encoding="utf-8-sig")
    print(s.to_string(index=False))
    print("\n연도별 건수(날짜 열 기준)")
    print(y.to_string())


if __name__ == "__main__":
    main(sys.argv[1:] or list(SERVICES))
