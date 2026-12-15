"""0단계 S6: 사용량 CSV(2018~2025) -> 성분4자리 x 월 집계.

출력: data/processed/usage_c4_month.parquet
  ym(YYYYMM int), c4(str 4자리), qty(PRSCRPTN_TOT_USE 합), amt, cnt, pat, n_rows
"""
from pathlib import Path
import duckdb

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data/processed"
OUT.mkdir(parents=True, exist_ok=True)

files = sorted(str(p) for p in (ROOT / "data/usage").glob("cmpn_stat_*/MEDICINE_*.csv"))
assert len(files) == 96, len(files)

con = duckdb.connect()
con.execute(f"""
COPY (
  SELECT CAST(STD_YYYYMM AS INT) AS ym,
         lpad(CAST(WK_COMPN_4 AS VARCHAR), 4, '0') AS c4,
         SUM(PRSCRPTN_TOT_USE) AS qty,
         SUM(PRSCRPTN_AMT)     AS amt,
         SUM(PRSCRPTN_TNDN_CNT) AS cnt,
         SUM(PATIENT_CNT)      AS pat,
         COUNT(*)              AS n_rows,
         SUM(CASE WHEN PRSCRPTN_TOT_USE IS NULL THEN 1 ELSE 0 END) AS n_null_qty
  FROM read_csv({files!r}, union_by_name=true,
                types={{'WK_COMPN_4':'VARCHAR','STD_YYYYMM':'VARCHAR'}})
  GROUP BY 1, 2
) TO '{OUT / "usage_c4_month.parquet"}' (FORMAT parquet)
""")
print(con.sql(f"""select count(*) n, count(distinct c4) c4s, count(distinct ym) n_months,
  sum(n_null_qty) null_qty from '{OUT / "usage_c4_month.parquet"}'""").df())
