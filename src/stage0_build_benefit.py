"""0단계 S1: 급여목록(2018~2025) 통합 -> benefit_long.parquet

열: snap, year, route(투여), cls(정제 약효분류: 품목별 최신 스냅샷 값 소급), cls_asis(스냅샷 원값), cls_snap,
    c9, c4, prod(제품코드), firm, name(주성분명), atc_l2(품목 기준 2026 마스터, 없으면 9자리 최빈), atc_src
- 2018~2021: 월별 xlsx 48개, 2022~2025: 월별 parquet 2개 (2026-12-07부터 월별 전체 96개 시점. 이전 판은 엑셀 6개 시점)
- 성분 헤더행(제품코드 칸이 숫자가 아닌 행) 제거
- 분류가 비면 식약분류로 보완
"""
from pathlib import Path
import re
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
BEN = ROOT / "data/benefit"
OUT = ROOT / "data/processed"
OUT.mkdir(parents=True, exist_ok=True)

KEEP = ["투여", "분류", "주성분코드", "제품코드", "업체명", "주성분명", "식약분류"]


def snap_from_name(name: str) -> str:
    y, m, d = re.search(r"\((\d{4})\.(\d{1,2})\.(\d{1,2})\.?\)", name).groups()
    return f"{y}-{int(m):02d}-{int(d):02d}"


frames = []
for f in sorted(BEN.glob("*.xlsx")):
    x = pd.read_excel(f, header=0, dtype=str)
    x.columns = [str(c).strip() for c in x.columns]
    if "분류" not in x.columns and "식약분류" in x.columns:
        x = x.rename(columns={"식약분류": "분류"})
    assert {"분류", "주성분코드", "제품코드"} <= set(x.columns), (f.name, x.columns)
    # 주성분명: 헤더행의 제품코드 칸에 들어 있음 -> 9자리별로 전파
    hdr = x[~x["제품코드"].fillna("").str.strip().str.fullmatch(r"\d+")]
    name_map = hdr.dropna(subset=["주성분코드"]).groupby("주성분코드")["제품코드"].first()
    x = x[x["제품코드"].fillna("").str.strip().str.fullmatch(r"\d+")].copy()
    x["주성분명"] = x["주성분코드"].map(name_map)
    x["식약분류"] = None
    x["기준일자"] = snap_from_name(f.name)
    frames.append(x[KEEP + ["기준일자"]])
    print(f.name, len(x))

for f in sorted(BEN.glob("benefit_snapshot_table_*.parquet")):
    x = pd.read_parquet(f).astype({"분류": "float", "식약분류": "float"})
    x = x[x["제품코드"].fillna("").astype(str).str.strip().str.fullmatch(r"\d+")]
    frames.append(x[KEEP + ["기준일자"]].astype({"분류": str, "식약분류": str}))
    print(f.name, len(x))

d = pd.concat(frames, ignore_index=True)


def to_cls(s: pd.Series) -> pd.Series:
    s = s.astype(str).str.strip().str.replace(r"\.0$", "", regex=True)
    return s.where(s.str.fullmatch(r"\d{3}"))


d["cls"] = to_cls(d["분류"]).fillna(to_cls(d["식약분류"]))
d["c9"] = d["주성분코드"].astype(str).str.strip().str.upper()
# 주성분코드: 9자리 영문·숫자, 7번째 자리는 투여경로 영문. 함량 자리(5~6)에도 영문이 올 수 있다(2026-12-07 수정,
# 이전 규칙 \d{6}[A-D][A-Z0-9]{2}는 성분 5300 점안제 등을 버렸음). 성분 머리행은 위에서 제품코드로 이미 걸렀다.
d = d[d["c9"].str.fullmatch(r"[0-9A-Z]{6}[A-E][0-9A-Z]{2}")]
out = pd.DataFrame({
    "snap": d["기준일자"].astype(str).str[:10],
    "route": d["투여"].astype(str).str.strip(),
    "cls": d["cls"],
    "c9": d["c9"],
    "c4": d["c9"].str[:4],
    "prod": d["제품코드"].astype(str).str.strip(),
    "firm": d["업체명"].astype(str).str.strip(),
    "name": d["주성분명"].astype(str).str.strip(),
})
out["year"] = out["snap"].str[:4].astype(int)

# ---------- 분류군 번호 정제 (2026-12-04 사용자 규칙) ----------
# 1) 행 단위: 분류 -> (없으면) 식약분류  [위 to_cls 처리]
# 2) 같은 품목코드는 가장 최근 스냅샷의 분류번호를 전 기간에 소급 적용
out["cls_asis"] = out["cls"]
latest = out.sort_values("snap").groupby("prod")[["snap", "cls"]].last()
out["cls"] = out["prod"].map(latest["cls"])
out["cls_snap"] = out["prod"].map(latest["snap"])
print("분류가 바뀐 품목(as-is 기준):", int(out.groupby("prod")["cls_asis"].nunique().gt(1).sum()),
      "| 소급으로 값이 바뀐 행:", int((out["cls"] != out["cls_asis"]).sum()))

# 3) ATC L2: 품목코드 -> 2026 마스터(제품코드(개정후))의 ATC (단일 최신 시점)
#    연결 안 되는 품목은 9자리 성분코드(일반명코드) 기준 최빈 ATC로 보완
dm = pd.read_parquet(ROOT / "data/dim_drug_code_map_26.parquet",
                     columns=["제품코드(개정후)", "일반명코드(성분명코드)", "국제표준코드(ATC코드)"])
dm.columns = ["prod", "c9", "atc"]
dm["atc"] = dm["atc"].astype(str).str.strip().str.upper()
dm = dm[dm["atc"].str.fullmatch(r"[A-Z]\d{2}.*")]
dm["atc_l2"] = dm["atc"].str[:3]


pm = dm.dropna(subset=["prod"]).copy()
pm["prod"] = pm["prod"].astype("int64").astype(str)
atc_prod = pm.groupby("prod")["atc_l2"].agg(lambda s: s.value_counts().index[0])
cm = dm.dropna(subset=["c9"]).copy()
cm["c9"] = cm["c9"].astype(str).str.strip().str.upper()
atc_c9 = cm.groupby("c9")["atc_l2"].agg(lambda s: s.value_counts().index[0])
out["atc_l2"] = out["prod"].map(atc_prod)
out["atc_src"] = np.where(out["atc_l2"].notna(), "prod", None)
fill = out["atc_l2"].isna()
out.loc[fill, "atc_l2"] = out.loc[fill, "c9"].map(atc_c9)
out.loc[fill & out["atc_l2"].notna(), "atc_src"] = "c9"
pr = out.drop_duplicates("prod")
print("ATC L2 출처(품목 기준):", pr["atc_src"].fillna("없음").value_counts().to_dict())
print("rows", len(out), "cls null", out["cls"].isna().sum())
print(out.groupby("year").agg(snaps=("snap", "nunique"), prods=("prod", "nunique"),
                              c4=("c4", "nunique"), cls=("cls", "nunique")))
out.to_parquet(OUT / "benefit_long.parquet", index=False)
