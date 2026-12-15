"""3단계 1: 성분 × 월 패널과 라벨 (docs/stage3_design.md "분석 단위와 라벨")

급여목록은 원본(data/benefit/)을 직접 읽는다: 2018.01~2021.12 월별 엑셀 48개 + 2022.01~2025.12 월별 parquet 2개.
(0단계 benefit_long은 2018~2021이 스냅샷 6개뿐이라 쓰지 않는다. 0단계 산출물에서는 성분의 고정 정보
 - 대표 약효군, ATC L2, 할당불확실, 다중 소속 - 만 가져온다.)

예측 시점 t = t월 말. 그때까지 알 수 있는 것: t월 급여목록, t월까지의 공급부족 보고, t-3월까지의 사용량(3개월 시차).
라벨 y3 = t+1 ~ t+3월에 새 공급부족 보고가 있으면 1 (민감도 y6 = t+1 ~ t+6월).
대상: 그달 급여목록에 있는 성분, 대표 약효군 999 제외, 진행 중(t-5 ~ t월에 유효 보고) 제외.
기간: 2018.01 ~ 2025.12 (본 분석은 2022.01부터, 2018~2021은 기간 확장 민감도용).

산출 (data/processed/stage3/)
  products_month.parquet  제품 × 월: 성분, 9자리 코드, 제형, 투여, 업체, 상한금액, 전문/일반
  panel.parquet           성분 × 월: 업체 수, 품목 수, 공개 상태(그달), 전환, 라벨, 진행 중 여부, 묶음
  events.parquet          유효 보고 성분-월 (2012.12~ 전체 이력), new 여부
"""
import re
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data/processed/stage3"
OUT.mkdir(parents=True, exist_ok=True)
NEW_GAP, ONGOING = 6, 6
START, END = pd.Timestamp("2018-01-01"), pd.Timestamp("2025-12-01")
RESP = ["222", "229", "114", "141"]
CHRONIC = ["214", "218", "219", "396"]
COLS = ["투여", "주성분코드", "제품코드", "업체명", "상한금액", "전일"]


def mi(ds):
    """월 번호 (연*12+월) -> 개월 차 계산용"""
    return ds.dt.year * 12 + ds.dt.month


# ---------------------------------------------------------------- 급여목록 원본
def products_month():
    f = OUT / "products_month.parquet"
    if f.exists():
        return pd.read_parquet(f)
    frames = []
    for fx in sorted((ROOT / "data/benefit").glob("*.xlsx")):
        y, m, _ = re.search(r"\((\d{4})\.(\d{1,2})\.(\d{1,2})", fx.name).groups()
        x = pd.read_excel(fx, dtype=str)
        x.columns = [str(c).strip() for c in x.columns]
        x = x[[c for c in COLS if c in x.columns]].copy()
        x["ds"] = pd.Timestamp(int(y), int(m), 1)
        frames.append(x)
        print("  ", fx.name[:60], len(x), flush=True)
    for fp in sorted((ROOT / "data/benefit").glob("benefit_snapshot_table_*.parquet")):
        x = pd.read_parquet(fp, columns=COLS + ["기준일자"])
        ds = pd.to_datetime(x["기준일자"]).dt.to_period("M").dt.to_timestamp()
        x = x.drop(columns="기준일자").astype(str)
        x["ds"] = ds
        frames.append(x)
    x = pd.concat(frames, ignore_index=True)
    x["prod"] = x["제품코드"].astype(str).str.strip()
    x["c9"] = x["주성분코드"].astype(str).str.strip().str.upper()
    # 성분 머리행 제거는 제품코드(숫자)로. 주성분코드는 영문이 섞이므로 7번째 자리(투여경로)만 영문으로 확인
    # (2026-12-07 수정: 이전 규칙 \d{6}[A-D][A-Z0-9]{2}는 함량 자리가 영문인 코드를 버렸음)
    x = x[x["prod"].str.fullmatch(r"\d+") & x["c9"].str.fullmatch(r"[0-9A-Z]{6}[A-E][0-9A-Z]{2}")]
    out = pd.DataFrame({"ds": x["ds"], "prod": x["prod"], "c9": x["c9"], "c4": x["c9"].str[:4],
                        "form": x["c9"].str[7:9], "route": x["투여"].astype(str).str.strip(),
                        "firm": x["업체명"].astype(str).str.strip(),
                        "price": pd.to_numeric(x["상한금액"], errors="coerce"),
                        "otc": x["전일"].astype(str).str.strip().eq("일반")})
    out = out.drop_duplicates(["ds", "prod", "c9"])
    n_month = out.groupby("ds").size()
    assert len(n_month) == 96 and n_month.index.min() == START and n_month.index.max() == END, n_month.index
    out.to_parquet(f, index=False)
    return out


# ---------------------------------------------------------------- 라벨 원천
def events():
    import stage3_labels as L          # 연결 함수(6가지 경로)를 그대로 쓴다
    d = pd.read_parquet(ROOT / "data/shortage/supply_lack.parquet").drop_duplicates().reset_index(drop=True)
    d["rm"] = L.date(d["REPORT_DATE"]).dt.to_period("M").dt.to_timestamp()
    d = d[~d["REPORT_PGS_CODE"].isin(L.DROP_STATUS) & d["rm"].notna()]
    d["c4"] = [L.link(i, e, n)[0] for i, e, n in zip(d["ITEM_SEQ"], d["EDI_CODE"], d["ITEM_NAME"])]
    e = d.explode("c4").dropna(subset=["c4"])[["c4", "rm"]].drop_duplicates().sort_values(["c4", "rm"])
    gap = mi(e["rm"]) - mi(e.groupby("c4")["rm"].shift())
    e["new"] = gap.isna() | (gap > NEW_GAP)
    return e.reset_index(drop=True)


def window_any(keys, t_mi, ev, lo, hi):
    """(c4, t)마다 ev(c4, m)에 t+lo <= m <= t+hi 인 행이 있는지"""
    s = set(zip(ev["c4"], mi(ev["rm"])))
    out = np.zeros(len(keys), bool)
    for k in range(lo, hi + 1):
        out |= np.fromiter(((c, t + k) in s for c, t in zip(keys, t_mi)), bool, len(keys))
    return out


# ---------------------------------------------------------------- 패널
def main():
    pm = products_month()
    print("제품-월", len(pm), "| 월", pm["ds"].nunique())
    u = pm.groupby(["c4", "ds"]).agg(nf=("firm", "nunique"), npd=("prod", "nunique"),
                                     route=("route", lambda s: s.value_counts().index[0])).reset_index()
    # 공개 상태: 그달 사용량 통계에 있으면 공개, 없으면 업체 ≤2 비공개 / ≥3 업체 3개 이상 미공개 (0단계 정의)
    us = pd.read_parquet(ROOT / "data/processed/usage_c4_month.parquet", columns=["ym", "c4", "qty"])
    us["ds"] = pd.to_datetime(us["ym"].astype(str), format="%Y%m")
    pub = set(zip(us.loc[us["qty"].notna(), "c4"], us.loc[us["qty"].notna(), "ds"]))
    u["status"] = np.where([(c, d) in pub for c, d in zip(u["c4"], u["ds"])], "public",
                           np.where(u["nf"] <= 2, "nonpublic", "missing_ge3"))
    u = u.sort_values(["c4", "ds"]).reset_index(drop=True)
    prev = u.groupby("c4")["status"].shift()
    consec = (mi(u["ds"]) - mi(u.groupby("c4")["ds"].shift())) == 1
    u["trans"] = np.where(consec & prev.notna() & (prev != u["status"]), prev.astype(str) + "->" + u["status"], "")

    rep = pd.read_parquet(ROOT / "data/processed/map_c4_rep.parquet",
                          columns=["c4", "rep_cls", "atc_l2", "alloc_uncertain", "multi_nonminor"])
    n0 = u["c4"].nunique()
    u = u.merge(rep, on="c4", how="inner")
    print("0단계 대응표에 없는 성분(제외):", n0 - u["c4"].nunique())
    u = u[u["rep_cls"] != "999"].reset_index(drop=True)

    ev = events()
    ev.to_parquet(OUT / "events.parquet", index=False)
    keys, t = u["c4"].values, mi(u["ds"]).values
    new = ev[ev["new"]]
    u["y3"] = window_any(keys, t, new, 1, 3)
    u["y6"] = window_any(keys, t, new, 1, 6)
    u["ongoing"] = window_any(keys, t, ev, -(ONGOING - 1), 0)
    u["mono"] = np.where(u["nf"] <= 2, "독과점", "경쟁")
    u["bundle1"] = np.select([u["rep_cls"].isin(RESP) | u["rep_cls"].str.startswith("61"), u["rep_cls"].isin(CHRONIC)],
                             ["호흡기·감염", "만성질환"], "기타")
    u["route3"] = u["route"].where(u["route"].isin(["내복", "주사", "외용"]), "기타")
    u.to_parquet(OUT / "panel.parquet", index=False)

    v = u[~u["ongoing"]]
    print("패널", len(u), "성분-월 (성분", u["c4"].nunique(), ") | 진행 중 제외", int(u["ongoing"].sum()), "| 대상", len(v))
    print("월별 성분 수: 최소", u.groupby("ds").size().min(), "최대", u.groupby("ds").size().max())
    print("공개 상태:", u["status"].value_counts().to_dict(), "| 전환:", u.loc[u["trans"] != "", "trans"].value_counts().to_dict())
    print("유효 보고 성분-월", len(ev), "| 새 보고", int(ev["new"].sum()))
    for name, (a, z) in {"2018.01~2021.12": ("2018-01-01", "2021-12-01"), "학습 2022.01~2023.06": ("2022-01-01", "2023-06-01"),
                         "검증 2023.07~2023.12": ("2023-07-01", "2023-12-01"),
                         "시험 2024.01~2025.12": ("2024-01-01", "2025-12-01")}.items():
        s = v[v["ds"].between(a, z)]
        print(f"  {name}: 성분-월 {len(s)}, y3 양성 {int(s['y3'].sum())} (성분 {s.loc[s['y3'], 'c4'].nunique()}),"
              f" 기저율 {s['y3'].mean():.4f} | y6 양성 {int(s['y6'].sum())}")


if __name__ == "__main__":
    main()
