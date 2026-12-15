"""3-2단계 실행 전 점검 (docs/stage3_2_design.md 9절, 1~7)

1 라벨: 수정 4자리 평가 라벨(R5-3)과 3-1단계 비교, 4자리 새 공급부족 → 9자리 코드 연결률
2 9자리 대상과 기저율: 구간별 코드-월 수, 양성 수, 기저율 (주 학습 라벨: 4자리 새 사건이 이어진 9자리 코드)
3 업체 수 구간별 공급부족 비율: 학습 구간(2022.01~2023.10), 세 단위(9자리 / 4자리+투여경로+제형 / 4자리)
4 비고 칸: 2022~2025 채워진 비율, 분류 규칙으로 나뉘는 비율, 목록 달보다 뒤 날짜가 적힌 문구
5 복합제·신약 연결률: 급여 제품코드 → 표준코드 대응표 → 품목기준코드 → 허가정보
6 처방 통계 결측: 9자리 코드-월 중 그 4자리 성분의 처방 통계(t-3월)가 빈칸인 비율
7 검정력: 3-1단계 수정 라벨 재채점의 짝지은 차이 신뢰구간 폭으로 가를 수 있는 최소 차이 어림
산출: data/processed/stage3_2/precheck_*.csv, 표준출력
"""
import sys, re, glob
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data/processed/stage3_2"
R5 = ROOT / "data/processed/revision/r5/stage3"
pd.set_option("display.width", 250)
mi = lambda ds: ds.dt.year * 12 + ds.dt.month
FIX = {"2024000098": None, "2026000041": None, "2026000043": None, "2022000144": "5420"}
MANUAL_C9 = {"2019000025": "160102ATB"}
SPLITS = {"학습(시험용) 2022.01~2023.10": ("2022-01-01", "2023-10-01"), "검증 2023.07~2023.12": ("2023-07-01", "2023-12-01"),
          "시험 2024.01~2025.12": ("2024-01-01", "2025-12-01")}


def bins(n):
    return pd.cut(n, [0, 1, 2, 3, 5, np.inf], labels=["1", "2", "3", "4~5", "6+"])


def window(keys, t, ev_keys, ev_m, lo, hi):
    s = set(zip(ev_keys, ev_m))
    out = np.zeros(len(keys), bool)
    for k in range(lo, hi + 1):
        out |= np.fromiter(((c, m + k) in s for c, m in zip(keys, t)), bool, len(keys))
    return out


def main():
    pm = pd.read_parquet(ROOT / "data/processed/stage3/products_month.parquet")
    pm = pm[pm["ds"] >= "2021-01-01"].copy()
    pm["c4"] = pm["c4"].astype(str)
    pm["p8"] = pm["prod"].astype(str).str[:8]
    rep = pd.read_parquet(ROOT / "data/processed/map_c4_rep.parquet", columns=["c4", "rep_cls"])
    rep["c4"] = rep["c4"].astype(str)

    # ------------------------------------------------ 1 라벨
    print("\n== 1. 라벨")
    ev = pd.read_parquet(R5 / "events.parquet")                     # 수정 4자리 사건
    ev["c4"] = ev["c4"].astype(str)
    p_old = pd.read_parquet(ROOT / "data/processed/stage3/features.parquet", columns=["c4", "ds", "y3", "ongoing"])
    p_new = pd.read_parquet(R5 / "features.parquet", columns=["c4", "ds", "y3", "ongoing", "nf"])
    for nm, (a, z) in SPLITS.items():
        o = p_old[p_old["ds"].between(a, z) & ~p_old["ongoing"]]
        n = p_new[p_new["ds"].between(a, z) & ~p_new["ongoing"]]
        print(f"  {nm}: 4자리 양성 3-1 {int(o['y3'].sum())} → 수정 {int(n['y3'].sum())} | 대상 {len(o)} → {len(n)}")
    s = pd.read_csv(ROOT / "data/shortage/supply_lack_c4_2018.csv", dtype=str)
    s = s[s["valid"] == "True"].copy()
    s["c4"] = [FIX.get(q, c) if q in FIX else c for q, c in zip(s["report_seq"], s["c4"])]
    s = s[s["c4"].notna()]
    s["rm"] = pd.to_datetime(s["report_month"])
    dm = pd.read_parquet(ROOT / "data/dim_drug_code_map_26.parquet", columns=["품목기준코드", "일반명코드(성분명코드)"])
    dm = dm.dropna().astype(str).drop_duplicates()
    gen = dm.groupby("품목기준코드")["일반명코드(성분명코드)"].apply(lambda x: set(v.strip().upper() for v in x))
    pm_all = pd.read_parquet(ROOT / "data/processed/stage3/products_month.parquet", columns=["ds", "prod", "c9", "c4"])
    pm_all["p8"] = pm_all["prod"].astype(str).str[:8]
    by_p8 = pm_all.groupby("p8")
    rows = []
    for _, r in s.iterrows():
        c9s, how = set(), ""
        p8s = {e.strip()[3:11] for e in str(r["edi_code"]).split(",") if len(e.strip()) >= 11}
        h = pm_all[pm_all["p8"].isin(p8s) & (pm_all["c4"].astype(str) == r["c4"])]
        if len(h):
            near = h.loc[(mi(h["ds"]) - mi(pd.Series([r["rm"]] * len(h), index=h.index))).abs().idxmin(), "ds"]
            c9s, how = set(h.loc[h["ds"] == near, "c9"]), "표준코드 앞 8자리"
        if not c9s and r["item_seq"] in gen.index:
            c9s = {c for c in gen[r["item_seq"]] if c.startswith(r["c4"])}
            how = "품목기준코드 → 일반명코드" if c9s else ""
        if not c9s and r["report_seq"] in MANUAL_C9:
            c9s, how = {MANUAL_C9[r["report_seq"]]}, "수동"
        rows.append(dict(report_seq=r["report_seq"], c4=r["c4"], rm=r["rm"], c9s=sorted(c9s), how=how or "못 찾음"))
    lk = pd.DataFrame(rows)
    lk.to_csv(OUT / "precheck_report_c9.csv", index=False)
    ev_new = ev[ev["new"]]
    m = ev_new.merge(lk, left_on=["c4", "rm"], right_on=["c4", "rm"], how="left")
    g = m.groupby(["c4", "rm"])["c9s"].apply(lambda x: sorted(set(c for l in x.dropna() for c in l)))
    e22 = g[g.index.get_level_values("rm") >= "2021-10-01"]
    print(f"  4자리 새 사건(2021.10~): {len(e22)} | 9자리로 이어진 사건 {int((e22.str.len() > 0).sum())}"
          f" | 사건당 9자리 코드 수 평균 {e22.str.len().mean():.2f}, 최대 {e22.str.len().max()}")
    print("  보고별 연결 경로:", lk["how"].value_counts().to_dict())
    print("  9자리를 못 찾은 4자리 사건:", e22[e22.str.len() == 0].index.tolist())
    ev9 = pd.DataFrame([(c9, rm) for (c4, rm), l in g.items() for c9 in l], columns=["c9", "rm"])

    # ------------------------------------------------ 2 9자리 대상과 기저율
    print("\n== 2. 9자리 대상과 기저율 (주 학습 라벨)")
    q = pm[(pm["price"] > 0) & (pm["ds"] >= "2022-01-01")]
    u9 = q.groupby(["c9", "ds"]).agg(c4=("c4", "first"), nf=("firm", "nunique"), npd=("prod", "nunique")).reset_index()
    u9 = u9.merge(rep, on="c4", how="left")
    u9 = u9[u9["rep_cls"].astype(str) != "999"]
    ong = p_new[["c4", "ds", "ongoing", "y3"]].rename(columns={"y3": "y3_c4"})
    ong["c4"] = ong["c4"].astype(str)
    u9 = u9.merge(ong, on=["c4", "ds"], how="left")
    u9["ongoing"] = u9["ongoing"].fillna(False).astype(bool)
    u9 = u9[~u9["ongoing"]].copy()
    u9["y3"] = window(u9["c9"].values, mi(u9["ds"]).values, ev9["c9"].values, mi(ev9["rm"]).values, 1, 3)
    out2 = []
    for nm, (a, z) in SPLITS.items():
        x = u9[u9["ds"].between(a, z)]
        c4x = p_new[p_new["ds"].between(a, z) & ~p_new["ongoing"]]
        out2.append(dict(구간=nm, 코드월=len(x), 월평균코드=round(x.groupby("ds").size().mean()), 양성=int(x["y3"].sum()),
                         양성코드=x.loc[x["y3"], "c9"].nunique(), 기저율=round(x["y3"].mean() * 100, 3),
                         성분월_4자리=len(c4x), 양성_4자리=int(c4x["y3"].sum()), 기저율_4자리=round(c4x["y3"].mean() * 100, 3)))
    out2 = pd.DataFrame(out2)
    print(out2.to_string(index=False))
    out2.to_csv(OUT / "precheck_2_base.csv", index=False)
    # 4자리 양성인데 그 성분의 9자리 코드가 하나도 양성이 아닌 행 (연결 누락)
    chk = u9.groupby(["c4", "ds"]).agg(any9=("y3", "any"), y4=("y3_c4", "first")).reset_index()
    print("  4자리 양성 성분-월 중 9자리 양성이 하나도 없는 것:", int((chk["y4"].fillna(False) & ~chk["any9"]).sum()),
          "/", int(chk["y4"].fillna(False).sum()))

    # ------------------------------------------------ 3 업체 수 구간별
    print("\n== 3. 업체 수 구간별 새 공급부족 비율 (학습 2022.01~2023.10, 진행 중 제외)")
    a, z = SPLITS["학습(시험용) 2022.01~2023.10"]
    t9 = u9[u9["ds"].between(a, z)].copy()
    t9["unit"] = t9["c9"].str[:4] + t9["c9"].str[6] + t9["c9"].str[7:9]
    qq = q[q["ds"].between(a, z)].copy()
    qq["unit"] = qq["c9"].str[:4] + qq["c9"].str[6] + qq["c9"].str[7:9]
    nf_u = qq.groupby(["unit", "ds"])["firm"].nunique().rename("nf_u")
    tu = t9.groupby(["unit", "ds"]).agg(y3=("y3", "any")).join(nf_u).reset_index()
    t4 = p_new[p_new["ds"].between(a, z) & ~p_new["ongoing"]]
    res = []
    for nm, d, nf in [("9자리 코드", t9, "nf"), ("4자리+투여경로+제형", tu, "nf_u"), ("4자리 성분", t4, "nf")]:
        r = d.groupby(bins(d[nf]), observed=False)["y3"].agg(["size", "sum", "mean"])
        r["mean"] = (r["mean"] * 100).round(2)
        r.columns = [f"{nm} 행", f"{nm} 양성", f"{nm} 비율%"]
        res.append(r)
    res = pd.concat(res, axis=1)
    res.index.name = "업체 수"
    print(res.to_string())
    res.to_csv(OUT / "precheck_3_firms.csv")

    # ------------------------------------------------ 4 비고 칸
    print("\n== 4. 비고 칸 (2022~2025 월별 급여목록)")
    b = pd.concat([pd.read_parquet(f, columns=["제품코드", "주성분코드", "비고", "목록정비전코드", "기준일자", "상한금액"])
                   for f in sorted(glob.glob(str(ROOT / "data/benefit/benefit_snapshot_table_*.parquet")))])
    b["비고"] = b["비고"].fillna("").astype(str).str.strip()
    b = b[b["제품코드"].astype(str).str.fullmatch(r"\d+")]
    nz = b[b["비고"] != ""]
    rules = [("산정불가", r"산정불가"), ("급여정지·중지", r"급여정지|급여중지"), ("집행정지", r"집행정지"),
             ("예정 금액(날짜+원)", r"\d+\.\s*\d+\.\s*\d+\.?\s*,?\s*[\d,]+\s*원"), ("삭제", r"삭제"),
             ("등재·변경", r"등재|변경|양도|양수")]
    lab = pd.Series("기타", index=nz.index)
    for name, pat in reversed(rules):
        lab[nz["비고"].str.contains(pat, regex=True)] = name
    print(f"  제품-월 {len(b):,} | 비고 있음 {len(nz):,} ({len(nz) / len(b):.1%})")
    vc = lab.value_counts()
    print("  분류:", vc.to_dict(), f"| 규칙으로 나뉜 비율 {(lab != '기타').mean():.1%}")
    print("  기타 예:", nz.loc[lab == "기타", "비고"].value_counts().head(8).to_dict())
    # 날짜 파싱: yy.m.d 또는 yyyy.m.d
    def first_date(t):
        mt = re.search(r"(\d{2,4})\.\s*(\d{1,2})\.\s*(\d{1,2})", t)
        if not mt:
            return pd.NaT
        y = int(mt.group(1)); y = y + 2000 if y < 100 else y
        try:
            return pd.Timestamp(y, int(mt.group(2)), int(mt.group(3)))
        except ValueError:
            return pd.NaT
    d = nz["비고"].map(first_date)
    lm = pd.to_datetime(nz["기준일자"]).dt.to_period("M").dt.to_timestamp()
    fut = d > lm + pd.offsets.MonthEnd(0)
    print(f"  날짜가 적힌 비고 {d.notna().mean():.1%} | 목록 달보다 뒤 날짜 {int(fut.sum()):,}행:",
          lab[fut].value_counts().to_dict())
    print("  목록정비전코드 있음:", f"{b['목록정비전코드'].notna().mean():.1%}")

    # ------------------------------------------------ 5 복합제·신약 연결
    print("\n== 5. 복합제·신약 연결률 (2022~2025 제품-월, 상한금액 > 0)")
    cm = pd.read_parquet(ROOT / "data/dim_drug_code_map_26.parquet", columns=["제품코드(개정후)", "품목기준코드"]).dropna().astype(str)
    cm["prod"] = cm["제품코드(개정후)"].str.strip().str.replace(r"\.0$", "", regex=True)
    cm = cm.drop_duplicates("prod").set_index("prod")["품목기준코드"]
    info = pd.read_parquet(ROOT / "data/dim_drug_info_26.parquet", columns=["품목기준코드", "주성분", "신약구분"]).astype(str)
    info = info.drop_duplicates("품목기준코드").set_index("품목기준코드")
    qp = q[["ds", "prod", "c9"]].copy()
    qp["prod"] = qp["prod"].astype(str)
    qp["item"] = qp["prod"].map(cm)
    qp["ok"] = qp["item"].isin(info.index)
    qp["n_ing"] = qp["item"].map(info["주성분"]).map(lambda x: len([v for v in re.split(r"[/]", x) if v.strip()]) if isinstance(x, str) and x not in ("nan", "") else np.nan)
    qp["new"] = qp["item"].map(info["신약구분"])
    c9ok = qp.groupby(["c9", "ds"])["ok"].any()
    print(f"  제품-월 연결 {qp['item'].notna().mean():.1%} (대응표) → 허가정보 {qp['ok'].mean():.1%}"
          f" | 9자리 코드-월 중 1개 이상 연결 {c9ok.mean():.1%}")
    print("  주성분 수 분포(연결된 제품):", qp.loc[qp["ok"], "n_ing"].value_counts().sort_index().head(6).to_dict())
    print("  신약구분 값:", qp.loc[qp["ok"], "new"].value_counts().head(5).to_dict())
    c9n = qp[qp["ok"]].groupby("c9")["n_ing"].agg(lambda x: x.nunique())
    print(f"  한 9자리 코드 안에서 주성분 수가 갈리는 코드 {(c9n > 1).mean():.1%}")

    # ------------------------------------------------ 6 처방 통계 결측
    print("\n== 6. 처방 통계 결측 (9자리 코드-월, 그 4자리 성분의 t-3월 처방 통계)")
    us = pd.read_parquet(ROOT / "data/processed/usage_c4_month.parquet", columns=["ym", "c4", "qty", "amt", "cnt", "pat"])
    us["ds"] = pd.to_datetime(us["ym"].astype(str), format="%Y%m") + pd.DateOffset(months=3)
    us["c4"] = us["c4"].astype(str)
    x = u9[["c9", "c4", "ds", "y3"]].merge(us.drop(columns="ym"), on=["c4", "ds"], how="left")
    print("  빈칸 비율:", {c: f"{x[c].isna().mean():.1%}" for c in ["qty", "amt", "cnt", "pat"]},
          "| 양성 중:", f"{x.loc[x['y3'], 'qty'].isna().mean():.1%}")

    # ------------------------------------------------ 7 검정력
    print("\n== 7. 검정력 (3-1단계 수정 라벨 재채점, 시험 양성 성분)")
    dd = pd.read_parquet(R5 / "models/diffs.parquet")
    dd = dd[dd["split"] == "test"]
    pick = dd[dd["a"].isin(["logit_all", "logit_L2", "logit_-S6", "logit_-demand"])].drop_duplicates(["a", "b"])
    pick = pick.assign(폭=(pick["hi"] - pick["lo"]).round(4))
    print(pick[["a", "b", "diff", "lo", "hi", "폭"]].round(4).to_string(index=False))
    print(f"  시험 양성 성분 수: {p_new[p_new['ds'].between('2024-01-01', '2025-12-01') & ~p_new['ongoing'] & p_new['y3']]['c4'].nunique()}")


if __name__ == "__main__":
    main()
