"""0단계 진단: 비공개 비율, 합계 정합/잔차 노드 가능성, 상태 전환, 민감도 제외 목록 (약효군 + ATC L2).

규칙(사용자 확정):
- 수량 주 척도, 금액 보조
- 다중 매핑 성분 포함(B안), 오염도(엄격, 수량) >= 10% 상위 노드는 민감도 분석 제외 목록
- 비공개 월 qty = NaN
- 상태: public / nonpublic(업체<=2) / missing_ge3(업체>=3인데 통계에 없음: 2차 비공개 또는 미사용 후보)
- 2018~2021 급여목록은 스냅샷이 드물어 직전 스냅샷(as-of)을 쓴다
"""
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
P = ROOT / "data/processed"
R = ROOT / "reports"
R.mkdir(exist_ok=True)
TH = 10.0  # 민감도 제외 기준 (%)

b = pd.read_parquet(P / "benefit_long.parquet")
u = pd.read_parquet(P / "usage_c4_month.parquet")
m = pd.read_parquet(P / "map_c4_rep.parquet").set_index("c4")
cont = pd.read_parquet(P / "class_contamination.parquet").set_index("rep_cls")
meft = pd.read_csv(ROOT / "data/meft_2014-2025.csv", dtype={"약효분류코드": str})
meft["ym"] = meft["진료년월"].str.replace("-", "").astype(int)
meft = meft[meft["ym"] >= 201801]
cls_name = meft.drop_duplicates("약효분류코드").set_index("약효분류코드")["약효분류명"]

# ---------- 월별 급여목록 상태 (as-of) ----------
b["snap_ym"] = b["snap"].str[:4].astype(int) * 100 + b["snap"].str[5:7].astype(int)
lst = b.groupby(["snap_ym", "c4"]).agg(nf=("firm", "nunique"), npd=("prod", "nunique")).reset_index()
months = sorted(u["ym"].unique())
snaps = sorted(lst["snap_ym"].unique())
asof = {ym: max(s for s in snaps if s <= ym) for ym in months}
grid = pd.concat([lst[lst["snap_ym"] == asof[ym]].assign(ym=ym) for ym in months], ignore_index=True)
panel = grid.merge(u, on=["ym", "c4"], how="outer")
panel["listed"] = panel["nf"].notna()
panel["status"] = np.select(
    [panel["qty"].notna(), panel["nf"] <= 2],
    ["public", "nonpublic"], default="missing_ge3")
panel = panel.join(m[["rep_cls", "atc_l2", "multi_strict", "multi_nonminor", "alloc_uncertain",
                      "cause", "multihot"]], on="c4")
panel["year"] = panel["ym"] // 100
# 비공개 월은 NaN (값을 0으로 채우지 않음)
for c in ["qty", "amt", "cnt", "pat"]:
    panel.loc[panel["status"] != "public", c] = np.nan

# ---------- 상태 전환 ----------
panel = panel.sort_values(["c4", "ym"])
idx = {ym: i for i, ym in enumerate(months)}
panel["t"] = panel["ym"].map(idx)
prev = panel[["c4", "t", "status", "nf"]].copy()
prev["t"] += 1
panel = panel.merge(prev.rename(columns={"status": "prev_status", "nf": "prev_nf"}), on=["c4", "t"], how="left")
panel["trans"] = np.where(panel["prev_status"].notna() & (panel["prev_status"] != panel["status"]),
                          panel["prev_status"] + "->" + panel["status"], "")
c4_status = panel.groupby("c4")["status"].agg(
    always_public=lambda s: (s == "public").all() and len(s) == len(months),
    ever_public=lambda s: (s == "public").any(),
    n_public=lambda s: int((s == "public").sum()))
panel = panel.drop(columns="t")
panel.to_parquet(P / "panel_c4_month.parquet", index=False)

# ---------- 약효군 x 월: 공식 vs bottom-up, 잔차 ----------
bu = panel[panel["status"] == "public"].groupby(["rep_cls", "ym"]).agg(
    bu_qty=("qty", "sum"), bu_amt=("amt", "sum"), n_pub=("c4", "nunique")).reset_index()
cnt = panel.groupby(["rep_cls", "ym"]).agg(
    n_listed=("listed", "sum"),
    n_nonpub=("status", lambda s: int((s == "nonpublic").sum())),
    n_miss3=("status", lambda s: int((s == "missing_ge3").sum()))).reset_index()
off = meft.rename(columns={"약효분류코드": "rep_cls"})[["rep_cls", "ym", "수량_천개", "사용금액_백만원"]]
off["off_qty"] = off["수량_천개"] * 1000
off["off_amt"] = off["사용금액_백만원"] * 1e6
cm = off[["rep_cls", "ym", "off_qty", "off_amt"]].merge(bu, on=["rep_cls", "ym"], how="outer").merge(
    cnt, on=["rep_cls", "ym"], how="outer")
cm[["bu_qty", "bu_amt", "n_pub"]] = cm[["bu_qty", "bu_amt", "n_pub"]].fillna(0)
cm["resid_qty"] = cm["off_qty"] - cm["bu_qty"]
cm["resid_share"] = cm["resid_qty"] / cm["off_qty"]   # 비공개 수량 비율(추정)
cm["resid_share_amt"] = 1 - cm["bu_amt"] / cm["off_amt"]
cm.to_parquet(P / "class_month_bottomup.parquet", index=False)

# 약효군 요약
TOL = -0.005  # 반올림(천개 단위) 허용
g = cm.groupby("rep_cls")
cs = pd.DataFrame({
    "name": cls_name.reindex(g.size().index).values,
    "off_qty": g["off_qty"].sum(), "bu_qty": g["bu_qty"].sum(),
    "off_amt": g["off_amt"].sum(), "bu_amt": g["bu_amt"].sum(),
    "n_months_off": g["off_qty"].count(),
    # 음수 판정: 공식 합계의 천개 단위 반올림(±500)과 0.5% 중 큰 값을 허용
    "n_neg_months": g.apply(lambda x: int((x["resid_qty"] < -np.maximum(500, -TOL * x["off_qty"])).sum()),
                            include_groups=False),
    "min_resid_share": g["resid_share"].min(),
    "c4_listed_avg": g["n_listed"].mean(), "c4_nonpub_avg": g["n_nonpub"].mean(),
    "c4_miss3_avg": g["n_miss3"].mean(),
})
cs["nonpub_qty_share"] = 1 - cs["bu_qty"] / cs["off_qty"]
cs["nonpub_amt_share"] = 1 - cs["bu_amt"] / cs["off_amt"]
cs["nonpub_c4_share"] = cs["c4_nonpub_avg"] / cs["c4_listed_avg"]
cs = cs.join(cont[["contam_strict", "contam_nonminor", "contam_struct", "exposure_out"]])
cs["contam_strict"] = cs["contam_strict"].fillna(0)


def feas(r) -> str:
    if pd.isna(r["off_qty"]) or r["n_months_off"] == 0:
        return "공식합계 없음"
    if r["bu_qty"] == 0:
        return "공개 성분 없음(전량 비공개)"
    if r["n_neg_months"] > 0:
        return "불가: 음수 잔차"
    if r["contam_strict"] == 0 and (r["exposure_out"] if pd.notna(r["exposure_out"]) else 0) == 0:
        return "가능: 단일 매핑"
    return "조건부: 오염 있음"


cs["resid_node"] = cs.apply(feas, axis=1)
cs["sens_exclude"] = cs["contam_strict"] >= TH
cs.to_parquet(P / "class_diagnostics.parquet")

# ---------- ATC L2: 같은 규칙 (대표 노드 포함 + 오염도 >= 10% 민감도 제외) ----------
atc = pd.read_parquet(P / "map_c4_atc_l2.parquet")
uall = u.groupby("c4")[["qty", "amt"]].sum()
ma = m[["atc_l2", "atc_multi_strict", "atc_multi_nonminor"]].join(uall, how="inner").dropna(subset=["atc_l2"])
ag = ma.groupby("atc_l2")
ac = pd.DataFrame({
    "bu_qty": ag["qty"].sum(), "n_c4": ag.size(),
    "n_multi_c4": ag["atc_multi_strict"].sum(),
    "contam_strict": ag.apply(lambda x: x.loc[x["atc_multi_strict"], "qty"].sum() / x["qty"].sum() * 100, include_groups=False),
    "contam_nonminor": ag.apply(lambda x: x.loc[x["atc_multi_nonminor"], "qty"].sum() / x["qty"].sum() * 100, include_groups=False),
})
nonrep = atc.merge(ma[["atc_l2"]].rename(columns={"atc_l2": "rep"}), left_on="c4", right_index=True)
nonrep = nonrep[nonrep["atc_l2"] != nonrep["rep"]].join(uall["qty"], on="c4")
ac["exposure_out"] = ((nonrep["qty"] * nonrep["share"]).groupby(nonrep["atc_l2"]).sum()
                      .reindex(ac.index).fillna(0) / ac["bu_qty"] * 100)
ac["sens_exclude"] = ac["contam_strict"] >= TH
ac.to_parquet(P / "atc_l2_diagnostics.parquet")
m_atc_only_nonrep = sorted(set(atc["atc_l2"]) - set(ac.index))

# ---------- 출력 ----------
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40); pd.set_option("display.max_rows", 200)
pub = panel[panel["listed"] | panel["qty"].notna()]
print("== 월별 상태 분포 (c4-월) ==")
print(pd.crosstab(pub["year"], pub["status"], margins=True))
yr = cm.groupby(cm["ym"] // 100)[["off_qty", "bu_qty", "off_amt", "bu_amt"]].sum()
yr["nonpub_qty"] = 1 - yr["bu_qty"] / yr["off_qty"]; yr["nonpub_amt"] = 1 - yr["bu_amt"] / yr["off_amt"]
print("\n== 연도별 비공개 수량/금액 비율 (공식 대비, 공식합계 있는 약효군) ==")
print(cm.dropna(subset=["off_qty"]).groupby(cm["ym"] // 100).apply(
    lambda x: pd.Series({"nonpub_qty": 1 - x["bu_qty"].sum() / x["off_qty"].sum(),
                         "nonpub_amt": 1 - x["bu_amt"].sum() / x["off_amt"].sum()}), include_groups=False).round(4))
print("\n공식합계 없는 bottom-up 수량 비중:",
      round(cm.loc[cm["off_qty"].isna(), "bu_qty"].sum() / cm["bu_qty"].sum() * 100, 3), "%",
      sorted(cm.loc[cm["off_qty"].isna() & (cm["bu_qty"] > 0), "rep_cls"].unique()))
print("\n== 약효군별 비공개 수량 비율 분포 ==")
cc = cs[cs["off_qty"] > 0]
bins = [-np.inf, 0.05, 0.2, 0.5, 0.8, 0.999, np.inf]
lab = ["<5%", "5-20%", "20-50%", "50-80%", "80-99.9%", "100%(전량)"]
t = cc.groupby(pd.cut(cc["nonpub_qty_share"], bins, labels=lab), observed=False).agg(
    n=("off_qty", "size"), off_qty=("off_qty", "sum"), nonpub=("bu_qty", lambda s: 0))
t["off_qty_pct"] = t["off_qty"] / cc["off_qty"].sum() * 100
print(t[["n", "off_qty_pct"]].round(2))
cc2 = cc.assign(nonpub_abs=cc["off_qty"] - cc["bu_qty"])
print("\n비공개 수량 상위 약효군 (전체 비공개 수량 중 비중):")
top = cc2.sort_values("nonpub_abs", ascending=False).head(15)
top = top.assign(pct_of_all_nonpub=top["nonpub_abs"] / cc2["nonpub_abs"].clip(lower=0).sum() * 100)
print(top[["name", "nonpub_qty_share", "pct_of_all_nonpub", "c4_listed_avg", "c4_nonpub_avg", "contam_strict"]].round(3))
print("\n== 잔차 노드 가능성 ==")
rn = cs.groupby("resid_node").agg(n=("name", "size"), off_qty=("off_qty", "sum"))
rn["off_qty_pct"] = rn["off_qty"] / cs["off_qty"].sum() * 100
print(rn.round(2))
print("\n음수 잔차 약효군:")
print(cs[cs["resid_node"] == "불가: 음수 잔차"][["name", "n_neg_months", "min_resid_share", "contam_strict",
                                                 "nonpub_qty_share"]].round(3).sort_values("min_resid_share"))
print("\n== 오염도 구간별 공식 대비 비공개 비율 ==")
cb = pd.cut(cc["contam_strict"], [-0.001, 0, 1, 10, 100], labels=["0", "0-1", "1-10", ">=10"])
print(cc.groupby(cb, observed=False)["nonpub_qty_share"].describe()[["count", "25%", "50%", "75%", "min"]].round(3))
print("\n== 2차 비공개 후보 (업체>=3 인데 통계에 없음) ==")
mi = panel[panel["status"] == "missing_ge3"]
print("c4-월", len(mi), "| c4", mi["c4"].nunique(), "| 그중 이전 달 공개", int((mi["prev_status"] == "public").sum()))
print("\n== 상태 전환 (연도별) ==")
tr = panel[panel["trans"] != ""]
print(pd.crosstab(tr["year"], tr["trans"], margins=True))
pn = tr[tr["trans"] == "public->nonpublic"]
print("공개->비공개 중 업체수 감소 동반:", int((pn["nf"] < pn["prev_nf"]).sum()), "/", len(pn))
print("\n== 2단계 대상: 기간 내내 공개된 c4 ==")
allq = u.groupby("c4")["qty"].sum()
ap = c4_status[c4_status["always_public"]].index
print("c4", len(ap), "/ 공개 이력", int(c4_status["ever_public"].sum()),
      f"| 공개 수량 중 {allq.reindex(ap).sum() / allq.sum() * 100:.1f}%")
print("\n== 민감도 제외 목록 ==")
print("약효군(엄격 오염도>=10%):", int(cs["sens_exclude"].sum()), "개, 공식 수량 비중",
      round(cs.loc[cs['sens_exclude'], 'off_qty'].sum() / cs['off_qty'].sum() * 100, 2), "%,",
      "bottom-up 비중", round(cs.loc[cs['sens_exclude'], 'bu_qty'].sum() / cs['bu_qty'].sum() * 100, 2), "%")
print(sorted(cs.index[cs["sens_exclude"]]))
print("\nATC L2: 노드", len(ac), "| 오염도 0%", int((ac["contam_strict"] == 0).sum()),
      "| >=10%", int(ac["sens_exclude"].sum()),
      f"(bottom-up {ac.loc[ac['sens_exclude'], 'bu_qty'].sum() / ac['bu_qty'].sum() * 100:.1f}%)")
cb = pd.cut(ac["contam_strict"], [-0.001, 0, 1, 10, 100], labels=["0", "0-1", "1-10", ">=10"])
t = ac.groupby(cb, observed=False).agg(n=("bu_qty", "size"), q=("bu_qty", "sum"))
t["q_pct"] = t["q"] / ac["bu_qty"].sum() * 100
print(t[["n", "q_pct"]].round(2))
print(ac.sort_values("bu_qty", ascending=False)[ac["sens_exclude"]].head(15).round(2))
print("ATC 비대표로만 등장:", m_atc_only_nonrep)
