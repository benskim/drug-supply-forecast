"""2단계 데이터 준비: 노드 패널(y), 합산 행렬(S), 노드 정보(meta), 외생변수.

범위: 0단계 잔차 판정 '가능: 단일 매핑'(깨끗) 또는 '조건부: 오염 있음' 약효군 중,
96개월 내내 공개된 성분이 1개 이상이고 잔차(공식 − 항상 공개 성분 합)가 허용 오차 max(500, 0.5%)를
넘는 음수인 달이 없는 약효군 → 73개(깨끗 28, 조건부 45), 성분 461개. 999는 제외.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
import numpy as np
import pandas as pd
from stage2_common import ROOT, OUT, DATA_START, SCALE_END, MEDICAL_GAP
from stage1_common import calendar_features

P = ROOT / "data/processed"
p = pd.read_parquet(P / "panel_c4_month.parquet")
diag = pd.read_parquet(P / "class_diagnostics.parquet")
diag.index = diag.index.astype(str)
mrep = pd.read_parquet(P / "map_c4_rep.parquet").set_index("c4")
months = sorted(p["ym"].unique())
assert len(months) == 96

st = p.groupby("c4")["status"].agg(lambda s: (s == "public").all() and len(s) == len(months))
ap = st[st].index
pa = p[p["c4"].isin(ap)].copy()
pa["rep_cls"] = pa["rep_cls"].astype(str)
pa["ds"] = pd.to_datetime(pa["ym"].astype(str), format="%Y%m")

meft = pd.read_csv(ROOT / "data/meft_2014-2025.csv", dtype={"약효분류코드": str})
meft["ds"] = pd.to_datetime(meft["진료년월"])
meft = meft[meft["ds"] >= DATA_START]
meft["off"] = meft["수량_천개"] * 1000

ok = diag.index[diag["resid_node"].isin(["가능: 단일 매핑", "조건부: 오염 있음"])]
bu = pa.groupby(["rep_cls", "ds"])["qty"].sum().rename("bu").reset_index()
x = meft.merge(bu, left_on=["약효분류코드", "ds"], right_on=["rep_cls", "ds"])
x["res"] = x["off"] - x["bu"]
x["bad"] = x["res"] < -np.maximum(500, 0.005 * x["off"])
g = x.groupby("rep_cls").agg(n=("ds", "size"), nbad=("bad", "sum"))
sel = sorted(g.index[(g["n"] == 96) & (g["nbad"] == 0) & g.index.isin(ok) & (g.index != "999")])
x = x[x["rep_cls"].isin(sel)]
comp = pa[pa["rep_cls"].isin(sel)]
print("약효군", len(sel), "| 성분", comp["c4"].nunique(),
      "| 판정", diag.loc[sel, "resid_node"].value_counts().to_dict())
print("잔차 최솟값(개):", x["res"].min(), "| 허용 오차 안의 음수 달:", int((x["res"] < 0).sum()))

# ---- y
yG = x.assign(unique_id="G_" + x["rep_cls"])[["unique_id", "ds"]].assign(y=x["off"].values)
yR = x.assign(unique_id="R_" + x["rep_cls"])[["unique_id", "ds"]].assign(y=x["res"].values)
yC = comp.assign(unique_id="C_" + comp["c4"].astype(str))[["unique_id", "ds", "qty"]].rename(columns={"qty": "y"})
y = pd.concat([yG, yC, yR]).sort_values(["unique_id", "ds"]).reset_index(drop=True)
assert y["y"].notna().all() and y.groupby("unique_id").size().eq(96).all()
cal = calendar_features()[["ds", "cal_workdays"]]
y = y.merge(cal, on="ds", how="left")
y.to_parquet(OUT / "y.parquet", index=False)

# ---- S (행: 모든 노드, 열: 하위 노드 = 성분 + 잔차)
c2g = comp.drop_duplicates("c4").set_index(comp.drop_duplicates("c4")["c4"].astype(str))["rep_cls"]
bottom = sorted("C_" + c2g.index) + ["R_" + k for k in sel]
top = ["G_" + k for k in sel]
S = pd.DataFrame(0.0, index=top + bottom, columns=bottom)
for b in bottom:
    S.loc[b, b] = 1.0
    k = c2g[b[2:]] if b.startswith("C_") else b[2:]
    S.loc["G_" + k, b] = 1.0
S.to_parquet(OUT / "S.parquet")
# 정합 검증: 모든 달에서 G = Σ 하위
w = y.pivot(index="ds", columns="unique_id", values="y")[S.index]
err = (w[top].values - w[bottom].values @ S.loc[top].values.T)
print("합산 오차 최대(개):", float(np.abs(err).max()))

# ---- meta
meta = pd.DataFrame({"unique_id": S.index})
meta["level"] = meta["unique_id"].str[0].map({"G": "group", "C": "comp", "R": "resid"})
meta["cls"] = [u[2:] if u[0] != "C" else c2g[u[2:]] for u in meta["unique_id"]]
meta["judg"] = meta["cls"].map(diag["resid_node"]).map({"가능: 단일 매핑": "깨끗", "조건부: 오염 있음": "조건부"})
# 잔차 비율: 2018.01~2021.12(RMSSE 척도 구간, 시험 이전) 잔차 합 ÷ 공식 합
xs = x[x["ds"] <= SCALE_END].groupby("rep_cls")[["res", "off"]].sum()
meta["resid_share"] = meta["cls"].map(xs["res"] / xs["off"])
meta["share_bin"] = pd.cut(meta["resid_share"], [-np.inf, 0.2, 0.5, np.inf], right=False,
                           labels=["<20%", "20~50%", "≥50%"]).astype(str)
# 시험 기간 전환: 예측 대상 2024.03~2025.12에 소속 성분(대표 약효군 기준, 공개 여부와 무관) 중
# 공개 상태가 바뀐(공개 ↔ 비공개 또는 공개 ↔ 업체 3개 이상 미공개) 달이 하나라도 있으면 '있음'
pp = p.assign(rep_cls=p["rep_cls"].astype(str), ds=pd.to_datetime(p["ym"].astype(str), format="%Y%m"))
tr = pp[(pp["ds"] >= MEDICAL_GAP[0]) & (pp["trans"].str.contains("public", na=False))
        & (pp["trans"].str.contains("->"))]
tr = tr[tr["trans"].str.split("->").apply(lambda a: ("public" in a) and a[0] != a[1])]
n_tr = tr.groupby("rep_cls").size()
meta["trans_test"] = np.where(meta["cls"].map(n_tr).fillna(0) > 0, "있음", "없음")
meta["n_comp"] = meta["cls"].map(c2g.value_counts())
meta.to_parquet(OUT / "meta.parquet", index=False)
gm = meta[meta["level"] == "group"]
print("노드", len(meta), meta["level"].value_counts().to_dict())
print("잔차 비율 구간", gm["share_bin"].value_counts().to_dict(), "| 전환", gm["trans_test"].value_counts().to_dict())
print("약효군당 성분 수 중앙값·최대", gm["n_comp"].median(), gm["n_comp"].max())
