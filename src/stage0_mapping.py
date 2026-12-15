"""0단계 S2~S6: 매핑 테이블, 다대다 규모, 원인 분류, 시간 안정성, 약효군 오염도.

결정 사항(사용자 확정):
- 주 척도 = 수량(qty), 금액(amt)은 보조
- 대표 약효군 = 2018~2025 전체 기간 품목 수 최빈 (동률 시 최근 연도 품목 수 -> 코드 오름차순)
- 다중 = 엄격(비대표 품목 1개 이상) + 비대표 품목 비중 < 5% 이면 '경미' 병기
- 약효군 키 = 3자리 약효분류코드 (meft와 동일)
"""
from pathlib import Path
import json
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
P = ROOT / "data/processed"
MINOR = 0.05

b = pd.read_parquet(P / "benefit_long.parquet")
u = pd.read_parquet(P / "usage_c4_month.parquet")
u["year"] = u["ym"] // 100
meft = pd.read_csv(ROOT / "data/meft_2014-2025.csv", dtype={"약효분류코드": str})
cls_name = meft.drop_duplicates("약효분류코드").set_index("약효분류코드")["약효분류명"]

# ---------- S2. 매핑 테이블 ----------
pairs = b[["year", "c9", "c4", "cls", "prod", "firm", "route"]].drop_duplicates()
map_c9 = (pairs.groupby(["year", "c9", "cls"])
          .agg(n_prod=("prod", "nunique"), n_firm=("firm", "nunique")).reset_index())
map_c4_year = (pairs.groupby(["year", "c4", "cls"])
               .agg(n_prod=("prod", "nunique"), n_c9=("c9", "nunique")).reset_index())
map_c4_year["share"] = map_c4_year["n_prod"] / map_c4_year.groupby(["year", "c4"])["n_prod"].transform("sum")

# 전체 기간: (제품, 약효군) distinct
pp = pairs[["c4", "c9", "cls", "prod"]].drop_duplicates()
map_c4_all = pp.groupby(["c4", "cls"]).agg(n_prod=("prod", "nunique"), n_c9=("c9", "nunique")).reset_index()
recent = pairs[pairs["year"] == 2025].groupby(["c4", "cls"])["prod"].nunique().rename("n_prod_2025")
map_c4_all = map_c4_all.join(recent, on=["c4", "cls"]).fillna({"n_prod_2025": 0})
map_c4_all["share"] = map_c4_all["n_prod"] / map_c4_all.groupby("c4")["n_prod"].transform("sum")
map_c4_all = map_c4_all.sort_values(["c4", "n_prod", "n_prod_2025", "cls"], ascending=[True, False, False, True])
map_c4_all["rank"] = map_c4_all.groupby("c4").cumcount() + 1

# ---------- S4. 원인 분류 (9자리 기준) ----------
c9_cls = pp.groupby(["c4", "c9", "cls"])["prod"].nunique().rename("n").reset_index()
c9_cls = c9_cls.sort_values(["c9", "n", "cls"], ascending=[True, False, True])
c9_modal = c9_cls.drop_duplicates("c9")[["c4", "c9", "cls"]].rename(columns={"cls": "modal"})
c9_ncls = c9_cls.groupby("c9")["cls"].nunique()


def pair_type(a: str, b_: str) -> str:
    if a[6] != b_[6]:
        return "route"
    if a[7:9] != b_[7:9]:
        return "form"
    return "strength"


def classify(g: pd.DataFrame) -> pd.Series:
    modal_n = g["modal"].nunique()
    noisy_c9 = int((c9_ncls.loc[g["c9"]] > 1).sum())
    tags = set()
    if modal_n > 1:
        items = list(zip(g["c9"], g["modal"]))
        for i in range(len(items)):
            for j in range(i + 1, len(items)):
                if items[i][1] != items[j][1]:
                    tags.add(pair_type(items[i][0], items[j][0]))
    sub = ("route" if "route" in tags else "form" if "form" in tags
           else "strength" if "strength" in tags else "")
    return pd.Series({"n_cls_collapsed": modal_n, "n_noisy_c9": noisy_c9, "struct_sub": sub,
                      "struct_classes": sorted(g["modal"].unique())})


cause = c9_modal.groupby("c4").apply(classify, include_groups=False)

# ---------- 대표 약효군 테이블 ----------
rep = map_c4_all[map_c4_all["rank"] == 1].set_index("c4")[["cls", "share", "n_prod"]]
rep.columns = ["rep_cls", "rep_share", "rep_n_prod"]
agg = map_c4_all.groupby("c4").agg(n_cls=("cls", "nunique"), n_prod=("n_prod", "sum"),
                                    all_cls=("cls", lambda s: sorted(s)))
m = rep.join(agg).join(cause)
m["multi_strict"] = m["n_cls"] > 1
m["minor"] = m["multi_strict"] & ((1 - m["rep_share"]) < MINOR)
m["multi_nonminor"] = m["multi_strict"] & ~m["minor"]


def cause_type(r) -> str:
    if not r["multi_strict"]:
        return "single"
    if r["n_cls_collapsed"] == 1:
        return "noise"
    return "mixed" if r["n_noisy_c9"] > 0 else f"struct_{r['struct_sub']}"


m["cause"] = m.apply(cause_type, axis=1)
m["alloc_uncertain"] = m["cause"].str.startswith(("struct", "mixed"))
m["multihot"] = np.where(m["alloc_uncertain"], m["struct_classes"].apply(lambda x: ",".join(x)), m["rep_cls"])
firms = pairs.groupby("c4")["firm"].nunique().rename("n_firm_all")
names = b.drop_duplicates("c4", keep="last").set_index("c4")["name"].rename("name_ex")
m = m.join(firms).join(names)
m["all_cls"] = m["all_cls"].apply(",".join)
m["struct_classes"] = m["struct_classes"].apply(",".join)

# ---------- S5. 연도별 대표와 안정성 ----------
my = map_c4_year.sort_values(["year", "c4", "n_prod", "cls"], ascending=[True, True, False, True])
rep_y = my.drop_duplicates(["year", "c4"]).set_index(["year", "c4"])["cls"].rename("rep_y")
ncls_y = map_c4_year.groupby(["year", "c4"])["cls"].nunique().rename("n_cls_y")
nprod_y = map_c4_year.groupby(["year", "c4"])["n_prod"].sum().rename("n_prod_y")
yr = pd.concat([rep_y, ncls_y, nprod_y], axis=1).reset_index()
yr = yr.join(m["rep_cls"], on="c4")
yr["rep_changed_vs_fixed"] = yr["rep_y"] != yr["rep_cls"]

# ---------- 사용량 결합 ----------
uy = u.groupby(["year", "c4"])[["qty", "amt"]].sum().reset_index()
u_all = u.groupby("c4")[["qty", "amt"]].sum()
m = m.join(u_all)
m["in_usage"] = m["qty"].notna()

# ---------- S3. 다대다 규모 ----------
def scale(frame_c4: pd.DataFrame, flag: str, prod_col: str, use: pd.DataFrame) -> dict:
    f = frame_c4[flag]
    out = {"n_c4": int(len(f)), "n_multi": int(f.sum()),
           "pct_c4": f.mean() * 100,
           "pct_prod": frame_c4.loc[f, prod_col].sum() / frame_c4[prod_col].sum() * 100}
    uu = use.join(frame_c4[flag], how="inner")
    for col in ["qty", "amt"]:
        out[f"pct_{col}"] = uu.loc[uu[flag], col].sum() / uu[col].sum() * 100
    out["n_c4_in_usage"] = int(len(uu))
    out["n_multi_in_usage"] = int(uu[flag].sum())
    return out


rows = []
for y in sorted(yr["year"].unique()):
    fy = yr[yr["year"] == y].set_index("c4")
    fy["multi_strict"] = fy["n_cls_y"] > 1
    # 연도별 경미 판정
    sh = map_c4_year[map_c4_year["year"] == y].groupby("c4")["share"].max()
    fy["multi_nonminor"] = fy["multi_strict"] & ((1 - sh.reindex(fy.index)) >= MINOR)
    use = uy[uy["year"] == y].set_index("c4")[["qty", "amt"]]
    r = {"year": int(y), **{f"strict_{k}": v for k, v in scale(fy, "multi_strict", "n_prod_y", use).items()}}
    r.update({f"nonminor_{k}": v for k, v in scale(fy, "multi_nonminor", "n_prod_y", use).items()})
    rows.append(r)
r = {"year": "all", **{f"strict_{k}": v for k, v in scale(m, "multi_strict", "n_prod", u_all).items()}}
r.update({f"nonminor_{k}": v for k, v in scale(m, "multi_nonminor", "n_prod", u_all).items()})
rows.append(r)
scale_tbl = pd.DataFrame(rows).astype({"year": str})

# ---------- S6. 약효군 오염도 (대표 트리, 수량 기준) ----------
uc = uy.join(m[["rep_cls", "multi_strict", "multi_nonminor", "alloc_uncertain"]], on="c4", how="inner")
def contam(df):
    t = df.groupby("rep_cls").apply(lambda g: pd.Series({
        "bu_qty": g["qty"].sum(), "bu_amt": g["amt"].sum(), "n_c4": g["c4"].nunique(),
        "n_multi_c4": g.loc[g["multi_strict"], "c4"].nunique(),
        "contam_strict": g.loc[g["multi_strict"], "qty"].sum() / g["qty"].sum() * 100 if g["qty"].sum() else np.nan,
        "contam_nonminor": g.loc[g["multi_nonminor"], "qty"].sum() / g["qty"].sum() * 100 if g["qty"].sum() else np.nan,
        "contam_struct": g.loc[g["alloc_uncertain"], "qty"].sum() / g["qty"].sum() * 100 if g["qty"].sum() else np.nan,
        "contam_strict_amt": g.loc[g["multi_strict"], "amt"].sum() / g["amt"].sum() * 100 if g["amt"].sum() else np.nan,
        "top_multi_c4": ",".join(g[g["multi_strict"]].groupby("c4")["qty"].sum().nlargest(3).index),
    }), include_groups=False)
    return t
cont_all = contam(uc)
# 유출 노출도: k가 비대표 약효군인 다중 성분의 qty x 품목비중
nonrep = map_c4_all[map_c4_all["rank"] > 1].join(u_all["qty"], on="c4").dropna(subset=["qty"])
expo = (nonrep["qty"] * nonrep["share"]).groupby(nonrep["cls"]).sum()
cont_all["exposure_out"] = expo.reindex(cont_all.index).fillna(0) / cont_all["bu_qty"] * 100
# 대표 약효군이 되지 못하고 비대표로만 등장하는 약효군
only_nonrep = sorted(set(nonrep["cls"]) - set(cont_all.index))
cont_all["name"] = cls_name.reindex(cont_all.index).values
cont_year = uc.groupby("year").apply(contam, include_groups=False).reset_index()

# meft 대비 비율(수량)
meft["year"] = meft["진료년월"].str[:4].astype(int)
mq = meft[meft["year"] >= 2018].groupby("약효분류코드")[["수량_천개", "사용금액_백만원"]].sum()
cont_all["official_qty_k"] = mq["수량_천개"].reindex(cont_all.index)
cont_all["bu_over_official_qty"] = cont_all["bu_qty"] / 1000 / cont_all["official_qty_k"]

# 사용량에 있으나 급여목록에 없는 4자리
unmapped = u_all[~u_all.index.isin(m.index)]

# ---------- ATC L2 (2단계 계층 노드용): 품목별 ATC L2(benefit_long.atc_l2)로 약효군과 같은 로직 ----------
ap = b.dropna(subset=["atc_l2"])[["c4", "prod", "atc_l2"]].drop_duplicates()
atc = ap.groupby(["c4", "atc_l2"])["prod"].nunique().rename("n_item").reset_index()
atc["share"] = atc["n_item"] / atc.groupby("c4")["n_item"].transform("sum")
atc = atc.sort_values(["c4", "n_item", "atc_l2"], ascending=[True, False, True])
atc_rep = atc.drop_duplicates("c4").set_index("c4")[["atc_l2", "share"]].rename(columns={"share": "atc_rep_share"})
atc_rep["n_atc_l2"] = atc.groupby("c4")["atc_l2"].nunique()
m = m.join(atc_rep)
m["atc_multi_strict"] = m["n_atc_l2"] > 1
m["atc_multi_nonminor"] = m["atc_multi_strict"] & ((1 - m["atc_rep_share"]) >= MINOR)

# ---------- 저장 ----------
map_c9.to_parquet(P / "map_c9_class.parquet", index=False)
map_c4_year.to_parquet(P / "map_c4_class_year.parquet", index=False)
map_c4_all.to_parquet(P / "map_c4_class.parquet", index=False)
m.reset_index().rename(columns={"index": "c4"}).to_parquet(P / "map_c4_rep.parquet", index=False)
yr.to_parquet(P / "map_c4_rep_year.parquet", index=False)
scale_tbl.to_parquet(P / "multi_scale.parquet", index=False)
cont_all.reset_index().to_parquet(P / "class_contamination.parquet", index=False)
cont_year.to_parquet(P / "class_contamination_year.parquet", index=False)
atc.to_parquet(P / "map_c4_atc_l2.parquet", index=False)

# ---------- 콘솔 요약 ----------
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40)
print("== 다대다 규모 ==")
print(scale_tbl.round(2).to_string())
mu = m[m["in_usage"]]
print("\n== 원인 (전체 4자리 / 사용량 존재 4자리, 수량 비중%) ==")
ct = m.groupby("cause").agg(n=("rep_cls", "size"), n_prod=("n_prod", "sum")).join(
    mu.groupby("cause").agg(n_u=("rep_cls", "size"), qty=("qty", "sum"), amt=("amt", "sum")))
ct["qty_pct"] = ct["qty"] / mu["qty"].sum() * 100
ct["amt_pct"] = ct["amt"] / mu["amt"].sum() * 100
print(ct.drop(columns=["qty", "amt"]).round(2).to_string())
print("\n== 경미 다중 수 ==", int(m["minor"].sum()), "/ 엄격 다중", int(m["multi_strict"].sum()))
print("\n== 수량 상위 다중 4자리 ==")
print(mu[mu["multi_strict"]].sort_values("qty", ascending=False).head(20)[
    ["name_ex", "cause", "rep_cls", "rep_share", "all_cls", "n_firm_all", "n_prod", "qty"]].round(3).to_string())
print("\n== 오염도 분포 (전체 기간, 수량) ==")
bins = [-0.001, 0, 1, 10, 100]
for col in ["contam_strict", "contam_nonminor", "contam_struct"]:
    g = pd.cut(cont_all[col], bins, labels=["0", "0-1", "1-10", ">=10"])
    t = cont_all.groupby(g, observed=False).agg(n=("bu_qty", "size"), qty=("bu_qty", "sum"))
    t["qty_pct"] = t["qty"] / cont_all["bu_qty"].sum() * 100
    print(col); print(t.drop(columns="qty").round(2).to_string())
print("\n== 오염도 상위 약효군 ==")
print(cont_all.sort_values("contam_strict", ascending=False).head(25)[
    ["name", "bu_qty", "n_c4", "n_multi_c4", "contam_strict", "contam_nonminor", "contam_struct",
     "exposure_out", "bu_over_official_qty", "top_multi_c4"]].round(2).to_string())
print("\n비대표로만 등장하는 약효군:", only_nonrep)
print("\n== 연도별 대표 변경(고정 대표 대비) ==")
ych = yr.join(uy.set_index(["year", "c4"])["qty"], on=["year", "c4"])
print(ych.groupby("year").apply(lambda g: pd.Series({
    "n_changed": int(g["rep_changed_vs_fixed"].sum()),
    "qty_pct": g.loc[g["rep_changed_vs_fixed"], "qty"].sum() / g["qty"].sum() * 100}), include_groups=False).round(2))
print("\n== 사용량에 있으나 급여목록에 없는 4자리:", len(unmapped),
      f"qty {unmapped['qty'].sum() / u_all['qty'].sum() * 100:.3f}%")
print("\n== ATC L2 (사용량 존재 4자리) ==")
mua = m[m["in_usage"]]
print("ATC 있음", int(mua["atc_l2"].notna().sum()), "/", len(mua),
      "| 엄격 다중", int(mua["atc_multi_strict"].sum()),
      f"qty {mua.loc[mua['atc_multi_strict'], 'qty'].sum() / mua['qty'].sum() * 100:.1f}%",
      "| 비경미 다중", int(mua["atc_multi_nonminor"].sum()),
      f"qty {mua.loc[mua['atc_multi_nonminor'], 'qty'].sum() / mua['qty'].sum() * 100:.1f}%",
      f"| ATC 없음 qty {mua.loc[mua['atc_l2'].isna(), 'qty'].sum() / mua['qty'].sum() * 100:.1f}%")
json.dump({"only_nonrep_classes": only_nonrep, "n_unmapped_usage_c4": int(len(unmapped))},
          open(P / "stage0_mapping_meta.json", "w"), ensure_ascii=False)
