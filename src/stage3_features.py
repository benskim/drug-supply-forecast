"""3단계 2: 변수 S1~S8 (docs/stage3_design.md "입력 변수")

시점 규칙 (예측 시점 t = t월 말)
- 급여목록(S1, S3, S7, S9): t월 목록까지 (2018~2025 월별 원본)
- 사용량·약효군 수량(S2, S4, S5, S6): t-3월까지 (3개월 시차, 2026-12-05 사용자 결정)
- 공급부족 보고(S8): t월까지
입력: data/processed/stage3/{panel, events, products_month, arimax_h1}.parquet
산출: data/processed/stage3/features.parquet
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
import numpy as np
import pandas as pd
from stage1_common import load_raw

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data/processed/stage3"
LAG = 3

GROUPS = {
    "S1": ["nf", "npd", "single_firm", "d_nf3", "d_nf6", "d_nf12", "exit12", "entry12"],
    "S2": ["status_l3", "n_trans12", "n_to_hidden12", "n_to_public12"],
    "S3": ["lp_min", "lp_med", "lp_mean", "p_chg12", "cut12", "m_since_cut"],
    "S4": ["cls_yoy", "cls_g3"],
    "S5": ["cls_exceed", "cls_exceed_flag", "cls_n_exceed3"],
    "S6": ["c4_yoy", "c4_g3"],
    "S7": ["route3", "atc_l2", "cls_major", "alloc_uncertain", "multi_nonminor"],
    "S8": ["n_past", "m_since_last", "peer_rep12"],
    # 2026-12-05 사용자 제안으로 추가 (사후 추가, 보고서에 표시): 제형별 품목 수, 함량·제형 다양성, 업체 집중도
    #   비율은 data/benefit/cmpn_code_info.md의 9자리 주성분코드 규칙: 5~6 함량 일련번호, 7 투여경로, 8~9 제형
    "S9": ["sh_str01", "sh_str02", "sh_str03p", "sh_rA", "sh_rB", "sh_rC", "sh_rD",
           "sh_fTB", "sh_fTE", "sh_fTR", "sh_fGN", "n_forms", "n_c9", "c9_single_share",
           "hhi_prod", "top_firm_share", "otc_share"],
}
CATS = ["status_l3", "route3", "atc_l2", "cls_major"]
GROUP_NAMES = {"S1": "시장 구조", "S2": "공개 상태", "S3": "가격", "S4": "약효군 수요", "S5": "수요 급증 신호",
               "S6": "성분 수요", "S7": "정적 정보", "S8": "과거 보고 이력", "S9": "제형·품목 구성"}
# 제형 그룹 (cmpn_code_info.md): 즉시 방출 TB, 장용 TE, 서방 TR, 과립·산제 GN. 나머지(주사·외용 제형 등)는 기타
FORM_GROUP = {"TB": "TB", "CH": "TB", "CS": "TB", "CE": "TE", "TE": "TE", "CR": "TR", "TR": "TR", "GN": "GN", "PD": "GN"}


def mi(ds):
    return ds.dt.year * 12 + ds.dt.month


def from_mi(x):
    x = np.asarray(x) - 1
    return pd.to_datetime(dict(year=x // 12, month=x % 12 + 1, day=1)).values   # 위치 기준 (인덱스 정렬 방지)


def shift_to(df, k, keys=("c4",)):
    """df(ds, keys..., 값)을 k개월 뒤 예측 시점 값으로 옮긴다"""
    d = df.copy()
    d["ds"] = from_mi(mi(d["ds"]) + k)
    return d


def s1(u):
    nf = u[["c4", "ds", "nf"]]
    out = u[["c4", "ds"]].copy()
    for k in [3, 6, 12]:
        prev = shift_to(nf, k).rename(columns={"nf": "p"})
        out = out.merge(prev, on=["c4", "ds"], how="left")
        out[f"d_nf{k}"] = u["nf"].values - out.pop("p").values
    f = pd.read_parquet(OUT / "products_month.parquet", columns=["ds", "c4", "firm"]).drop_duplicates()
    f12 = shift_to(f, 12)
    a = f.merge(f12, on=["ds", "c4", "firm"], how="outer", indicator=True)
    a = a[a["ds"].isin(f["ds"].unique()) & a["ds"].isin(f12["ds"].unique())]
    cnt = a.groupby(["ds", "c4"])["_merge"].agg(exit12=lambda s: (s == "right_only").sum(),
                                                entry12=lambda s: (s == "left_only").sum()).reset_index()
    out = out.merge(cnt, on=["c4", "ds"], how="left")
    return out


def s2():
    p = pd.read_parquet(OUT / "panel.parquet", columns=["ds", "c4", "status", "trans"])
    st = shift_to(p[["c4", "ds", "status"]], LAG).rename(columns={"status": "status_l3"})
    tr = p[p["trans"] != ""][["c4", "ds", "trans"]]
    hid = tr["trans"].isin(["public->nonpublic", "public->missing_ge3"])
    pub = tr["trans"].str.endswith("->public")
    rows = []
    for k in range(LAG, LAG + 12):                  # 전환 달이 t-14 ~ t-3
        x = shift_to(tr.assign(h=hid, pb=pub), k)
        rows.append(x)
    x = pd.concat(rows).groupby(["c4", "ds"]).agg(n_trans12=("trans", "size"), n_to_hidden12=("h", "sum"),
                                                  n_to_public12=("pb", "sum")).reset_index()
    return st, x


def s3():
    pm = pd.read_parquet(OUT / "products_month.parquet", columns=["ds", "prod", "c4", "price"])
    pm = pm[pm["price"] > 0].groupby(["ds", "prod", "c4"], as_index=False)["price"].min()
    pm["lp"] = np.log(pm["price"])
    lv = pm.groupby(["ds", "c4"]).agg(lp_min=("lp", "min"), lp_med=("lp", "median"), lp_mean=("lp", "mean")).reset_index()
    pm = pm.drop(columns="lp")
    key = ["ds", "prod", "c4"]
    p12 = shift_to(pm, 12).rename(columns={"price": "p12"})
    p1 = shift_to(pm, 1).rename(columns={"price": "p1"})
    x = pm.merge(p12, on=key, how="left").merge(p1, on=key, how="left")
    x["lr12"] = np.log(x["price"] / x["p12"])
    x["cut"] = x["price"] < x["p1"] * 0.999
    g = x.groupby(["ds", "c4"]).agg(p_chg12=("lr12", "median"), cut=("cut", "any")).reset_index()
    g = g.sort_values(["c4", "ds"])
    g["m"] = mi(g["ds"])
    last = g["m"].where(g["cut"]).groupby(g["c4"]).ffill()
    g["m_since_cut"] = g["m"] - last
    g["cut12"] = (g["m_since_cut"] <= 11).astype(float)
    first = g.groupby("c4")["m"].transform("min")
    # 첫 달부터 12개월 안 된 성분은 "인하 없음"을 확정할 수 없다 -> 결측
    g.loc[g["m_since_cut"].isna() & (g["m"] - first < 11), "cut12"] = np.nan
    return lv.merge(g[["ds", "c4", "p_chg12", "cut12", "m_since_cut"]], on=["ds", "c4"], how="left")


def s9():
    """제형·품목 구성 (t월 급여목록)"""
    pm = pd.read_parquet(OUT / "products_month.parquet", columns=["ds", "prod", "c9", "c4", "form", "firm", "otc"])
    pm["fg"] = pm["form"].map(FORM_GROUP).fillna("oth")
    pm["str"] = pm["c9"].str[4:6].map({"01": "01", "02": "02"}).fillna("03p")
    pm["rt"] = pm["c9"].str[6]
    k = ["ds", "c4"]
    pp = pm.drop_duplicates(k + ["prod"])                 # 제품 단위 비율
    parts = []
    for col, pre, cats in [("str", "sh_str", ["01", "02", "03p"]), ("rt", "sh_r", list("ABCD")),
                           ("fg", "sh_f", ["TB", "TE", "TR", "GN"])]:
        t = pd.crosstab([pp["ds"], pp["c4"]], pp[col], normalize="index")
        parts.append(t.reindex(columns=cats, fill_value=0).add_prefix(pre))
    a = pd.concat(parts, axis=1)
    b = pm.groupby(k).agg(n_forms=("form", "nunique"), n_c9=("c9", "nunique"), otc_share=("otc", "mean"))
    c9f = pm.groupby(k + ["c9"])["firm"].nunique()
    b["c9_single_share"] = (c9f == 1).groupby(level=[0, 1]).mean()
    fp = pm.groupby(k + ["firm"])["prod"].nunique()
    sh = fp / fp.groupby(level=[0, 1]).transform("sum")
    b["hhi_prod"] = (sh ** 2).groupby(level=[0, 1]).sum()
    b["top_firm_share"] = sh.groupby(level=[0, 1]).max()
    return a.join(b).reset_index()


def s4_s5():
    raw = load_raw()
    raw = raw[(raw["unique_id"] != "999") & (raw["ds"] >= "2018-01-01")][["unique_id", "ds", "y"]] \
        .sort_values(["unique_id", "ds"])          # 필수 조건: 2018년 이후 자료만
    g = raw.groupby("unique_id")["y"]
    raw["cls_yoy"] = raw["y"] / g.shift(12) - 1
    s3_ = g.transform(lambda s: s.rolling(3).sum())
    raw["cls_g3"] = s3_ / s3_.groupby(raw["unique_id"]).shift(3) - 1
    s4 = shift_to(raw.rename(columns={"unique_id": "rep_cls"})[["rep_cls", "ds", "cls_yoy", "cls_g3"]], LAG)
    a = pd.read_parquet(OUT / "arimax_h1.parquet").sort_values(["unique_id", "ds"])
    a["cls_exceed"] = a["y"] / a["ARIMAX-hi-80"] - 1
    a["cls_exceed_flag"] = (a["y"] > a["ARIMAX-hi-80"]).astype(float)
    a["cls_n_exceed3"] = a.groupby("unique_id")["cls_exceed_flag"].transform(lambda s: s.rolling(3).sum())
    s5 = shift_to(a.rename(columns={"unique_id": "rep_cls"})[["rep_cls", "ds", "cls_exceed", "cls_exceed_flag",
                                                             "cls_n_exceed3"]], LAG)
    return s4, s5


def s6():
    u = pd.read_parquet(ROOT / "data/processed/usage_c4_month.parquet", columns=["ym", "c4", "qty"])
    u["ds"] = pd.to_datetime(u["ym"].astype(str), format="%Y%m")
    full = pd.MultiIndex.from_product([u["c4"].unique(), pd.date_range("2018-01-01", "2025-12-01", freq="MS")],
                                      names=["c4", "ds"])
    u = u.set_index(["c4", "ds"])["qty"].reindex(full).reset_index().sort_values(["c4", "ds"])
    g = u.groupby("c4")["qty"]
    u["c4_yoy"] = u["qty"] / g.shift(12) - 1
    r3 = g.transform(lambda s: s.rolling(3).sum())       # 한 달이라도 가려지면 결측
    u["c4_g3"] = r3 / r3.groupby(u["c4"]).shift(3) - 1
    u = u.replace([np.inf, -np.inf], np.nan)
    return shift_to(u[["c4", "ds", "c4_yoy", "c4_g3"]], LAG)


def s8(u):
    ev = pd.read_parquet(OUT / "events.parquet")
    ev["m"] = mi(ev["rm"])
    out = u[["c4", "ds", "rep_cls"]].copy()
    out["m"] = mi(out["ds"])
    by = ev.groupby("c4")["m"].apply(np.sort)
    n_past, since = [], []
    for c, m in zip(out["c4"].values, out["m"].values):
        arr = by.get(c)
        if arr is None:
            n_past.append(0); since.append(np.nan); continue
        k = np.searchsorted(arr, m, side="right")
        n_past.append(k); since.append(m - arr[k - 1] if k else np.nan)
    out["n_past"], out["m_since_last"] = n_past, since
    rep = pd.read_parquet(ROOT / "data/processed/map_c4_rep.parquet", columns=["c4", "rep_cls"]).set_index("c4")["rep_cls"]
    ev["rep_cls"] = ev["c4"].map(rep)
    cm = ev.dropna(subset=["rep_cls"]).groupby(["rep_cls", "m"]).size()
    own = ev.groupby(["c4", "m"]).size()
    tot = np.zeros(len(out))
    for k in range(12):                              # t-11 ~ t, 같은 약효군의 다른 성분
        mm = out["m"].values - k
        tot += cm.reindex(list(zip(out["rep_cls"], mm))).fillna(0).values
        tot -= own.reindex(list(zip(out["c4"], mm))).fillna(0).values
    out["peer_rep12"] = tot
    return out[["c4", "ds", "n_past", "m_since_last", "peer_rep12"]]


def export_usage_table(u, agg):
    """성분4자리 × 월 사용량 통계에 급여목록 집계 변수를 붙인 표 (같은 달 기준, 시차 없음, 참고·탐색용)"""
    us = pd.read_parquet(ROOT / "data/processed/usage_c4_month.parquet", columns=["ym", "c4", "qty", "amt", "pat"])
    us["ds"] = pd.to_datetime(us["ym"].astype(str), format="%Y%m")
    pm = pd.read_parquet(OUT / "products_month.parquet", columns=["ds", "prod", "c4", "price"])
    pr = pm[pm["price"] > 0].drop_duplicates(["ds", "prod"]).groupby(["ds", "c4"])["price"].mean().rename("price_mean")
    t = u[["c4", "ds", "rep_cls", "status", "nf", "npd"]].merge(us.drop(columns="ym"), on=["c4", "ds"], how="left") \
        .merge(pr.reset_index(), on=["c4", "ds"], how="left").merge(agg, on=["c4", "ds"], how="left")
    t.insert(1, "ym", t.pop("ds").dt.strftime("%Y-%m"))
    t = t.rename(columns={"nf": "n_firm", "npd": "n_prod"})
    f = OUT / "usage_c4_month_benefit.csv"
    t.to_csv(f, index=False, encoding="utf-8-sig")
    print("저장:", f, t.shape)


def main():
    u = pd.read_parquet(OUT / "panel.parquet")
    f = u.copy()
    f["single_firm"] = (f["nf"] == 1).astype(int)
    f = f.merge(s1(u), on=["c4", "ds"], how="left")
    st, tr = s2()
    f = f.merge(st, on=["c4", "ds"], how="left").merge(tr, on=["c4", "ds"], how="left")
    f[["n_trans12", "n_to_hidden12", "n_to_public12"]] = f[["n_trans12", "n_to_hidden12", "n_to_public12"]].fillna(0)
    f.loc[f["ds"] < "2019-03-01", ["n_trans12", "n_to_hidden12", "n_to_public12"]] = np.nan   # 12개월 창이 2018.01 이전
    f = f.merge(s3(), on=["c4", "ds"], how="left")
    s4, s5 = s4_s5()
    f = f.merge(s4, on=["rep_cls", "ds"], how="left").merge(s5, on=["rep_cls", "ds"], how="left")
    f = f.merge(s6(), on=["c4", "ds"], how="left")
    f = f.merge(s8(u), on=["c4", "ds"], how="left")
    agg = s9()
    f = f.merge(agg, on=["c4", "ds"], how="left")
    export_usage_table(u, agg)
    f["cls_major"] = f["rep_cls"].str[0]
    f["pre2022"] = (f["ds"] < "2022-01-01").astype(int)
    # 증가율 극단값(분모가 0에 가까운 경우)은 -1 ~ 3으로 자른다 (로지스틱 회귀 표준화가 흔들리지 않게)
    for c in ["c4_yoy", "c4_g3", "cls_yoy", "cls_g3", "p_chg12", "cls_exceed"]:
        f[c] = f[c].clip(-1, 3)
    for c in ["alloc_uncertain", "multi_nonminor", "cut12"]:
        f[c] = f[c].astype(float)
    for c in CATS:
        f[c] = f[c].astype("category")
    assert len(f) == len(u)
    f.to_parquet(OUT / "features.parquet", index=False)

    v = f[(f["ds"] >= "2022-01-01") & ~f["ongoing"]]
    cols = [c for g in GROUPS.values() for c in g]
    print("변수", len(cols), "| 2022~2025 대상", len(v))
    print("결측 비율 (2022~2025):")
    print(v[cols].isna().mean().round(3).to_string())
    print("결측 비율 (2018~2021):")
    w = f[(f["ds"] < "2022-01-01") & ~f["ongoing"]]
    print(w[cols].isna().mean().round(3)[lambda s: s > 0].to_string())


if __name__ == "__main__":
    main()
