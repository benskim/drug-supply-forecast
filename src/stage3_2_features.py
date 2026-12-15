"""3-2단계 변수: 9자리 주성분코드 × 월 (docs/stage3_2_design.md 5절)

묶음
  A  처방 통계 (4자리, t-3월): 처방건수·총사용량·처방금액 log1p, 금액÷사용량 log, 각 전년 같은 달 대비 증가율
  A2 약효군 수요 (3-1단계 S4·S5 그대로): cls_yoy, cls_g3, cls_exceed, cls_exceed_flag, cls_n_exceed3
  B  가격 (9자리, t월): 평균·최저·최고 상한금액 log, 최고÷최저, 12개월 변화율(제품별 log 비 중앙값),
     이번 달 인하금액(원)·인하율(%), 최근 12개월 누적 인하금액·인하율, 12개월 인하 횟수, 마지막 인하 후 개월 수
  C  대체재·시장 구조: 품목 수, 업체 수, 업체 1개, 업체 수 3·12개월 변화, 12개월 진입·이탈 업체 수, 1위 업체 품목 비율,
     함량만 다른 코드 수, 4자리+투여경로+제형 단위 품목 수·업체 수
  D  행정처분 (비고 칸, t월 목록): 급여정지·집행정지 적용 중 비율과 12개월 이력, 예정 금액 있음, 산정불가 있음
  E  제품 특성: 복합제 비율, 전문의약품 비율, 신약 비율, 첫 등재 후 개월 수, 12개월 안 재등재, 목록정비전코드 비율
  F  과거 보고 이력: 이 9자리 코드의 과거 보고 달 수, 마지막 보고 후 개월 수, 같은 약효군 다른 성분 12개월 보고 수(3-1 그대로)
  G  9자리 코드 구성(각각 변수): 성분(앞 4자리), 함량 일련번호(5~6), 투여경로(7), 제형(8~9),
     실제 함량(급여목록 주성분명에서 읽은 값의 log, mg·mL·I.U 단위로 환산), 같은 성분·경로·제형 안 함량 순위(0~1)
  G2 분류: 대표 약효군, ATC 2단계
  기간: 변화를 보는 변수는 최근 3개월과 최근 12개월 두 기간으로 만든다(처방 통계는 t-3월 값과 그 전년 같은 달 대비)
라벨: y3 (주 학습: 4자리 새 공급부족이 이어진 9자리 코드), y3_c4 (평가: 4자리, R5-3 수정 라벨), ongoing (4자리)
산출: data/processed/stage3_2/features_c9.parquet (2022.01~2025.12)
"""
import sys, re, glob
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data/processed/stage3_2"
R5 = ROOT / "data/processed/revision/r5/stage3"
START = pd.Timestamp("2022-01-01")
mi = lambda ds: ds.dt.year * 12 + ds.dt.month
GROUPS = {
    "A": ["u_cnt", "u_qty", "u_amt", "u_unit", "u_cnt_yoy", "u_qty_yoy", "u_amt_yoy", "u_unit_yoy"],
    "A2": ["cls_yoy", "cls_g3", "cls_exceed", "cls_exceed_flag", "cls_n_exceed3"],
    "B": ["lp_mean", "lp_min", "lp_max", "p_ratio", "p_chg3", "p_chg12", "cut_amt", "cut_rate", "cut_amt3",
          "cut_rate3", "n_cut3", "cut_amt12", "cut_rate12", "n_cut12", "m_since_cut"],
    "C": ["npd", "nf", "single_firm", "d_nf3", "d_nf12", "entry3", "exit3", "entry12", "exit12", "top_firm_share",
          "n_str_sib", "unit_npd", "unit_nf"],
    "D": ["sh_suspend", "suspend3", "suspend12", "sh_stay", "stay3", "stay12", "sh_sched", "sh_unpriced"],
    "E": ["sh_combo", "sh_rx", "sh_newdrug", "m_since_first", "relist12", "sh_prevcode"],
    "F": ["n_past9", "m_since_last9", "peer_rep12"],
    "G": ["ingr", "str_serial", "route", "form", "str_lval", "str_rank"],
    "G2": ["rep_cls", "atc_l2"],
}
CATS = ["ingr", "str_serial", "route", "form", "rep_cls", "atc_l2"]
UNIT_MUL = {"g": ("mg", 1000), "mg": ("mg", 1), "mcg": ("mg", 1e-3), "μg": ("mg", 1e-3), "ug": ("mg", 1e-3),
            "KI.U": ("IU", 1000), "MI.U": ("IU", 1e6), "I.U": ("IU", 1), "IU": ("IU", 1), "mL": ("mL", 1),
            "ml": ("mL", 1), "L": ("mL", 1000)}


def strength_table():
    """9자리 코드별 실제 함량: 주성분명 '성분명   0.5g(0.1g/mL)'에서 마지막 칸의 첫 양"""
    fr = [pd.read_parquet(f, columns=["주성분코드", "주성분명", "기준일자"])
          for f in sorted(glob.glob(str(ROOT / "data/benefit/benefit_snapshot_table_*.parquet")))]
    b = pd.concat(fr).sort_values("기준일자").drop_duplicates("주성분코드", keep="last")
    rx = re.compile(r"^([\d.]+)\s*(KI\.U|MI\.U|I\.U|IU|mcg|μg|ug|mg|mL|ml|g|L)(?![a-zA-Z])")
    def parse(x):
        if not isinstance(x, str):
            return (np.nan, None)
        tail = re.split(r"\s{2,}", x.strip())[-1].strip()
        m = rx.match(tail)
        if not m:
            return (np.nan, None)
        u, mul = UNIT_MUL[m.group(2)]
        try:
            return (float(m.group(1)) * mul, u)
        except ValueError:
            return (np.nan, None)
    v = b["주성분명"].map(parse)
    return pd.DataFrame({"c9": b["주성분코드"].astype(str).str.strip().str.upper(),
                         "str_val": [a for a, _ in v], "str_unit": [c for _, c in v]}).drop_duplicates("c9")


def shifted(df, keys, cols, k, suffix):
    d = df[keys + ["m"] + cols].copy()
    d["m"] = d["m"] + k
    return d.rename(columns={c: f"{c}{suffix}" for c in cols})


def remarks():
    """제품-월 비고: 2022~2025 스냅숏 + 2021 월별 엑셀(12개월 이력용)"""
    fr = [pd.read_parquet(f, columns=["제품코드", "주성분코드", "비고", "목록정비전코드", "기준일자"])
          for f in sorted(glob.glob(str(ROOT / "data/benefit/benefit_snapshot_table_*.parquet")))]
    b = pd.concat(fr)
    b["ds"] = pd.to_datetime(b["기준일자"]).dt.to_period("M").dt.to_timestamp()
    for fx in sorted((ROOT / "data/benefit").glob("*2021.*.xlsx")):
        y, mth = re.search(r"\((\d{4})\.(\d{1,2})\.", fx.name).groups()
        x = pd.read_excel(fx, dtype=str)
        x.columns = [str(c).strip() for c in x.columns]
        x = x[[c for c in ["제품코드", "주성분코드", "비고", "목록정비전코드"] if c in x.columns]]
        x["ds"] = pd.Timestamp(int(y), int(mth), 1)
        b = pd.concat([b, x])
    b["prod"] = b["제품코드"].astype(str).str.strip().str.replace(r"\.0$", "", regex=True)
    b["c9"] = b["주성분코드"].astype(str).str.strip().str.upper()
    t = b["비고"].fillna("").astype(str)
    pc = b["목록정비전코드"].astype(str).str.strip()
    out = pd.DataFrame({"ds": b["ds"], "prod": b["prod"], "c9": b["c9"],
                        "suspend": t.str.contains("급여정지|급여중지"), "stay": t.str.contains("집행정지"),
                        "sched": t.str.contains(r"\d+\.\s*\d+\.\s*\d+\.?\s*,?\s*[\d,]+\s*원"),
                        "unpriced": t.str.contains("산정불가"),
                        "prevcode": ~pc.isin(["", "nan", "None", "NaN"])})
    out.loc[out["ds"] < START, "prevcode"] = np.nan          # 2021 엑셀은 열 형식이 달라 쓰지 않음
    return out.drop_duplicates(["ds", "prod", "c9"])


def report_c9():
    """유효 보고(수정 반영)의 9자리 코드-달. 점검 1에서 만든 연결표"""
    lk = pd.read_csv(OUT / "precheck_report_c9.csv", dtype=str)
    lk["rm"] = pd.to_datetime(lk["rm"])
    lk["c9s"] = lk["c9s"].map(eval)
    return lk.explode("c9s").dropna(subset=["c9s"]).rename(columns={"c9s": "c9"})[["report_seq", "c4", "c9", "rm"]]


def build():
    pm = pd.read_parquet(ROOT / "data/processed/stage3/products_month.parquet")
    pm["c4"] = pm["c4"].astype(str)
    pm["m"] = mi(pm["ds"])
    first = pm.groupby("c9")["m"].min().rename("first_m")
    q = pm[pm["price"] > 0].copy()
    # ---------------- 코드-월 기본
    g = q.groupby(["c9", "ds", "m"])
    u = g.agg(c4=("c4", "first"), npd=("prod", "nunique"), nf=("firm", "nunique"), p_mean=("price", "mean"),
              p_min=("price", "min"), p_max=("price", "max"), sh_rx=("otc", lambda s: 1 - s.mean())).reset_index()
    top = q.groupby(["c9", "m", "firm"]).size().groupby(level=[0, 1]).max().rename("top_n")
    u = u.merge(top.reset_index(), on=["c9", "m"])
    u["top_firm_share"] = u["top_n"] / u["npd"]
    u["single_firm"] = (u["nf"] == 1).astype(float)
    u["lp_mean"], u["lp_min"], u["lp_max"] = np.log(u["p_mean"]), np.log(u["p_min"]), np.log(u["p_max"])
    u["p_ratio"] = u["p_max"] / u["p_min"]
    # ---------------- 가격 변화 (제품 단위 → 코드 평균)
    pp = q[["prod", "c9", "m", "price"]].drop_duplicates(["prod", "c9", "m"])
    pp = pp.merge(shifted(pp, ["prod", "c9"], ["price"], 1, "_p1"), on=["prod", "c9", "m"], how="left") \
           .merge(shifted(pp, ["prod", "c9"], ["price"], 3, "_p3"), on=["prod", "c9", "m"], how="left") \
           .merge(shifted(pp, ["prod", "c9"], ["price"], 12, "_p12"), on=["prod", "c9", "m"], how="left")
    pp["cut_amt"] = (pp["price_p1"] - pp["price"]).clip(lower=0)
    pp["cut_rate"] = pp["cut_amt"] / pp["price_p1"] * 100
    pp["lchg3"] = np.log(pp["price"] / pp["price_p3"])
    pp["lchg12"] = np.log(pp["price"] / pp["price_p12"])
    pc = pp.groupby(["c9", "m"]).agg(cut_amt=("cut_amt", "mean"), cut_rate=("cut_rate", "mean"),
                                     p_chg3=("lchg3", "median"), p_chg12=("lchg12", "median")).reset_index()
    u = u.merge(pc, on=["c9", "m"], how="left")
    acc = u[["c9", "m"]].copy()
    for w in (3, 12):
        acc[f"cut_amt{w}"], acc[f"cut_rate{w}"], acc[f"n_cut{w}"] = 0.0, 0.0, 0.0
    base = u[["c9", "m", "cut_amt", "cut_rate"]]
    for k in range(12):
        s = shifted(base, ["c9"], ["cut_amt", "cut_rate"], k, "_k")
        s = acc[["c9", "m"]].merge(s, on=["c9", "m"], how="left").fillna(0)
        for w in (3, 12):
            if k < w:
                acc[f"cut_amt{w}"] += s["cut_amt_k"].values
                acc[f"cut_rate{w}"] += s["cut_rate_k"].values
                acc[f"n_cut{w}"] += (s["cut_amt_k"].values > 0)
    u = u.merge(acc, on=["c9", "m"])
    u = u.sort_values(["c9", "m"])
    lastcut = u["m"].where(u["cut_amt"] > 0).groupby(u["c9"]).ffill()
    u["m_since_cut"] = u["m"] - lastcut
    # ---------------- 업체 변화
    for k, nm in [(3, "d_nf3"), (12, "d_nf12")]:
        u = u.merge(shifted(u, ["c9"], ["nf"], k, f"_{k}"), on=["c9", "m"], how="left")
        u[nm] = u["nf"] - u[f"nf_{k}"]
    fm = q[["c9", "m", "firm"]].drop_duplicates()
    for w in (3, 12):
        fw = fm.assign(m=fm["m"] + w)
        ent = fm.merge(fw, on=["c9", "m", "firm"], how="left", indicator=True)
        entry = ent[ent["_merge"] == "left_only"].groupby(["c9", "m"]).size().rename(f"entry{w}")
        ex = fw.merge(fm, on=["c9", "m", "firm"], how="left", indicator=True)
        exit_ = ex[ex["_merge"] == "left_only"].groupby(["c9", "m"]).size().rename(f"exit{w}")
        u = u.merge(entry.reset_index(), on=["c9", "m"], how="left").merge(exit_.reset_index(), on=["c9", "m"], how="left")
        had = u[f"nf_{w}"].notna()
        for c in [f"entry{w}", f"exit{w}"]:
            u[c] = u[c].fillna(0).where(had)
    # ---------------- 형제 코드·단위
    u["unit"] = u["c9"].str[:4] + u["c9"].str[6] + u["c9"].str[7:9]
    q["unit"] = q["c9"].str[:4] + q["c9"].str[6] + q["c9"].str[7:9]
    ug = q.groupby(["unit", "m"]).agg(unit_npd=("prod", "nunique"), unit_nf=("firm", "nunique"),
                                      n_code=("c9", "nunique")).reset_index()
    u = u.merge(ug, on=["unit", "m"], how="left")
    u["n_str_sib"] = u["n_code"] - 1
    # ---------------- 비고
    r = remarks()
    r["m"] = mi(r["ds"])
    pr = pm[["ds", "prod", "c9", "m"]].merge(r.drop(columns="ds"), on=["prod", "c9", "m"], how="left")
    for c in ["suspend", "stay", "sched", "unpriced"]:
        pr[c] = pr[c].astype(float)
    rr = pr.groupby(["c9", "m"]).agg(sh_suspend=("suspend", "mean"), sh_stay=("stay", "mean"), sh_sched=("sched", "mean"),
                                     sh_unpriced=("unpriced", "mean"), sh_prevcode=("prevcode", "mean")).reset_index()
    u = u.merge(rr, on=["c9", "m"], how="left")
    for src, dst in [("sh_suspend", "suspend"), ("sh_stay", "stay")]:
        h = {3: np.zeros(len(u)), 12: np.zeros(len(u))}
        for k in range(12):
            s = u[["c9", "m"]].merge(shifted(rr, ["c9"], [src], k, "_k"), on=["c9", "m"], how="left")[f"{src}_k"]
            hit = (s.fillna(0).values > 0).astype(float)
            for w in (3, 12):
                if k < w:
                    h[w] = np.maximum(h[w], hit)
        u[f"{dst}3"], u[f"{dst}12"] = h[3], h[12]
    u["sh_sched"] = (u["sh_sched"] > 0).astype(float).where(u["sh_sched"].notna())
    u["sh_unpriced"] = (u["sh_unpriced"] > 0).astype(float).where(u["sh_unpriced"].notna())
    # ---------------- 제품 특성 (허가정보)
    cmap = pd.read_parquet(ROOT / "data/dim_drug_code_map_26.parquet", columns=["제품코드(개정후)", "품목기준코드"]).dropna().astype(str)
    cmap["prod"] = cmap["제품코드(개정후)"].str.strip().str.replace(r"\.0$", "", regex=True)
    cmap = cmap.drop_duplicates("prod").set_index("prod")["품목기준코드"]
    info = pd.read_parquet(ROOT / "data/dim_drug_info_26.parquet", columns=["품목기준코드", "주성분", "신약구분"]).astype(str)
    info = info.drop_duplicates("품목기준코드").set_index("품목기준코드")
    qe = q[["c9", "m", "prod"]].copy()
    it = qe["prod"].astype(str).map(cmap)
    ing = it.map(info["주성분"])
    qe["combo"] = ing.map(lambda x: float(len([v for v in x.split("/") if v.strip()]) >= 2)
                          if isinstance(x, str) and x not in ("nan", "") else np.nan)
    qe["newdrug"] = it.map(info["신약구분"]).map({"Y": 1.0, "N": 0.0})
    e = qe.groupby(["c9", "m"]).agg(sh_combo=("combo", "mean"), sh_newdrug=("newdrug", "mean")).reset_index()
    u = u.merge(e, on=["c9", "m"], how="left")
    u["m_since_first"] = u["m"] - u["c9"].map(first)
    pres = set(zip(pm["c9"], pm["m"]))
    gap = np.zeros(len(u))
    for k in range(1, 13):
        gap = np.maximum(gap, np.fromiter(((c, mm - k) not in pres for c, mm in zip(u["c9"], u["m"])), float, len(u)))
    u["relist12"] = gap * (u["m"] - 12 > u["c9"].map(first)).astype(float)
    # ---------------- 과거 보고 이력 (9자리)
    rc = report_c9()
    rc["m"] = mi(rc["rm"])
    rcm = rc[["c9", "m"]].drop_duplicates().sort_values(["c9", "m"])
    by = rcm.groupby("c9")["m"].apply(np.sort)
    npast, since = [], []
    for c, mm in zip(u["c9"].values, u["m"].values):
        arr = by.get(c)
        if arr is None:
            npast.append(0); since.append(np.nan); continue
        k = np.searchsorted(arr, mm, side="right")
        npast.append(k); since.append(mm - arr[k - 1] if k else np.nan)
    u["n_past9"], u["m_since_last9"] = npast, since
    # ---------------- 4자리에서 오는 것: 처방 통계, 약효군 수요, peer, 라벨·진행 중
    us = pd.read_parquet(ROOT / "data/processed/usage_c4_month.parquet", columns=["ym", "c4", "qty", "amt", "cnt"])
    us["c4"] = us["c4"].astype(str)
    us["m"] = mi(pd.to_datetime(us["ym"].astype(str), format="%Y%m"))
    us["u_cnt"], us["u_qty"], us["u_amt"] = np.log1p(us["cnt"]), np.log1p(us["qty"]), np.log1p(us["amt"])
    us["u_unit"] = np.log(us["amt"] / us["qty"]).replace([np.inf, -np.inf], np.nan)
    us = us.merge(shifted(us, ["c4"], ["cnt", "qty", "amt"], 12, "_12"), on=["c4", "m"], how="left")
    for c in ["cnt", "qty", "amt"]:
        us[f"u_{c}_yoy"] = (us[c] / us[f"{c}_12"] - 1).replace([np.inf, -np.inf], np.nan).clip(-1, 3)
    unit12 = us[["c4", "m", "u_unit"]].assign(m=us["m"] + 12).rename(columns={"u_unit": "uu12"})
    us = us.merge(unit12, on=["c4", "m"], how="left")
    us["u_unit_yoy"] = (np.exp(us["u_unit"] - us["uu12"]) - 1).clip(-1, 3)
    ucols = GROUPS["A"]
    us3 = us[["c4", "m"] + ucols].assign(m=us["m"] + 3)            # t-3월 값
    u = u.merge(us3, on=["c4", "m"], how="left")
    f4 = pd.read_parquet(R5 / "features.parquet", columns=["c4", "ds", "y3", "y6", "ongoing", "rep_cls", "atc_l2",
                                                           "peer_rep12"] + GROUPS["A2"])
    f4["c4"] = f4["c4"].astype(str)
    f4 = f4.rename(columns={"y3": "y3_c4", "y6": "y6_c4"})
    u = u.merge(f4, on=["c4", "ds"], how="inner")                   # 999 제외·0단계 대응표는 3-1과 같음
    for c in ["rep_cls", "atc_l2"]:
        u[c] = u[c].astype(str)
    # 주 학습 라벨: 4자리 새 사건 → 그 사건 보고의 9자리 코드
    ev = pd.read_parquet(R5 / "events.parquet")
    ev["c4"] = ev["c4"].astype(str)
    newm = ev[ev["new"]][["c4", "rm"]]
    e9 = rc.merge(newm, on=["c4", "rm"])[["c9", "rm"]].drop_duplicates()
    s = set(zip(e9["c9"], mi(e9["rm"])))
    for nm, hi in [("y3", 3), ("y6", 6)]:
        y = np.zeros(len(u), bool)
        for k in range(1, hi + 1):
            y |= np.fromiter(((c, mm + k) in s for c, mm in zip(u["c9"], u["m"])), bool, len(u))
        u[nm] = y
    # ---------------- 고정 분류
    u["ingr"] = u["c4"]
    u["str_serial"] = u["c9"].str[4:6]
    u["route"] = u["c9"].str[6]
    u["form"] = u["c9"].str[7:9]
    st = strength_table()
    u = u.merge(st, on="c9", how="left")
    u["str_lval"] = np.log(u["str_val"])
    ok = u["str_val"].notna()
    gk = u[ok].groupby(["unit", "m", "str_unit"])["str_val"]
    n = gk.transform("size")
    u.loc[ok, "str_rank"] = ((gk.rank(method="average") - 1) / (n - 1)).where(n > 1, 0.5)   # 최저 0, 최고 1, 하나뿐 0.5
    u = u[u["ds"] >= START].reset_index(drop=True)
    for c in CATS:
        u[c] = u[c].astype("category")
    keep = ["c9", "c4", "ds", "y3", "y6", "y3_c4", "y6_c4", "ongoing", "unit", "p_mean", "p_min", "p_max", "str_val", "str_unit"] + \
           [c for g in GROUPS.values() for c in g]
    u = u[list(dict.fromkeys(keep))]
    u.to_parquet(OUT / "features_c9.parquet", index=False)
    v = u[~u["ongoing"]]
    print("코드-월", len(u), "| 진행 중 제외", len(v), "| y3", int(v["y3"].sum()))
    cols = [c for g in GROUPS.values() for c in g]
    print("빈칸 비율:\n", v[cols].isna().mean().round(3)[lambda s: s > 0].to_string())
    return u


if __name__ == "__main__":
    build()
