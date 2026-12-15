"""1단계 보고서(템플릿 v2) 수치 산출
- 시드 범위(LGBM 최종, 그림 2 LGBM 2칸, 앙상블), 2×2, 공정 baseline(ARIMAX_wd) 대비 승률
- bootstrap CI: ARIMAX_wd vs 앙상블(ETS_wd+LGBM), 약효군 단위 paired, 시험
- 코로나 처리 A vs 1+C (검증·시험, 묶음별)
- 목표 월 구간별 오차 (검증: 코로나 여파 / 이후, 시험: 의료 공백 / 그 외)
- 이상치 재점검(2017~), 이상치 약효군 제외 민감도, 오염도≥10% 제외 민감도
- 대상 시계열 요약통계, 제외분 비중, 창별 학습 행 수
출력: data/processed/stage1/report/*.parquet, 표준출력
"""
import sys, json
sys.path.insert(0, str(__import__("pathlib").Path(__file__).parent))
import numpy as np
import pandas as pd
from stage1_common import (ROOT, build_panel, eligibility, load_raw, scales, series_metrics, summarize, add_h, OUT,
                           VAL_END, DATA_START)

SD = OUT / "seeds"
RD = OUT / "report"
RD.mkdir(exist_ok=True)
SEEDS = range(5)
CW = {"val": 6, "test": 12}
pd.set_option("display.width", 250)


def bundle_of(uid):
    if uid in ["222", "229", "114", "141"] or uid.startswith("61"):
        return "호흡기·감염"
    if uid in ["214", "218", "219", "396"]:
        return "만성질환"
    return "기타"


def load_base(split):
    a = pd.read_parquet(OUT / f"addon_{split}_all.parquet")
    if "y" not in a.columns:
        a = a.rename(columns={"y_x": "y"}).drop(columns="y_y")
    ar = pd.read_parquet(OUT / f"arima_{split}.parquet").drop(columns="y")
    return a.merge(ar, on=["unique_id", "ds", "cutoff"])


def seed_frame(split, kind, seed):
    f = SD / f"{kind}_{split}_s{seed}.parquet"
    return pd.read_parquet(f) if f.exists() else None


def with_seed_models(base, split):
    """시드별 LGBM 최종·셀·앙상블 열을 base에 붙인다."""
    m = base.copy()
    names = {"final": [], "cell_none": [], "cell_wd": [], "ens": []}
    for s in SEEDS:
        for kind in ["final", "cell_none", "cell_wd"]:
            cv = seed_frame(split, kind, s)
            if cv is None:
                continue
            ren = {c: c.replace("LGBM", f"{kind}_s{s}") for c in cv.columns if c.startswith("LGBM")}
            m = m.merge(cv.drop(columns="y").rename(columns=ren), on=["unique_id", "ds", "cutoff"])
            names[kind].append(f"{kind}_s{s}")
        if f"final_s{s}" in m:
            e, L = "ETS_wd", f"final_s{s}"
            m[f"ens_s{s}"] = (m[e] + m[L]) / 2
            m[f"ens_s{s}-lo-80"] = (m[f"{e}-lo-80"] + m[f"{L}-lo-80"]) / 2
            m[f"ens_s{s}-hi-80"] = (m[f"{e}-hi-80"] + m[f"{L}-hi-80"]) / 2
            names["ens"].append(f"ens_s{s}")
    return m, names


def boot_ci(diff: pd.Series, n=10000, seed=0):
    rng = np.random.default_rng(seed)
    v = diff.values
    bs = v[rng.integers(0, len(v), (n, len(v)))].mean(axis=1)
    return float(v.mean()), float(np.quantile(bs, 0.025)), float(np.quantile(bs, 0.975))


def main():
    raw = load_raw()
    el = eligibility(raw)
    ids = el.query("eligible").index.tolist()
    df = build_panel(ids)
    sc = scales(df)
    out = {}

    # ---------------- 대상·제외·요약통계
    tot = raw.groupby("unique_id")["y"].sum() if "unique_id" in raw else None
    if tot is not None:
        ex = el.assign(qty=tot.reindex(el.index).fillna(0))
        ex["reason"] = ex["reason"].replace("", "대상")
        exs = ex.groupby("reason").agg(n=("qty", "size"), qty=("qty", "sum"))
        exs["qty_share_%"] = 100 * exs["qty"] / exs["qty"].sum()
        print("== 제외 사유별 개수와 수량 비중 (2017~2025)\n", exs.round(3).to_string())
        exs.to_parquet(RD / "exclusion.parquet")
    g = df.groupby("unique_id")["y"]
    stats = pd.DataFrame({"월 평균 수량(천개)": g.mean(), "길이(개월)": g.size(),
                          "0 비율": g.apply(lambda s: (s == 0).mean()), "변동계수": g.std() / g.mean()})
    qs = stats.quantile([0, .25, .5, .75, 1]).T
    qs.columns = ["최소", "25%", "중앙값", "75%", "최대"]
    print("== 대상 시계열 요약통계\n", qs.round(3).to_string())
    qs.to_parquet(RD / "series_stats.parquet")

    # ---------------- 이상치 재점검 (2017~): 중심 13개월 이동 중앙값 대비 5배 초과 또는 1/5 미만
    d = df.sort_values(["unique_id", "ds"]).copy()
    med = d.groupby("unique_id")["y"].transform(lambda s: s.rolling(13, center=True, min_periods=7).median())
    ratio = d["y"] / med
    d["outlier"] = ((ratio > 5) | (ratio < 0.2)) & (med > 0)
    ol = d[d["outlier"]][["unique_id", "ds", "y"]].assign(ratio=ratio[d["outlier"]])
    print("== 이상치(2017~):", len(ol), "건,", ol["unique_id"].nunique(), "개 약효군")
    print(ol.round(2).to_string())
    ol.to_parquet(RD / "outliers.parquet", index=False)
    ol_ids = sorted(ol["unique_id"].unique())

    # ---------------- 검증·시험 지표
    cd = pd.read_parquet(ROOT / "data/processed/class_diagnostics.parquet")
    contam = [i for i in ids if i in cd.index[cd["sens_exclude"]]]
    rows, per, segs, hz = [], {}, [], []
    main_models = ["SeasonalNaive", "AutoETS", "AutoARIMA", "ETS_wd", "ARIMAX_wd", "LGBM_cw6" , "LGBM_cw12",
                   "ENS_ETSwd_LGBM"]
    for split in ["val", "test"]:
        m, names = with_seed_models(load_base(split), split)
        m = add_h(m)
        models = [x for x in main_models if x in m] + sum(names.values(), [])
        per[split] = {}
        for mod in models:
            sm = series_metrics(m, mod, sc)
            per[split][mod] = sm
            rows.append(dict(split=split, model=mod, **summarize(sm)))
            for h in [1, 2, 3]:
                hz.append(dict(split=split, model=mod, h=h, **summarize(series_metrics(m[m["h"] == h], mod, sc))))
        # 목표 월 구간
        if split == "test":
            cuts = {"의료 공백(2024.03~2025.09)": m["ds"].between("2024-03-01", "2025-09-01")}
        else:
            cuts = {"코로나 여파(2021.12~2023.05)": m["ds"] <= "2023-05-01"}
        for nm, mask in cuts.items():
            for lab, mk in [(nm, mask), ("그 외", ~mask)]:
                for mod in ["AutoETS", "ARIMAX_wd", "LGBM_cw12" if split == "test" else "LGBM_cw6", "ENS_ETSwd_LGBM"]:
                    sm = series_metrics(m[mk], mod, sc)
                    segs.append(dict(split=split, seg=lab, model=mod, n_months=m.loc[mk, "ds"].nunique(),
                                     rmsse=sm["rmsse"].mean(),
                                     win_vs_ARIMAX=(sm["rmsse"] < series_metrics(m[mk], "ARIMAX_wd", sc)["rmsse"]).mean()))
        out[split] = (m, names)
    res = pd.DataFrame(rows)
    res.to_parquet(RD / "summary_all.parquet", index=False)
    pd.DataFrame(hz).to_parquet(RD / "by_h_all.parquet", index=False)
    segs = pd.DataFrame(segs)
    segs.to_parquet(RD / "segments.parquet", index=False)
    print("== 목표 월 구간별\n", segs.round(4).to_string())

    # ---------------- 시드 요약
    srows = []
    for split in ["val", "test"]:
        _, names = out[split]
        for kind, cols in names.items():
            if not cols:
                continue
            r = res[(res["split"] == split) & res["model"].isin(cols)]
            srows.append(dict(split=split, kind=kind, n=len(cols), mean=r["rmsse_mean"].mean(),
                              min=r["rmsse_mean"].min(), max=r["rmsse_mean"].max(), sd=r["rmsse_mean"].std(),
                              median_mean=r["rmsse_median"].mean(), cov80=r["cov80"].mean() if "cov80" in r else np.nan))
    seeds = pd.DataFrame(srows)
    seeds.to_parquet(RD / "seed_summary.parquet", index=False)
    print("== 시드 요약\n", seeds.round(4).to_string())

    # ---------------- 승률(공정 baseline ARIMAX_wd 대비, 시험) + bootstrap CI
    pt = per["test"]
    base = pt["ARIMAX_wd"]["rmsse"]
    wins = {k: float((v["rmsse"] < base).mean()) for k, v in pt.items()}
    wv = per["val"]
    wins_val = {k: float((v["rmsse"] < wv["ARIMAX_wd"]["rmsse"]).mean()) for k, v in wv.items()}
    w = pd.DataFrame({"test": pd.Series(wins), "val": pd.Series(wins_val)})
    w.to_parquet(RD / "wins_vs_arimax.parquet")
    print(f"== ARIMAX_wd 대비 승률 (n={len(ids)})\n", w.round(3).to_string())
    ens_cols = out["test"][1]["ens"]
    ci = {}
    for lab, col in [("ENS(seed0)", "ENS_ETSwd_LGBM")] + ([("ENS(seed평균 RMSSE)", None)] if ens_cols else []):
        if col:
            e = pt[col]["rmsse"]
        else:
            e = pd.concat([pt[c]["rmsse"] for c in ens_cols], axis=1).mean(axis=1)
        ci[lab] = boot_ci(e - base)
    ci = pd.DataFrame(ci, index=["mean_diff", "lo95", "hi95"]).T
    ci.to_parquet(RD / "bootstrap_ci.parquet")
    print("== bootstrap 95% CI (앙상블 − ARIMAX_wd, 약효군 단위 paired, 10,000회)\n", ci.round(4).to_string())

    # ---------------- 민감도: 이상치·오염도 제외
    sens = []
    for lab, keep in [("전체", ids), ("이상치 약효군 제외", [i for i in ids if i not in ol_ids]),
                      ("오염도≥10% 제외", [i for i in ids if i not in contam])]:
        r = {k: pt[k]["rmsse"].reindex(keep).mean() for k in ["AutoETS", "ARIMAX_wd", "LGBM_cw12", "ENS_ETSwd_LGBM"]}
        r["n"] = len(keep)
        r["ENS_win_vs_ARIMAX"] = float((pt["ENS_ETSwd_LGBM"]["rmsse"].reindex(keep)
                                        < pt["ARIMAX_wd"]["rmsse"].reindex(keep)).mean())
        sens.append(dict(set=lab, **r))
    sens = pd.DataFrame(sens)
    sens.to_parquet(RD / "sensitivity.parquet", index=False)
    print("== 민감도 (시험)\n", sens.round(4).to_string())

    # ---------------- 묶음별 (시험, ARIMAX 기준)
    b = pd.DataFrame({k: v["rmsse"] for k, v in pt.items()})
    b["bundle"] = b.index.map(bundle_of)
    bt = b.groupby("bundle")[["AutoETS", "ARIMAX_wd", "LGBM_cw12", "ENS_ETSwd_LGBM"]].mean()
    bt["n"] = b.groupby("bundle").size()
    bt["LGBM_win_vs_ETS"] = b.assign(w=b["LGBM_cw12"] < b["AutoETS"]).groupby("bundle")["w"].mean()
    bt["ENS_win_vs_ARIMAX"] = b.assign(w=b["ENS_ETSwd_LGBM"] < b["ARIMAX_wd"]).groupby("bundle")["w"].mean()
    bt.to_parquet(RD / "bundles.parquet")
    print("== 묶음별 (시험)\n", bt.round(4).to_string())

    # ---------------- 코로나 처리 A vs 1+C
    cr = []
    for split in ["val", "test"]:
        f = SD / f"final_1C_{split}_s0.parquet"
        a0 = seed_frame(split, "final", 0)
        if not f.exists() or a0 is None:
            continue
        for lab, cv in [("A", a0), ("1+C", pd.read_parquet(f))]:
            sm = series_metrics(cv, "LGBM", sc)
            sm["bundle"] = sm.index.map(bundle_of)
            r = dict(split=split, method=lab, 전체=sm["rmsse"].mean(), cov80=sm["cov80"].mean())
            r.update(sm.groupby("bundle")["rmsse"].mean().to_dict())
            cr.append(r)
    if cr:
        cr = pd.DataFrame(cr)
        cr.to_parquet(RD / "covid_A_vs_1C.parquet", index=False)
        print("== 코로나 처리 A vs 1+C (LGBM 최종, 시드 0)\n", cr.round(4).to_string())

    # ---------------- 창별 학습 행 수 (dropna=False: 결측 시차 행 유지)
    ex = []
    for split, (cutoffs) in [("val", sorted(out["val"][0]["cutoff"].unique())),
                             ("test", sorted(out["test"][0]["cutoff"].unique()))]:
        n = [int((df["ds"] <= c).sum()) for c in cutoffs]
        ex.append(dict(split=split, n_windows=len(cutoffs), first_cutoff=str(cutoffs[0])[:7],
                       last_cutoff=str(cutoffs[-1])[:7], rows_min=min(n), rows_max=max(n)))
    print("== 창별 학습 행 수\n", pd.DataFrame(ex).to_string())


if __name__ == "__main__":
    main()
