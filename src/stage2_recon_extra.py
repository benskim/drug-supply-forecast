"""2단계 사후 분석: 정합 방법 비교 (OLS, 구조 가중, 분산 가중, MinT 수축, 단순 합산).

목적: 정합 이득이 "노드 사이 오차 공분산"에서 오는지, "합계를 맞추는 것 자체"에서 오는지 가른다.
- 기본 예측: 본 실험과 같은 노드별 ARIMAX(근무일수). 새로 맞추지 않고 data/processed/stage2/base를 그대로 쓴다.
- 정합 행렬 P = (S'W⁻¹S)⁻¹S'W⁻¹ 에서 W만 바꾼다.
    OLS        W = I                       (모든 노드 오차가 같은 크기, 무상관)
    WLS_struct W = diag(S·1)               (노드 아래 맨 아래 노드 수. 추정 없음)
    WLS_var    W = diag(학습 기간 오차 분산)  (상관은 버림)
    MinT       W = 수축 공분산 (본 실험)
    BU         맨 아래 노드 예측만 씀 (본 실험)
- 점예측만 비교한다(예측구간은 만들지 않음).
- 사후 분석. 판정 원칙은 2단계와 같다(평균 RMSSE, 짝지은 차이 중앙값과 95% CI, 승률, 중앙값).

사용: python src/stage2_recon_extra.py
산출: data/processed/stage2/extra/
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
import numpy as np
import pandas as pd
from stage2_common import OUT, SPLITS, load_nodes, shrink_cov, mint_P, bu_P, scales, add_h, node_metrics
from stage2_report_tables import compare

XD = OUT / "extra"
XD.mkdir(exist_ok=True)
METHODS = ["ARIMAX", "ARIMAX_BU", "ARIMAX_OLS", "ARIMAX_WLSs", "ARIMAX_WLSv", "ARIMAX_MinT"]
NAMES = {"ARIMAX": "정합 없음", "ARIMAX_BU": "단순 합산", "ARIMAX_OLS": "OLS",
         "ARIMAX_WLSs": "구조 가중", "ARIMAX_WLSv": "분산 가중", "ARIMAX_MinT": "MinT 수축"}


def gls_P(S, w_diag):
    Wi = np.diag(1.0 / w_diag)
    return np.linalg.solve(S.T @ Wi @ S, S.T @ Wi)


def reconcile():
    y, Sdf, meta = load_nodes()
    ids = list(Sdf.index)
    S = Sdf.values
    bottom = np.array([u[0] != "G" for u in ids])
    P = {"ARIMAX_BU": bu_P(S, bottom),
         "ARIMAX_OLS": gls_P(S, np.ones(len(ids))),
         "ARIMAX_WLSs": gls_P(S, S.sum(1).astype(float))}
    rows = []
    for split, cutoffs in SPLITS.items():
        for cutoff in cutoffs:
            fc = pd.read_parquet(OUT / "base" / f"{split}_{cutoff:%Y%m}.parquet")
            fv = pd.read_parquet(OUT / "base" / f"fitted_{split}_{cutoff:%Y%m}.parquet")
            ds = sorted(fc["ds"].unique())
            E = (fv.assign(e=fv["y"] - fv["ARIMAX"]).pivot(index="ds", columns="unique_id", values="e")[ids]
                 .dropna())
            W, lam = shrink_cov(E.values)
            Pc = dict(P)
            Pc["ARIMAX_MinT"] = mint_P(S, W)
            Pc["ARIMAX_WLSv"] = gls_P(S, np.diag(E.values.T @ E.values / len(E)))
            yh = fc.pivot(index="unique_id", columns="ds", values="ARIMAX").reindex(index=ids, columns=ds).values
            out = fc[["unique_id", "ds", "y", "ARIMAX"]].copy()
            for name, Pm in Pc.items():
                yt = S @ Pm @ yh
                m = pd.DataFrame(yt, index=ids, columns=ds).stack().rename(name)
                m.index.names = ["unique_id", "ds"]
                out = out.merge(m.reset_index(), on=["unique_id", "ds"], how="left")
            out["cutoff"], out["split"] = cutoff, split
            rows.append(out)
            print(split, f"{cutoff:%Y-%m}", "λ", round(lam, 3), flush=True)
    res = pd.concat(rows, ignore_index=True)
    res.to_parquet(XD / "recon_methods.parquet", index=False)
    return res


def main():
    y, Sdf, meta = load_nodes()
    sc = scales(y)
    f = XD / "recon_methods.parquet"
    res = pd.read_parquet(f) if f.exists() else reconcile()
    res = add_h(res)

    # 본 실험 결과와 일치 확인 (MinT, BU)
    old = pd.read_parquet(OUT / "recon_all.parquet")[["unique_id", "ds", "cutoff", "ARIMAX_MinT", "ARIMAX_BU"]]
    chk = res.merge(old, on=["unique_id", "ds", "cutoff"], suffixes=("", "_old"))
    for c in ["ARIMAX_MinT", "ARIMAX_BU"]:
        rel = ((chk[c] - chk[c + "_old"]).abs() / chk[c + "_old"].abs().clip(lower=1)).max()
        print(f"본 실험과 일치 확인 {c}: 최대 상대 차이 {rel:.2e}")

    tabs = {}
    for split, d in res.groupby("split"):
        t = pd.DataFrame({(m, "rmsse"): node_metrics(d, m, sc)["rmsse"] for m in METHODS})
        tabs[split] = t
        t.to_parquet(XD / f"node_rmsse_{split}.parquet")

    mm = meta.set_index("unique_id")
    rows = []
    for split, t in tabs.items():
        for level in ["group", "comp", "resid"]:
            for ref in ["ARIMAX", "ARIMAX_MinT"]:
                for m in METHODS:
                    if m == ref:
                        continue
                    r = compare(t, meta, m, ref, level)
                    r.update(split=split, name=NAMES[m], ref_name=NAMES[ref])
                    rows.append(r)
    out = pd.DataFrame(rows)
    out.to_parquet(XD / "compare.parquet", index=False)

    # 약효군 수준 2×2 (성분 소속 × 공개·비공개 전환), 시험, 정합 없음 대비 이득률 중앙값과 승률
    t = tabs["test"]
    g = mm[mm["level"] == "group"].copy()
    g["소속"] = g["judg"].map({"깨끗": "단일", "조건부": "다중"})
    sub = []
    for (a, b), gg in g.groupby(["소속", "trans_test"]):
        base = t[("ARIMAX", "rmsse")].reindex(gg.index)
        for m in METHODS[1:]:
            x = t[(m, "rmsse")].reindex(gg.index)
            sub.append(dict(소속=a, 전환=b, n=len(gg), method=NAMES[m], diff_med=float((x - base).median()),
                            gain_med=float((x / base - 1).median()), win=float((x < base).mean())))
    sub = pd.DataFrame(sub)
    sub.to_parquet(XD / "by_2x2.parquet", index=False)

    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)
    cols = ["split", "level", "name", "ref_name", "n", "mean_a", "mean_b", "mean_chg", "median_a",
            "diff_med", "med_lo", "med_hi", "win_a", "tie"]
    print(out[cols].round(4).to_string())
    print(sub.pivot_table(index=["소속", "전환", "n"], columns="method", values="gain_med").round(4).to_string())
    print(sub.pivot_table(index=["소속", "전환", "n"], columns="method", values="win").round(2).to_string())


if __name__ == "__main__":
    main()
