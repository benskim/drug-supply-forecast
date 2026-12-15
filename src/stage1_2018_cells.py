"""1단계(학습 시작 2018, 2단계와 같은 분할) 보강: 정보 × 모델 2×2와 묶음별 오차

- ARIMA(근무일수 없음) 대 ARIMAX(근무일수): 같은 AutoARIMA, 외생변수 유무만 다름
- LightGBM 기본+계절성(G5) 대 G5+근무일수(GW): 로그 차분(N2), 시드 0~2
- 묶음별(호흡기·감염 13, 만성질환 4, 기타 90) 시험 평균 RMSSE
- LightGBM 최종(시드 0)이 ETS보다 가장 크게 이긴·진 약효군
입력: data/processed/stage1_2018/{stat,lgbm}_*.parquet (stage1_2018.py 산출)
출력: data/processed/stage1_2018/cells_*.parquet, cells_summary.parquet, bundles.parquet
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
import numpy as np
import pandas as pd
from statsforecast import StatsForecast
from statsforecast.models import AutoARIMA
from stage1_common import build_panel, eligibility, load_raw, run_cv, LGB_PARAMS
from stage1_2018 import OUT, START, SCALE_END, SPLITS, SEEDS, N_JOBS, data_for, node_rmsse, boot_med
from stage1_report_tables import bundle_of

CELLS = {"cell_none": ["G5"], "cell_wd": ["G5", "GW"]}


def predict(df):
    for split, cut in SPLITS.items():
        d = data_for(df, cut)
        f = OUT / f"cells_arima_{split}.parquet"
        if not f.exists():
            sf = StatsForecast(models=[AutoARIMA(season_length=12, alias="ARIMA")], freq="MS", n_jobs=N_JOBS)
            cv = sf.cross_validation(h=3, df=d[["unique_id", "ds", "y"]], n_windows=len(cut), step_size=1)
            assert sorted(cv["cutoff"].unique()) == cut
            cv.drop(columns="y").to_parquet(f, index=False)
            print(split, "ARIMA 완료", flush=True)
        for cname, g in CELLS.items():
            for seed in SEEDS:
                f = OUT / f"cells_{cname}_{split}_s{seed}.parquet"
                if f.exists():
                    continue
                cv = run_cv(d, g, "N2", len(cut), 1, params=dict(LGB_PARAMS, random_state=seed))
                assert sorted(cv["cutoff"].unique()) == cut
                cv.drop(columns="y").to_parquet(f, index=False)
                print(split, cname, "시드", seed, "완료", flush=True)


def frame(split):
    keys = ["unique_id", "ds", "cutoff"]
    m = pd.read_parquet(OUT / f"stat_{split}.parquet")
    m = m.merge(pd.read_parquet(OUT / f"cells_arima_{split}.parquet"), on=keys)
    for seed in SEEDS:
        l = pd.read_parquet(OUT / f"lgbm_{split}_s{seed}.parquet").drop(columns="y")
        m = m.merge(l[keys + ["LGBM"]].rename(columns={"LGBM": f"LGBM_s{seed}"}), on=keys)
        for cname in CELLS:
            c = pd.read_parquet(OUT / f"cells_{cname}_{split}_s{seed}.parquet")
            m = m.merge(c[keys + ["LGBM"]].rename(columns={"LGBM": f"{cname}_s{seed}"}), on=keys)
    return m


def rm(m, col, sc):
    return node_rmsse(m, col, sc)["rmsse"]


def summarize(df):
    sc = df[df["ds"] <= SCALE_END].sort_values(["unique_id", "ds"])
    sc = (sc.groupby("unique_id")["y"].diff() ** 2).groupby(sc["unique_id"]).mean().rename("s_mse1")
    rows, bund = [], []
    for split in SPLITS:
        m = frame(split)
        per = {"ARIMA": rm(m, "ARIMA", sc), "ARIMAX": rm(m, "ARIMAX", sc), "ETS": rm(m, "ETS", sc)}
        for k in list(CELLS) + ["LGBM"]:
            rs = [rm(m, f"{k}_s{s}", sc) for s in SEEDS]
            per[k] = sum(rs) / len(rs)
            per[k + "_seedrange"] = (min(r.mean() for r in rs), max(r.mean() for r in rs))
        pairs = [("ARIMA", "ARIMAX"), ("cell_none", "cell_wd"), ("cell_none", "ARIMA"), ("cell_wd", "ARIMAX"),
                 ("LGBM", "ARIMAX")]
        for a, b in pairs:
            d = per[a] - per[b]
            med, lo, hi = boot_med(d)
            rows.append(dict(split=split, a=a, b=b, mean_a=per[a].mean(), mean_b=per[b].mean(),
                             change=per[b].mean() / per[a].mean() - 1, diff_med=med, lo=lo, hi=hi,
                             b_better=(d > 0).mean()))
        for k in ["cell_none", "cell_wd", "LGBM"]:
            print(split, k, "시드 범위", np.round(per[k + "_seedrange"], 3))
        if split == "test":
            b = pd.Series({u: bundle_of(u) for u in per["ARIMAX"].index}, name="bundle")
            t = pd.DataFrame({k: per[k] for k in ["ETS", "ARIMA", "ARIMAX", "LGBM"]}).join(b)
            g = t.groupby("bundle").agg(["mean", "size"])
            bund = t
            print(g.round(3).to_string())
            for bn in ["호흡기·감염", "만성질환"]:
                s = t[t["bundle"] == bn]
                print(bn, "LGBM이 ETS보다 나은 약효군", int((s["LGBM"] < s["ETS"]).sum()), "/", len(s),
                      "ARIMAX가 ETS보다 나은", int((s["ARIMAX"] < s["ETS"]).sum()))
            s0 = rm(m, "LGBM_s0", sc)
            ratio = (s0 / per["ETS"]).sort_values()
            print("LGBM(s0)/ETS 최소 3:", ratio.head(3).round(3).to_dict(), "최대 3:", ratio.tail(3).round(3).to_dict())
            print("LGBM(s0)이 ETS보다 나은 비율", round(float((s0 < per["ETS"]).mean()), 3))
    res = pd.DataFrame(rows)
    res.to_parquet(OUT / "cells_summary.parquet", index=False)
    bund.to_parquet(OUT / "bundles.parquet")
    pd.set_option("display.width", 250)
    print(res.round(3).to_string())


def main():
    ids = eligibility(load_raw()).query("eligible").index.tolist()
    df = build_panel(ids)
    df = df[df["ds"] >= START].reset_index(drop=True)
    if "--summary" not in sys.argv:
        predict(df)
    summarize(df)


if __name__ == "__main__":
    main()
