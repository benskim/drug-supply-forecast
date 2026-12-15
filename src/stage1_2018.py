"""1단계 재실행: 2018.01 학습 시작, 2단계와 같은 분할 (2단계 후속 과제 '1단계 2018 재실행')

- 대상: 1단계와 같은 약효군 107개 (223·999 제외)
- 학습: 2018.01부터 예측 시점까지. RMSSE 척도: 2018.01~2021.12 전월 차분 (2단계와 같음)
- 분할: 검증 예측 시점 2022.12~2023.11 매월 12회, 시험 2024.02~2025.09 매월 20회, 예측 거리 1~3개월
- 모델: SeasonalNaive, ETS (비교 기준), 근무일수 보정 ETS, ARIMAX(근무일수),
        LightGBM 1단계 최종 구성(N2, G1+G2+G5+G8, 다시 고르지 않음, 시드 0~2),
        앙상블 B = (근무일수 보정 ETS + LightGBM) / 2
- 산출: data/processed/stage1_2018/

사용:
  python src/stage1_2018.py            # 예측 (단계별 파일이 있으면 건너뜀) + 요약
  python src/stage1_2018.py --summary  # 요약만
"""
import sys, json
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
import numpy as np
import pandas as pd
from statsforecast import StatsForecast
from statsforecast.models import SeasonalNaive, AutoETS, AutoARIMA
from stage1_common import (ROOT, OUT as OUT1, H, build_panel, eligibility, load_raw, run_cv, add_h)

OUT = ROOT / "data/processed/stage1_2018"
OUT.mkdir(parents=True, exist_ok=True)
START = pd.Timestamp("2018-01-01")
SCALE_END = pd.Timestamp("2021-12-01")
SPLITS = {"val": list(pd.date_range("2022-12-01", "2023-11-01", freq="MS")),
          "test": list(pd.date_range("2024-02-01", "2025-09-01", freq="MS"))}
SEEDS = [0, 1, 2]
N_JOBS = 6
B = 10000


def data_for(df, cutoffs):
    return df[df["ds"] <= cutoffs[-1] + pd.offsets.MonthBegin(H)]


def stat_models(d, n):
    keys = ["unique_id", "ds", "cutoff"]
    sf = StatsForecast(models=[SeasonalNaive(season_length=12), AutoETS(season_length=12, alias="ETS")],
                       freq="MS", n_jobs=N_JOBS)
    a = sf.cross_validation(h=H, df=d[["unique_id", "ds", "y"]], n_windows=n, step_size=1, level=[80])
    adj = d[["unique_id", "ds"]].assign(y=d["y"] / d["cal_workdays"])
    sf = StatsForecast(models=[AutoETS(season_length=12, alias="ETS_wd")], freq="MS", n_jobs=N_JOBS)
    b = sf.cross_validation(h=H, df=adj, n_windows=n, step_size=1, level=[80]).drop(columns="y")
    b = b.merge(d[["unique_id", "ds", "cal_workdays"]], on=["unique_id", "ds"])
    for c in [c for c in b.columns if c.startswith("ETS_wd")]:
        b[c] = b[c] * b["cal_workdays"]
    b = b.drop(columns="cal_workdays")
    sf = StatsForecast(models=[AutoARIMA(season_length=12, alias="ARIMAX")], freq="MS", n_jobs=N_JOBS)
    c = sf.cross_validation(h=H, df=d[["unique_id", "ds", "y", "cal_workdays"]], n_windows=n, step_size=1,
                            level=[80]).drop(columns="y")
    return a.merge(b, on=keys).merge(c, on=keys)


def predict(df):
    sel = json.load(open(OUT1 / "stepwise_selected.json"))
    for split, cut in SPLITS.items():
        d = data_for(df, cut)
        f = OUT / f"stat_{split}.parquet"
        if not f.exists():
            s = stat_models(d, len(cut))
            assert sorted(s["cutoff"].unique()) == cut
            s.to_parquet(f, index=False)
            print(split, "통계 모델 완료", flush=True)
        for seed in SEEDS:
            f = OUT / f"lgbm_{split}_s{seed}.parquet"
            if f.exists():
                continue
            from stage1_common import LGB_PARAMS
            cv = run_cv(d, sel["groups"], sel["norm"], len(cut), 1, level=[80], conformal_windows=12,
                        params=dict(LGB_PARAMS, random_state=seed))
            assert sorted(cv["cutoff"].unique()) == cut
            cv.to_parquet(f, index=False)
            print(split, "LightGBM 시드", seed, "완료", flush=True)


def assemble(split):
    m = pd.read_parquet(OUT / f"stat_{split}.parquet")
    keys = ["unique_id", "ds", "cutoff"]
    for seed in SEEDS:
        l = pd.read_parquet(OUT / f"lgbm_{split}_s{seed}.parquet").drop(columns="y")
        l = l.rename(columns=lambda c: c.replace("LGBM", f"LGBM_s{seed}"))
        m = m.merge(l, on=keys)
        for suf in ["", "-lo-80", "-hi-80"]:
            m[f"ENS_s{seed}{suf}"] = (m[f"ETS_wd{suf}"] + m[f"LGBM_s{seed}{suf}"]) / 2
    return add_h(m)


def node_rmsse(m, model, sc):
    c = m.join(sc, on="unique_id")
    se = ((c["y"] - c[model]) ** 2).groupby(c["unique_id"]).mean()
    out = pd.DataFrame({"rmsse": np.sqrt(se / c.groupby("unique_id")["s_mse1"].first())})
    lo, hi = f"{model}-lo-80", f"{model}-hi-80"
    if lo in c:
        out["cov80"] = ((c["y"] >= c[lo]) & (c["y"] <= c[hi])).groupby(c["unique_id"]).mean()
    return out


def boot_med(d, seed=0):
    rng = np.random.default_rng(seed)
    x = d.values[rng.integers(0, len(d), (B, len(d)))]
    med = np.median(x, 1)
    return np.median(d), np.percentile(med, 2.5), np.percentile(med, 97.5)


MODELS = [("SeasonalNaive", "SeasonalNaive"), ("ETS", "ETS"), ("ETS_wd", "근무일수 보정 ETS"),
          ("ARIMAX", "ARIMAX"), ("LGBM", "LightGBM (시드 3회)"), ("ENS", "앙상블 B (근무일수 보정 ETS + LightGBM)")]


def per_node(m, sc, key):
    if key in ("LGBM", "ENS"):
        rs = [node_rmsse(m, f"{key}_s{s}", sc) for s in SEEDS]
        return sum(rs) / len(rs), [r["rmsse"].mean() for r in rs]
    return node_rmsse(m, key, sc), None


def summarize(df):
    sc = df[df["ds"] <= SCALE_END].sort_values(["unique_id", "ds"])
    sc = (sc.groupby("unique_id")["y"].diff() ** 2).groupby(sc["unique_id"]).mean().rename("s_mse1")
    rows, hz, per = [], [], {}
    for split in SPLITS:
        m = assemble(split)
        ref, _ = per_node(m, sc, "ARIMAX")
        for key, name in MODELS:
            r, seeds = per_node(m, sc, key)
            per[(split, key)] = r["rmsse"]
            d = r["rmsse"] - ref["rmsse"]
            med, lo, hi = boot_med(d) if key != "ARIMAX" else (np.nan,) * 3
            rows.append(dict(split=split, model=key, name=name, n=len(r), mean=r["rmsse"].mean(),
                             median=r["rmsse"].median(), seed_min=min(seeds) if seeds else np.nan,
                             seed_max=max(seeds) if seeds else np.nan, diff_med=med, lo=lo, hi=hi,
                             win=(d < 0).mean() if key != "ARIMAX" else np.nan, cov80=r["cov80"].mean()))
            if split == "test":
                for h in [1, 2, 3]:
                    rh, _ = per_node(m[m["h"] == h], sc, key)
                    hz.append(dict(model=key, h=h, mean=rh["rmsse"].mean(), cov80=rh["cov80"].mean()))
    res = pd.DataFrame(rows)
    res.to_parquet(OUT / "summary.parquet", index=False)
    pd.DataFrame(hz).to_parquet(OUT / "by_h.parquet", index=False)
    pr = pd.DataFrame(per)
    pr.columns = [f"{a}_{b}" for a, b in pr.columns]
    pr.to_parquet(OUT / "per_node.parquet")

    # 2단계와 직접 비교: 같은 73개 약효군
    from stage2_common import OUT as OUT2
    g2 = pd.read_parquet(OUT2 / "report/node_metrics_test.parquet")
    g2 = g2[g2.index.str.startswith("G_")]
    g2.index = g2.index.str[2:]
    ids73 = [i for i in g2.index if i in pr.index]
    cmp = []
    s2 = {"2단계 ARIMAX (정합 없음)": g2[("ARIMAX", "rmsse")], "2단계 ARIMAX + MinT(shrink)": g2[("ARIMAX_MinT", "rmsse")]}
    s1 = {f"1단계 2018 {name}": pr[f"test_{key}"] for key, name in MODELS if key != "SeasonalNaive"}
    ref = s2["2단계 ARIMAX + MinT(shrink)"].reindex(ids73)
    for name, s in {**s1, **s2}.items():
        s = s.reindex(ids73)
        med, lo, hi = boot_med(s - ref) if "MinT" not in name else (np.nan,) * 3
        cmp.append(dict(model=name, n=len(s), mean=s.mean(), median=s.median(), diff_med=med, lo=lo, hi=hi,
                        win_vs_mint=(s < ref).mean() if "MinT" not in name else np.nan))
    cmp = pd.DataFrame(cmp)
    cmp.to_parquet(OUT / "vs_stage2_73.parquet", index=False)
    pd.set_option("display.width", 250)
    print(cmp.round(3).to_string())
    print("1단계 2018 ARIMAX와 2단계 ARIMAX(정합 없음) 차이 최대:",
          float((s1["1단계 2018 ARIMAX"].reindex(ids73) - s2["2단계 ARIMAX (정합 없음)"].reindex(ids73)).abs().max()))
    print(res.round(3).to_string())
    print(pd.DataFrame(hz).pivot(index="model", columns="h", values=["mean", "cov80"]).round(3).to_string())


def main():
    ids = eligibility(load_raw()).query("eligible").index.tolist()
    df = build_panel(ids)
    df = df[df["ds"] >= START].reset_index(drop=True)
    assert df.groupby("unique_id").size().eq(96).all(), "2018.01~2025.12 96개월이 아닌 약효군이 있음"
    print("약효군", df["unique_id"].nunique(), flush=True)
    if "--summary" not in sys.argv:
        predict(df)
    summarize(df)


if __name__ == "__main__":
    main()
