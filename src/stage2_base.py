"""2단계 통계 모델 기본 예측: 예측 시점마다 따로 적합하고 파일로 저장한다(재시작 가능).

모델: SeasonalNaive, ETS (근무일수 없음, 비교 기준), 근무일수 보정 ETS(ETS_wd), ARIMAX(근무일수 외생).
ARIMAX는 학습 기간 적합값도 저장한다(MinT shrink의 오차 공분산용).

사용:
  python src/stage2_base.py                       # 전체 (검증 12 + 시험 20 예측 시점)
  python src/stage2_base.py --trial 20 2          # 시험 실행: 노드 20개 × 예측 시점 2개
"""
import sys, time, argparse
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
import numpy as np
import pandas as pd
from statsforecast import StatsForecast
from statsforecast.models import SeasonalNaive, AutoETS, AutoARIMA
from stage2_common import OUT, H, LEVEL, SPLITS, N_JOBS, load_nodes


def fit_cutoff(y: pd.DataFrame, cutoff: pd.Timestamp, n_jobs: int):
    tr = y[y["ds"] <= cutoff]
    fut = y[(y["ds"] > cutoff) & (y["ds"] <= cutoff + pd.offsets.MonthBegin(H))]
    out = fut[["unique_id", "ds", "y"]].copy()
    # (1) 비교 기준
    sf = StatsForecast(models=[SeasonalNaive(season_length=12), AutoETS(season_length=12, alias="ETS")],
                       freq="MS", n_jobs=n_jobs)
    a = sf.forecast(df=tr[["unique_id", "ds", "y"]], h=H, level=[LEVEL])
    # (2) 근무일수 보정 ETS: y / 근무일수 → ETS → × 예측 대상 월 근무일수
    adj = tr[["unique_id", "ds"]].assign(y=tr["y"] / tr["cal_workdays"])
    sf = StatsForecast(models=[AutoETS(season_length=12, alias="ETS_wd")], freq="MS", n_jobs=n_jobs)
    b = sf.forecast(df=adj, h=H, level=[LEVEL]).merge(fut[["unique_id", "ds", "cal_workdays"]], on=["unique_id", "ds"])
    for c in [c for c in b.columns if c.startswith("ETS_wd")]:
        b[c] = b[c] * b["cal_workdays"]
    b = b.drop(columns="cal_workdays")
    # (3) ARIMAX: 근무일수 외생(예측 대상 월 값, 미리 확정), 적합값 저장
    sf = StatsForecast(models=[AutoARIMA(season_length=12, alias="ARIMAX")], freq="MS", n_jobs=n_jobs)
    c = sf.forecast(df=tr[["unique_id", "ds", "y", "cal_workdays"]], h=H,
                    X_df=fut[["unique_id", "ds", "cal_workdays"]], level=[LEVEL], fitted=True)
    fv = sf.forecast_fitted_values()[["unique_id", "ds", "y", "ARIMAX"]]
    for d in (a, b, c):
        out = out.merge(d, on=["unique_id", "ds"], how="left")
    out["cutoff"] = cutoff
    return out, fv.assign(cutoff=cutoff)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trial", nargs=2, type=int)
    a = ap.parse_args()
    y, S, meta = load_nodes()
    if a.trial:
        n_nodes, n_cut = a.trial
        # 수준이 섞이도록: 약효군·성분·잔차를 고르게, 성분은 수량 큰 것과 작은 것을 섞음
        ids = (meta.groupby("level")["unique_id"].apply(lambda s: s.iloc[:: max(1, len(s) // 7)].head(7))
               .explode().tolist())[:n_nodes]
        y = y[y["unique_id"].isin(ids)]
        jobs = [("trial", c) for c in SPLITS["test"][:n_cut]]
        d = OUT / "trial"
    else:
        jobs = [(s, c) for s, cs in SPLITS.items() for c in cs]
        d = OUT / "base"
    d.mkdir(exist_ok=True)
    t_all = time.time()
    for split, cutoff in jobs:
        f = d / f"{split}_{cutoff:%Y%m}.parquet"
        if f.exists():
            print("건너뜀(저장됨):", f.name, flush=True)
            continue
        t0 = time.time()
        fc, fv = fit_cutoff(y, cutoff, N_JOBS)
        fv.to_parquet(d / f"fitted_{split}_{cutoff:%Y%m}.parquet", index=False)
        fc.to_parquet(f, index=False)           # 예측 파일을 마지막에 써서, 있으면 완료된 것
        print(f"{split} {cutoff:%Y-%m}: 노드 {fc['unique_id'].nunique()}개, {time.time() - t0:.1f}초", flush=True)
    print(f"전체 {time.time() - t_all:.1f}초, n_jobs={N_JOBS}", flush=True)


if __name__ == "__main__":
    main()
