"""R2: 2단계 ARIMAX 예측 시점 중 3-1단계 경보에 필요한데 없는 19개를 채운다(docs/revision_design.md 1.3절).

- 방식은 2단계(src/stage2_base.py)의 ARIMAX 부분과 같다: 예측 시점마다 다시 맞춤, 근무일수 외생, 80% 구간, h=1~3.
- 노드: 2단계와 같은 607개(약효군 73 + 성분 461 + 잔차 73), 학습 2018.01부터.
- 예측 시점: 2021.07~2022.11(17), 2023.12~2024.01(2). 2단계에 있는 32개는 다시 돌리지 않는다.
- 산출: data/processed/revision/arimax_fill/fill_YYYYMM.parquet (재시작 가능: 있으면 건너뜀)
"""
import sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
import pandas as pd
from statsforecast import StatsForecast
from statsforecast.models import AutoARIMA
from stage2_common import ROOT, H, LEVEL, N_JOBS, load_nodes

OUT = ROOT / "data/processed/revision/arimax_fill"
OUT.mkdir(parents=True, exist_ok=True)
CUTOFFS = list(pd.date_range("2021-07-01", "2022-11-01", freq="MS")) + \
          list(pd.date_range("2023-12-01", "2024-01-01", freq="MS"))


def main():
    y, _, _ = load_nodes()
    assert len(CUTOFFS) == 19
    t_all = time.time()
    for cutoff in CUTOFFS:
        f = OUT / f"fill_{cutoff:%Y%m}.parquet"
        if f.exists():
            print("건너뜀(저장됨):", f.name, flush=True)
            continue
        t0 = time.time()
        tr = y[y["ds"] <= cutoff]
        fut = y[(y["ds"] > cutoff) & (y["ds"] <= cutoff + pd.offsets.MonthBegin(H))]
        sf = StatsForecast(models=[AutoARIMA(season_length=12, alias="ARIMAX")], freq="MS", n_jobs=N_JOBS)
        c = sf.forecast(df=tr[["unique_id", "ds", "y", "cal_workdays"]], h=H,
                        X_df=fut[["unique_id", "ds", "cal_workdays"]], level=[LEVEL])
        out = fut[["unique_id", "ds", "y"]].merge(c, on=["unique_id", "ds"], how="left")
        out["cutoff"] = cutoff
        out.to_parquet(f, index=False)
        print(f"{cutoff:%Y-%m}: 노드 {out['unique_id'].nunique()}개, {time.time() - t0:.1f}초", flush=True)
    print(f"전체 {time.time() - t_all:.1f}초", flush=True)


if __name__ == "__main__":
    main()
