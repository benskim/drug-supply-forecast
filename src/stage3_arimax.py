"""3단계 S5용: 약효군 ARIMAX(근무일수) 매월 표본 외 예측 (설계 (가), 2026-12-05 사용자 결정)

- 대상: 1단계와 같은 약효군 107개 (223·999 제외), 학습 2018.01부터 예측 시점까지(확장 창)
  (필수 조건: 2단계부터 학습 데이터는 2018년 이후, 2026-12-05 사용자 수정)
- 예측 시점: 2019.12 ~ 2025.08 매월 69회, 예측 거리 1개월, 80% 예측구간
  (목표 월 2020.01~2025.09. 3단계 예측 시점 t에서 쓰는 마지막 사용량 달은 t-3이므로
   t = 2020.04 ~ 2025.12를 덮는다. 2019.12 이전은 학습 기간이 24개월 미만이라 돌리지 않는다)
- 산출: data/processed/stage3/arimax_h1.parquet (unique_id, ds=목표 월, cutoff, y, ARIMAX, ARIMAX-lo-80, ARIMAX-hi-80)
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
import pandas as pd
from statsforecast import StatsForecast
from statsforecast.models import AutoARIMA
from stage1_common import ROOT, build_panel, eligibility, load_raw

OUT = ROOT / "data/processed/stage3"
OUT.mkdir(parents=True, exist_ok=True)
START = pd.Timestamp("2018-01-01")
FIRST_CUT, LAST_CUT = pd.Timestamp("2019-12-01"), pd.Timestamp("2025-08-01")


def main():
    ids = eligibility(load_raw()).query("eligible").index.tolist()
    df = build_panel(ids)
    df = df[(df["ds"] >= START) & (df["ds"] <= LAST_CUT + pd.offsets.MonthBegin(1))][["unique_id", "ds", "y", "cal_workdays"]]
    n = len(pd.date_range(FIRST_CUT, LAST_CUT, freq="MS"))
    print("약효군", df["unique_id"].nunique(), "| 예측 시점", n, flush=True)
    sf = StatsForecast(models=[AutoARIMA(season_length=12, alias="ARIMAX")], freq="MS", n_jobs=6)
    cv = sf.cross_validation(h=1, df=df, n_windows=n, step_size=1, level=[80])
    assert cv["cutoff"].min() == FIRST_CUT and cv["cutoff"].max() == LAST_CUT
    cv.to_parquet(OUT / "arimax_h1.parquet", index=False)
    print("저장", OUT / "arimax_h1.parquet", len(cv), flush=True)


if __name__ == "__main__":
    main()
