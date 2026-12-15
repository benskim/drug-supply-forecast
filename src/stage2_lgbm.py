"""2단계 성분 LightGBM: 성분 461개를 함께 학습. 시드 0~2, 검증·시험.

입력 변수는 1단계 선택 구성을 성분 수준에 맞게 고정(단계적 선택 없음):
- 기본: z(로그 차분)의 시차 1·2·3, 3개월 이동평균, 월
- 달력(G1): 근무일수, 토요일 수, 설, 추석, 근무일수 전년 차이 (예측 대상 월)
- 계절성(G5): z 시차 12·13, 계절 이동평균
- 단가(G2): 성분 금액 ÷ 수량, 전년 대비 변화율, 12개월 로그 단가 기울기 (3개월 전 값)
- 급여목록 업체 수 (3개월 전 값)
- 정적: 대표 약효군, ATC L2, 할당불확실 여부
예측구간: conformal (직전 12회 오차), 1단계 시험과 같은 설정
"""
import sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
import numpy as np
import pandas as pd
import lightgbm as lgb
from mlforecast import MLForecast
from mlforecast.lag_transforms import RollingMean, SeasonalRollingMean
from mlforecast.utils import PredictionIntervals
from stage1_common import NORMS, LGB_PARAMS, calendar_features, _slope
from stage2_common import ROOT, OUT, H, LEVEL, SPLITS, load_nodes

SEEDS = [0, 1, 2]
EXO_LAG = 3


def build():
    y, S, meta = load_nodes()
    comp = meta[meta["level"] == "comp"]
    yc = y[y["unique_id"].isin(comp["unique_id"])][["unique_id", "ds", "y"]]
    p = pd.read_parquet(ROOT / "data/processed/panel_c4_month.parquet")
    p = p.assign(unique_id="C_" + p["c4"].astype(str), ds=pd.to_datetime(p["ym"].astype(str), format="%Y%m"))
    p = p[p["unique_id"].isin(comp["unique_id"])].sort_values(["unique_id", "ds"])
    p["price"] = p["amt"] / p["qty"]
    g = p.groupby("unique_id")
    p["price_chg12"] = p["price"] / g["price"].shift(12) - 1
    p["price_slope12"] = g["price"].transform(lambda s: np.log(s).rolling(12, min_periods=6).apply(_slope, raw=True))
    obs = ["price", "price_chg12", "price_slope12", "nf"]
    lagged = p.groupby("unique_id")[obs].shift(EXO_LAG)
    lagged.columns = [f"{c}_l3" for c in obs]
    ex = pd.concat([p[["unique_id", "ds"]], lagged], axis=1)
    cal = calendar_features()
    df = yc.merge(cal, on="ds", how="left").merge(ex, on=["unique_id", "ds"], how="left")
    mrep = pd.read_parquet(ROOT / "data/processed/map_c4_rep.parquet").set_index("c4")
    c4 = df["unique_id"].str[2:]
    df["st_cls"] = c4.map(mrep["rep_cls"]).astype(int)
    atc = c4.map(mrep["atc_l2"]).fillna("NA")
    df["st_atc"] = atc.astype("category").cat.codes
    df["st_alloc"] = c4.map(mrep["alloc_uncertain"]).astype(int)
    return df


EXOG = ["cal_workdays", "cal_saturdays", "cal_seollal", "cal_chuseok", "cal_workdays_yoy",
        "price_l3", "price_chg12_l3", "price_slope12_l3", "nf_l3"]
STATIC = ["st_cls", "st_atc", "st_alloc"]


def run(df, cutoffs, seed):
    end = cutoffs[-1] + pd.offsets.MonthBegin(H)
    d = df[df["ds"] <= end][["unique_id", "ds", "y"] + STATIC + EXOG]
    params = dict(LGB_PARAMS, random_state=seed, n_jobs=2)   # 통계 모델(6코어)과 동시 실행
    mlf = MLForecast(models={"LGBM": lgb.LGBMRegressor(**params)}, freq="MS", lags=[1, 2, 3, 12, 13],
                     lag_transforms={1: [RollingMean(3)], 12: [SeasonalRollingMean(season_length=12, window_size=3)]},
                     date_features=["month"], target_transforms=NORMS["N2"])
    cv = mlf.cross_validation(d, n_windows=len(cutoffs), h=H, step_size=1, static_features=STATIC, dropna=False,
                              prediction_intervals=PredictionIntervals(n_windows=12, h=H), level=[LEVEL])
    assert sorted(cv["cutoff"].unique()) == cutoffs, (cv["cutoff"].unique()[:3], cutoffs[:3])
    return cv


def main():
    df = build()
    print("성분", df["unique_id"].nunique(), "| 결측 비율", df[EXOG].isna().mean().round(3).to_dict(), flush=True)
    d = OUT / "lgbm"
    d.mkdir(exist_ok=True)
    for split, cutoffs in SPLITS.items():
        for s in SEEDS:
            f = d / f"{split}_s{s}.parquet"
            if f.exists():
                print("건너뜀:", f.name, flush=True)
                continue
            t0 = time.time()
            run(df, cutoffs, s).to_parquet(f, index=False)
            print(f"{split} 시드 {s}: {time.time() - t0:.0f}초", flush=True)


if __name__ == "__main__":
    main()
