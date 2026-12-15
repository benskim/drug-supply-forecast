"""1단계 공통: 패널, 외생변수, 그룹 정의, mlforecast 구성, 지표.

누수 규칙
- 미래 확정 변수(달력, 명절, 약가인하 고시일, 코드 계층): 목표 월 값 그대로
- 예측 시점까지만 관측되는 변수(단가, 계열 간, 시계열 성격, 비공개 비율): EXO_LAG(=H=3)개월 늦춰 넣음
"""
from __future__ import annotations
from operator import sub
from pathlib import Path
import numpy as np
import pandas as pd
import holidays
import lightgbm as lgb
from mlforecast import MLForecast
from mlforecast.lag_transforms import (RollingMean, RollingStd, SeasonalRollingMean, ExpandingMean, Combine)
from mlforecast.target_transforms import (LocalStandardScaler, Differences, GlobalSklearnTransformer)
from sklearn.preprocessing import FunctionTransformer

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data/processed/stage1"
OUT.mkdir(parents=True, exist_ok=True)

H = 3
EXO_LAG = H
SEP_ID = "223"
EXCLUDE_IDS = ["999"]   # 필수 조건: 999(해당사항없음)는 "기타" 항목이라 예측 노이즈 -> 학습·평가 모두 제외
RESP = ["222", "229", "114", "141", "618"]
DATA_START = pd.Timestamp("2017-01-01")         # 2016년 생산규격단위 변경 -> 2017부터 사용
SCALE_END = pd.Timestamp("2021-12-01")          # RMSSE 스케일 계산 구간 끝 (2017~2021)
VAL_END = pd.Timestamp("2023-12-01")
VAL_WIN, VAL_STEP = 12, 2
TEST_WIN, TEST_STEP = 22, 1
LGB_PARAMS = dict(n_estimators=500, learning_rate=0.03, num_leaves=31, min_child_samples=20,
                  subsample=0.8, subsample_freq=1, colsample_bytree=0.8, random_state=0, verbose=-1,
                  n_jobs=4)


# ---------------------------------------------------------------- 패널
def load_raw() -> pd.DataFrame:
    m = pd.read_csv(ROOT / "data/meft_2014-2025.csv", dtype={"약효분류코드": str})
    m = m.rename(columns={"약효분류코드": "unique_id", "약효분류명": "name", "수량_천개": "y",
                          "사용금액_백만원": "amt"})
    m["ds"] = pd.to_datetime(m["진료년월"] + "-01")
    m = m[m["ds"] >= DATA_START]
    return m[["unique_id", "name", "ds", "y", "amt"]].sort_values(["unique_id", "ds"])


N_MONTHS = 108  # 2017.01~2025.12


def eligibility(raw: pd.DataFrame) -> pd.DataFrame:
    g = raw.groupby("unique_id").agg(name=("name", "first"), n=("y", "size"), n_na=("y", lambda s: s.isna().sum()),
                                     zero_share=("y", lambda s: (s == 0).mean()), mean=("y", "mean"))
    reason = np.select(
        [g.index.isin(EXCLUDE_IDS), g.index == SEP_ID, g["n"] < N_MONTHS, g["n_na"] > 0, g["zero_share"] > 0.10],
        ["필수 조건 제외(999)", "별도 처리(223)", "기간 미달(신설·폐지)", "결측 존재", "0 비율 >10%"], default="")
    g["reason"] = reason
    g["eligible"] = g["reason"] == ""
    return g


# ---------------------------------------------------------------- 달력 / 이벤트 (미래 확정)
def calendar_features(start="2013-01-01", end="2026-12-01") -> pd.DataFrame:
    kr = holidays.KR(years=range(2013, 2027))
    days = pd.date_range(start, pd.Timestamp(end) + pd.offsets.MonthEnd(0), freq="D")
    d = pd.DataFrame({"date": days})
    d["ds"] = d["date"].dt.to_period("M").dt.to_timestamp()
    d["hol"] = d["date"].dt.date.map(lambda x: kr.get(x, ""))
    d["wd"] = (d["date"].dt.weekday < 5) & (d["hol"] == "")
    d["sat"] = (d["date"].dt.weekday == 5) & (d["hol"] == "")
    c = d.groupby("ds").agg(cal_workdays=("wd", "sum"), cal_saturdays=("sat", "sum"),
                            cal_seollal=("hol", lambda s: int(s.str.contains("설날").any())),
                            cal_chuseok=("hol", lambda s: int(s.str.contains("추석").any())))
    c["cal_workdays_yoy"] = c["cal_workdays"] - c["cal_workdays"].shift(12)
    return c.reset_index()


EVENTS = {
    "ev_actual_price": ["2016-03", "2018-02", "2020-01", "2022-01", "2024-07"],      # 실거래가
    "ev_reeval": ["2023-09", "2024-01"],                                              # 기등재 재평가
    "ev_pva": [f"{y}-09" for y in range(2014, 2026)],                                 # PVA 유형 다
    "ev_appropriate": ["2021-01", "2022-01", "2023-01", "2023-02", "2023-03",          # 급여적정성
                       "2024-01", "2024-02", "2025-01", "2025-02"],
    "ev_generic_reform": ["2020-07"],
}


def event_features(cal: pd.DataFrame) -> pd.DataFrame:
    e = cal[["ds"]].copy()
    ym = e["ds"].dt.strftime("%Y-%m")
    for k, v in EVENTS.items():
        e[k] = ym.isin(v).astype(int)
    major = e["ev_actual_price"].astype(bool) | e["ev_reeval"].astype(bool)
    last = e["ds"].where(major).ffill()
    e["ev_months_since_major"] = ((e["ds"].dt.year - last.dt.year) * 12 + (e["ds"].dt.month - last.dt.month))
    return e


# ---------------------------------------------------------------- 관측 기반 변수 (lag EXO_LAG)
def _slope(x: np.ndarray) -> float:
    x = x[np.isfinite(x)]
    if len(x) < 6:
        return np.nan
    t = np.arange(len(x))
    return np.polyfit(t, x, 1)[0]


def observed_features(raw: pd.DataFrame) -> pd.DataFrame:
    r = raw.copy()
    r["first_digit"] = r["unique_id"].str[0]
    pool = r[(r["unique_id"] != SEP_ID) & ~r["unique_id"].isin(EXCLUDE_IDS)]   # 산소(리터)·999 제외하고 합계
    # 단가
    r["price"] = (r["amt"] / r["y"]).replace([np.inf, -np.inf], np.nan)
    g = r.groupby("unique_id")
    r["price_chg12"] = r["price"] / g["price"].shift(12) - 1
    r["price_slope12"] = g["price"].transform(
        lambda s: np.log(s).rolling(12, min_periods=6).apply(_slope, raw=True))
    # 시계열 성격 (원 단위에서 스케일 무관한 값)
    r["st_cv12"] = g["y"].transform(lambda s: s.rolling(12).std() / s.rolling(12).mean())
    r["st_logslope12"] = g["y"].transform(lambda s: np.log1p(s).rolling(12).apply(_slope, raw=True))
    r["st_zero12"] = g["y"].transform(lambda s: (s == 0).rolling(12).mean())
    r["st_hist_len"] = g.cumcount() + 1
    # 계열 간
    tot = pool.groupby("ds")["y"].sum()
    grp = pool.groupby(["first_digit", "ds"])["y"].sum()
    resp = pool[pool["unique_id"].isin(RESP)].groupby("ds")["y"].sum()
    yoy = lambda s: s / s.shift(12) - 1
    cs = pd.DataFrame({"x_market_yoy": yoy(tot), "x_resp_yoy": yoy(resp)})
    gy = grp.groupby(level=0).transform(yoy).rename("x_group_yoy").reset_index()
    r = r.merge(cs.reset_index(), on="ds", how="left").merge(gy, on=["first_digit", "ds"], how="left")
    # 비공개 비율 (0단계, 2018~)
    cm = pd.read_parquet(ROOT / "data/processed/class_month_bottomup.parquet")
    cm["ds"] = pd.to_datetime((cm["ym"] // 100).astype(str) + "-" + (cm["ym"] % 100).astype(str) + "-01")
    cm = cm.rename(columns={"rep_cls": "unique_id", "resid_share": "np_share"})[["unique_id", "ds", "np_share"]]
    r = r.merge(cm, on=["unique_id", "ds"], how="left")
    cols = ["price", "price_chg12", "price_slope12", "st_cv12", "st_logslope12", "st_zero12", "st_hist_len",
            "x_market_yoy", "x_resp_yoy", "x_group_yoy", "np_share"]
    # EXO_LAG 만큼 늦춤: 목표 월 t의 값 = t-EXO_LAG 시점 관측
    r = r.sort_values(["unique_id", "ds"])
    lagged = r.groupby("unique_id")[cols].shift(EXO_LAG)
    lagged.columns = [f"{c}_l{EXO_LAG}" for c in cols]
    out = pd.concat([r[["unique_id", "ds"]], lagged], axis=1)
    out["np_share_l3"] = out["np_share_l3"].clip(-1, 1)
    return out


# ---------------------------------------------------------------- 패널 조립
def build_panel(ids: list[str] | None = None) -> pd.DataFrame:
    raw = load_raw()
    cal = calendar_features()
    ev = event_features(cal)
    obs = observed_features(raw)
    df = raw[["unique_id", "ds", "y"]].merge(cal, on="ds", how="left").merge(ev, on="ds", how="left") \
        .merge(obs, on=["unique_id", "ds"], how="left")
    df["h_major"] = df["unique_id"].str[0].astype(int)
    df["h_mid"] = df["unique_id"].str[:2].astype(int)
    if ids is not None:
        df = df[df["unique_id"].isin(ids)]
    return df.reset_index(drop=True)


# ---------------------------------------------------------------- 그룹
GROUPS = {
    "G1": dict(name="달력(근무일수·명절)", exog=["cal_workdays", "cal_saturdays", "cal_seollal", "cal_chuseok",
                                          "cal_workdays_yoy"]),
    "G2": dict(name="단가", exog=["price_l3", "price_chg12_l3", "price_slope12_l3"]),
    "G3": dict(name="코드 계층", static=["h_major", "h_mid"]),
    "G4": dict(name="계열 간", exog=["x_market_yoy_l3", "x_resp_yoy_l3", "x_group_yoy_l3"]),
    # lag 12, lag 13(전년 동월 대비 직전 값 비교는 트리가 lag1·lag13로 학습), 작년~3년 전 같은 달 평균
    "G5": dict(name="계절성", lags=[12, 13], lag_tf={12: [SeasonalRollingMean(season_length=12, window_size=3)]}),
    "G6": dict(name="시계열 성격", exog=["st_cv12_l3", "st_logslope12_l3", "st_zero12_l3", "st_hist_len_l3"],
               lag_tf={1: [RollingStd(12), Combine(RollingMean(3), RollingMean(12), sub), ExpandingMean()]}),
    "G7": dict(name="약가인하 이벤트", exog=["ev_actual_price", "ev_reeval", "ev_pva", "ev_appropriate",
                                        "ev_generic_reform", "ev_months_since_major"]),
    "G8": dict(name="비공개 비율", exog=["np_share_l3"]),
    # 그림 2 전용(ARIMAX와 정보 일치): 목표 월 근무일수 1개
    "GW": dict(name="근무일수만", exog=["cal_workdays"]),
}


NORMS = {
    "N0": [],
    "N1": [LocalStandardScaler()],
    "N2": [GlobalSklearnTransformer(FunctionTransformer(np.log1p, np.expm1, validate=False)), Differences([1])],
    "N3": [GlobalSklearnTransformer(FunctionTransformer(np.log1p, np.expm1, validate=False)), LocalStandardScaler()],
}
NORM_NAMES = {"N0": "없음(원 수량)", "N1": "시계열별 표준화", "N2": "log1p→1차 차분", "N3": "log1p→시계열별 표준화"}

ALL_EXOG = sorted({c for g in GROUPS.values() for c in g.get("exog", [])})
ALL_STATIC = sorted({c for g in GROUPS.values() for c in g.get("static", [])})


def make_mlf(groups: list[str], norm: str, params: dict | None = None):
    import copy
    lags = [1, 2, 3]
    lag_tf: dict = {1: [RollingMean(3)]}
    exog, static = [], []
    for gname in groups:
        g = GROUPS[gname]
        lags += [l for l in g.get("lags", []) if l not in lags]
        for k, v in g.get("lag_tf", {}).items():
            lag_tf.setdefault(k, [])
            lag_tf[k] = lag_tf[k] + list(v)
        exog += g.get("exog", [])
        static += g.get("static", [])
    mlf = MLForecast(models={"LGBM": lgb.LGBMRegressor(**(params or LGB_PARAMS))}, freq="MS",
                     lags=sorted(lags), lag_transforms=copy.deepcopy(lag_tf), date_features=["month"],
                     target_transforms=copy.deepcopy(NORMS[norm]))
    return mlf, exog, static


def frame_for(df: pd.DataFrame, exog: list[str], static: list[str]) -> pd.DataFrame:
    return df[["unique_id", "ds", "y"] + static + exog]


def run_cv(df: pd.DataFrame, groups: list[str], norm: str, n_windows: int, step: int,
           level: list[int] | None = None, params: dict | None = None,
           conformal_windows: int = 3) -> pd.DataFrame:
    mlf, exog, static = make_mlf(groups, norm, params)
    kw = {}
    if level:
        from mlforecast.utils import PredictionIntervals
        kw = dict(prediction_intervals=PredictionIntervals(n_windows=conformal_windows, h=H), level=level)
    cv = mlf.cross_validation(frame_for(df, exog, static), n_windows=n_windows, h=H, step_size=step,
                              static_features=static, dropna=False, **kw)
    return cv


# ---------------------------------------------------------------- 지표
def scales(df: pd.DataFrame) -> pd.DataFrame:
    tr = df[df["ds"] <= SCALE_END].sort_values(["unique_id", "ds"])
    d1 = tr.groupby("unique_id")["y"].diff()
    d12 = tr.groupby("unique_id")["y"].diff(12)
    return pd.DataFrame({"s_mse1": (d1 ** 2).groupby(tr["unique_id"]).mean(),
                         "s_mae12": d12.abs().groupby(tr["unique_id"]).mean()})


def add_h(cv: pd.DataFrame) -> pd.DataFrame:
    cv = cv.copy()
    cv["h"] = ((cv["ds"].dt.year - cv["cutoff"].dt.year) * 12 + (cv["ds"].dt.month - cv["cutoff"].dt.month))
    return cv


def series_metrics(cv: pd.DataFrame, model: str, sc: pd.DataFrame, by=("unique_id",)) -> pd.DataFrame:
    c = cv.join(sc, on="unique_id")
    e = c["y"] - c[model]
    c = c.assign(se=e ** 2, ae=e.abs())
    g = c.groupby(list(by))
    out = pd.DataFrame({"rmsse": np.sqrt(g["se"].mean() / g["s_mse1"].first()),
                        "mase": g["ae"].mean() / g["s_mae12"].first()})
    lo, hi = f"{model}-lo-80", f"{model}-hi-80"
    if lo in c:
        cov = ((c["y"] >= c[lo]) & (c["y"] <= c[hi])).astype(float)
        out["cov80"] = cov.groupby([c[k] for k in by]).mean()

        def pin(q, pred):
            d = c["y"] - pred
            return np.maximum(q * d, (q - 1) * d)
        sp = (pin(0.1, c[lo]) + pin(0.5, c[model]) + pin(0.9, c[hi])) / 3
        out["spinball"] = sp.groupby([c[k] for k in by]).mean() / g["s_mae12"].first()
    return out


def summarize(sm: pd.DataFrame) -> dict:
    d = {"rmsse_mean": sm["rmsse"].mean(), "rmsse_median": sm["rmsse"].median(), "mase_mean": sm["mase"].mean()}
    if "cov80" in sm:
        d.update(cov80=sm["cov80"].mean(), spinball=sm["spinball"].mean())
    return d
