"""2단계 공통: 경로, 분할, 정합(BottomUp, MinT shrink), 지표.

설계: docs/stage2_design.md (2026-12-04 축소본)
- 노드: 약효군 G_xxx (공식 합계), 성분 C_xxxx (96개월 공개), 잔차 R_xxx (공식 − 항상 공개 성분 합)
- 학습 2018.01부터, 검증 예측 시점 2022.12~2023.11 매월 12회, 시험 2024.02~2025.09 매월 20회, h = 1~3
- 정합은 직접 구현한다.
  MinT  P = (S' W^-1 S)^-1 S' W^-1,  W = 수축 추정(Schäfer–Strimmer, 대각 쪽으로)
  W는 평균을 빼지 않은 적합 오차의 2차 모멘트 E'E/T로 둔다(원 논문 정의, 평균제곱오차 기준).
- hierarchicalforecast 1.5.3과의 대조(2026-12-15, src/stage2_check_hf.py):
  BU·OLS·구조 가중·분산 가중은 수치 오차 안에서 같다(최대 상대 차이 < 1e-9).
  MinT 수축은 라이브러리가 평균을 빼고 T−1로 나누며(상관도 T−1 기준), 이를 끄는 옵션이 없다
  (옵션은 method, nonnegative, mint_shr_ridge, num_threads뿐이고 ridge 기본값 2e-8의 영향은 1e-16).
  그래서 라이브러리 옵션만으로는 이 구현과 같게 돌릴 수 없다. 대신 shrink_cov(center=True, ddof=1)로
  라이브러리 방식을 재현하면 정합 결과가 라이브러리와 같다. 본 방식과의 차이는 노드 크기 대비 중앙값 0.07%이고,
  정합 없음 대비 판정(평균 RMSSE 변화, 짝지은 차이 CI)은 모두 같다.
"""
from __future__ import annotations
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data/processed/stage2"
OUT.mkdir(parents=True, exist_ok=True)

H = 3
LEVEL = 80
Z80 = 1.2815515655446004
DATA_START = pd.Timestamp("2018-01-01")
SCALE_END = pd.Timestamp("2021-12-01")
VAL_CUTOFFS = list(pd.date_range("2022-12-01", "2023-11-01", freq="MS"))
TEST_CUTOFFS = list(pd.date_range("2024-02-01", "2025-09-01", freq="MS"))
SPLITS = {"val": VAL_CUTOFFS, "test": TEST_CUTOFFS}
N_JOBS = 6          # 명시 (n_jobs=-1 쓰지 않음). 8코어 중 6
MEDICAL_GAP = (pd.Timestamp("2024-03-01"), pd.Timestamp("2025-09-01"))


def level_of(uid: str) -> str:
    return {"G": "group", "C": "comp", "R": "resid"}[uid[0]]


def load_nodes():
    y = pd.read_parquet(OUT / "y.parquet")
    S = pd.read_parquet(OUT / "S.parquet")
    meta = pd.read_parquet(OUT / "meta.parquet")
    return y, S, meta


# ---------------------------------------------------------------- 정합
def shrink_cov(E: np.ndarray, center: bool = False, ddof: int = 0) -> tuple[np.ndarray, float]:
    """학습 기간 적합 오차 E (T × n, NaN 없는 행만)의 수축 공분산.
    기본: W1 = E'E/T (평균을 빼지 않음, 원 논문 정의), 표준화 오차의 상관 비대각 원소를 0 쪽으로 줄인다.
    center=True, ddof=1: 평균을 빼고 T−1로 나눈다(hierarchicalforecast mint_shrink와 같은 W, 대조용)."""
    T, n = E.shape
    X = E - E.mean(0) if center else E
    W1 = X.T @ X / (T - ddof)
    sd = np.sqrt(np.diag(W1))
    sd[sd == 0] = 1e-12
    Z = X / sd
    R = Z.T @ Z / (T - ddof)
    M = Z.T @ Z / T
    # Var(r_ij) 추정: w_ij = z_i z_j 의 표본분산 / T
    # Σ_t (z_ti z_tj − m_ij)^2 = (Z²)'(Z²) − T m_ij²   (ddof=0이면 M = R)
    v = ((Z ** 2).T @ (Z ** 2) - T * M ** 2) * T / (T - 1) ** 3
    off = ~np.eye(n, dtype=bool)
    lam = float(np.clip(v[off].sum() / (R[off] ** 2).sum(), 0, 1))
    W = lam * np.diag(np.diag(W1)) + (1 - lam) * W1
    return W, lam


def mint_P(S: np.ndarray, W: np.ndarray) -> np.ndarray:
    Wi = np.linalg.pinv(W)
    return np.linalg.solve(S.T @ Wi @ S, S.T @ Wi)


def bu_P(S: np.ndarray, bottom_mask: np.ndarray) -> np.ndarray:
    m = S.shape[1]
    P = np.zeros((m, S.shape[0]))
    P[np.arange(m), np.where(bottom_mask)[0]] = 1.0
    return P


# ---------------------------------------------------------------- 지표
def scales(y: pd.DataFrame) -> pd.Series:
    tr = y[y["ds"] <= SCALE_END].sort_values(["unique_id", "ds"])
    d1 = tr.groupby("unique_id")["y"].diff()
    return (d1 ** 2).groupby(tr["unique_id"]).mean().rename("s_mse1")


def add_h(cv: pd.DataFrame) -> pd.DataFrame:
    cv = cv.copy()
    cv["h"] = (cv["ds"].dt.year - cv["cutoff"].dt.year) * 12 + (cv["ds"].dt.month - cv["cutoff"].dt.month)
    return cv


def node_metrics(cv: pd.DataFrame, model: str, sc: pd.Series, by=("unique_id",)) -> pd.DataFrame:
    c = cv.join(sc, on="unique_id")
    se = (c["y"] - c[model]) ** 2
    g = se.groupby([c[k] for k in by])
    out = pd.DataFrame({"rmsse": np.sqrt(g.mean() / c.groupby(list(by))["s_mse1"].first())})
    lo, hi = f"{model}-lo-80", f"{model}-hi-80"
    if lo in c:
        cov = ((c["y"] >= c[lo]) & (c["y"] <= c[hi])).astype(float)
        out["cov80"] = cov.groupby([c[k] for k in by]).mean()
    return out


def paired_boot(a: pd.Series, b: pd.Series, cluster: pd.Series | None = None, B: int = 10000, seed: int = 0):
    """d = a − b (양수면 b가 나음). 중앙값·평균과 95% CI. cluster가 있으면 군집 단위로 재추출."""
    d = (a - b).dropna()
    rng = np.random.default_rng(seed)
    if cluster is None:
        idx = rng.integers(0, len(d), (B, len(d)))
        x = d.values[idx]
        med, mean = np.median(x, 1), x.mean(1)
    else:
        cl = cluster.reindex(d.index)
        groups = [d.values[(cl == k).values] for k in cl.unique()]
        k = len(groups)
        med, mean = np.empty(B), np.empty(B)
        for i in range(B):
            pick = rng.integers(0, k, k)
            x = np.concatenate([groups[j] for j in pick])
            med[i], mean[i] = np.median(x), x.mean()
    return dict(n=len(d), median=float(d.median()), med_lo=float(np.percentile(med, 2.5)),
                med_hi=float(np.percentile(med, 97.5)), mean=float(d.mean()),
                mean_lo=float(np.percentile(mean, 2.5)), mean_hi=float(np.percentile(mean, 97.5)),
                win_b=float((d > 0).mean()))
