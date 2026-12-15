"""R4-1·R4-2 비교: ARIMAX(1단계 시험 예측, 새로 돌리지 않음) 대 LightGBM(1단계 기존 설정 / 조정 설정)

- 약효군별 시험 RMSSE(LightGBM은 시드 0~4 평균), 짝지은 차이(LightGBM − ARIMAX)의
  평균·중앙값과 약효군 부트스트랩 95% 신뢰구간(10,000회), 승률(LightGBM이 ARIMAX보다 오차가 작은 약효군 비율).
- 판정은 시험 전체 22창. 예측 대상 달을 의료 공백(2024.03~2025.09) / 그 외로 나눈 표는 판정에 쓰지 않는다.
- 80% 구간 적중률도 함께 적는다.
출력: data/processed/revision/r4/compare.parquet
"""
import sys, json
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
import numpy as np
import pandas as pd
from stage1_common import ROOT, build_panel, eligibility, load_raw, series_metrics, scales, OUT as S1

R4 = ROOT / "data/processed/revision/r4"
GAP = (pd.Timestamp("2024-03-01"), pd.Timestamp("2025-09-01"))


def boot(v, n=10000, seed=0):
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(v), (n, len(v)))
    bm = v[idx].mean(axis=1)
    bmed = np.median(v[idx], axis=1)
    return dict(mean=v.mean(), mean_lo=np.quantile(bm, .025), mean_hi=np.quantile(bm, .975),
                median=np.median(v), med_lo=np.quantile(bmed, .025), med_hi=np.quantile(bmed, .975))


def per_series(cv, col, sc):
    return series_metrics(cv, col, sc)[["rmsse", "cov80"]]


def main():
    ids = eligibility(load_raw()).query("eligible").index.tolist()
    sc = scales(build_panel(ids))
    ar = pd.read_parquet(S1 / "addon_test_all.parquet")[["unique_id", "ds", "cutoff", "y",
                                                          "ARIMAX_wd", "ARIMAX_wd-lo-80", "ARIMAX_wd-hi-80"]]
    lg = {"기존 설정": [pd.read_parquet(S1 / f"seeds/final_test_s{s}.parquet") for s in range(5)],
          "조정 설정": [pd.read_parquet(R4 / f"test_s{s}.parquet") for s in range(5)]}
    rows = []
    for period, mask in [("시험 전체", lambda d: d["ds"].notna()),
                         ("의료 공백 달", lambda d: d["ds"].between(*GAP)),
                         ("그 외 달", lambda d: ~d["ds"].between(*GAP))]:
        a = per_series(ar[mask(ar)], "ARIMAX_wd", sc)
        rows.append(dict(period=period, model="ARIMAX", rmsse=a["rmsse"].mean(), cov80=a["cov80"].mean()))
        for name, cvs in lg.items():
            ps = [per_series(c[mask(c)], "LGBM", sc) for c in cvs]
            r = pd.concat([p["rmsse"] for p in ps], axis=1).mean(axis=1).reindex(a.index)
            cov = pd.concat([p["cov80"] for p in ps], axis=1).mean(axis=1)
            d = (r - a["rmsse"]).values
            rows.append(dict(period=period, model=f"LightGBM {name}", rmsse=r.mean(), cov80=cov.mean(),
                             win=(r < a["rmsse"]).mean(), n=len(d), **boot(d)))
    res = pd.DataFrame(rows)
    res.to_parquet(R4 / "compare.parquet", index=False)
    pd.set_option("display.width", 250)
    print(res.round(4).to_string())
    print(json.load(open(R4 / "selected.json")))


if __name__ == "__main__":
    main()
