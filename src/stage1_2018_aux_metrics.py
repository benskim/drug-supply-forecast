"""1단계 2018 실행의 보조 지표: MASE와 척도 분위수 손실 (블로그 3-1·3-2부 보조 지표 표)

- 예측값은 stage1_2018.py가 저장한 것을 그대로 쓴다 (다시 학습하지 않음).
- 척도(분모): RMSSE와 같은 기준 기간 2018.01~2021.12, 전월 값 예측의 평균 절대오차 (Hyndman & Koehler 2006의 MASE).
- 분위수 손실: 10%(80% 구간 아래 끝), 50%(점 예측), 90%(80% 구간 위 끝)의 pinball loss 평균을 같은 분모로 나눔.
- LightGBM·앙상블 B는 시드 0~2 평균.
- 산출: data/processed/stage1_2018/aux_metrics.parquet (분할 × 모델의 약효군 평균)
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
import numpy as np
import pandas as pd
from stage1_common import load_raw, build_panel, eligibility
import stage1_2018 as s

MODELS = [("SeasonalNaive", "SeasonalNaive"), ("ETS", "ETS"), ("ETS_wd", "근무일수 보정 ETS"),
          ("ARIMAX", "ARIMAX"), ("LGBM", "LightGBM (시드 3회)"), ("ENS", "앙상블 B")]


def pinball(y, q, u):
    d = y - q
    return np.maximum(u * d, (u - 1) * d)


def node_metrics(m, model, sc):
    c = m.join(sc, on="unique_id")
    g = c.groupby("unique_id")
    mae = (c["y"] - c[model]).abs().groupby(c["unique_id"]).mean()
    out = pd.DataFrame({"mase": mae / g["s_mae1"].first()})
    lo, hi = f"{model}-lo-80", f"{model}-hi-80"
    if lo in c:
        pl = (pinball(c["y"], c[lo], 0.1) + pinball(c["y"], c[model], 0.5) + pinball(c["y"], c[hi], 0.9)) / 3
        out["spl"] = pl.groupby(c["unique_id"]).mean() / g["s_mae1"].first()
    return out


def main():
    ids = eligibility(load_raw()).query("eligible").index.tolist()
    df = build_panel(ids)
    df = df[df["ds"] >= s.START].reset_index(drop=True)
    sc = df[df["ds"] <= s.SCALE_END].sort_values(["unique_id", "ds"])
    sc = sc.groupby("unique_id")["y"].diff().abs().groupby(sc["unique_id"]).mean().rename("s_mae1").to_frame()
    rows = []
    for split in s.SPLITS:
        m = s.assemble(split)
        for key, name in MODELS:
            if key in ("LGBM", "ENS"):
                rs = [node_metrics(m, f"{key}_s{sd}", sc) for sd in s.SEEDS]
                r = sum(rs) / len(rs)
            else:
                r = node_metrics(m, key, sc)
            rows.append(dict(split=split, model=key, name=name, n=len(r),
                             mase=r["mase"].mean(), mase_med=r["mase"].median(),
                             spl=r["spl"].mean() if "spl" in r else np.nan))
    out = pd.DataFrame(rows)
    out.to_parquet(s.OUT / "aux_metrics.parquet")
    print(out.to_string(index=False))


if __name__ == "__main__":
    main()
