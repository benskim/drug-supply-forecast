"""R4-1: 1단계 LightGBM 설정 조정 (docs/revision_design.md 2.3절)

- 입력 정보·목표 변환은 1단계 최종 그대로(stepwise_selected.json: G1+G2+G5+G8, N2).
- 격자 27개(사전 고정): 잎 수 {15, 31, 63} × 잎당 최소 표본 {10, 30, 60} × 나무 수 {250, 500, 1000},
  학습률 0.03, 나머지는 1단계 LGB_PARAMS와 같음. (mlforecast 교차검증은 창마다 조기 종료를 못 해서
  나무 수를 격자에 넣었다.)
- 고르기: 1단계 검증(2023.12까지 자료, 12창·2개월 간격), 시드 0, 평균 RMSSE 최소.
- 시험: 고른 설정으로 시험 22창, 시드 0~4, 80% 구간(conformal 12창, 1단계 최종과 같음).
  시험 결과는 설정 고르기에 쓰지 않는다.

사용:
  python src/rev_r4_tune.py val      # 격자 검증 (재시작 가능)
  python src/rev_r4_tune.py test     # 고른 설정으로 시험
"""
import sys, json, time, itertools
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
import pandas as pd
from stage1_common import (ROOT, build_panel, eligibility, load_raw, run_cv, series_metrics, summarize, scales,
                           OUT as S1, VAL_END, VAL_WIN, VAL_STEP, TEST_WIN, TEST_STEP, LGB_PARAMS)

OUT = ROOT / "data/processed/revision/r4"
OUT.mkdir(parents=True, exist_ok=True)
GRID = list(itertools.product([15, 31, 63], [10, 30, 60], [250, 500, 1000]))
N_JOBS = int(sys.argv[2]) if len(sys.argv) > 2 else 2


def params(leaves, mcs, ntree, seed=0):
    return {**LGB_PARAMS, "num_leaves": leaves, "min_child_samples": mcs, "n_estimators": ntree,
            "random_state": seed, "n_jobs": N_JOBS}


def main():
    mode = sys.argv[1]
    ids = eligibility(load_raw()).query("eligible").index.tolist()
    df = build_panel(ids)
    sc = scales(df)
    sel = json.load(open(S1 / "stepwise_selected.json"))
    gs, norm = sel["groups"], sel["norm"]
    if mode == "val":
        d = df[df["ds"] <= VAL_END]
        rows = []
        for leaves, mcs, ntree in GRID:
            f = OUT / f"val_l{leaves}_m{mcs}_n{ntree}.parquet"
            t0 = time.time()
            if not f.exists():
                run_cv(d, gs, norm, VAL_WIN, VAL_STEP, params=params(leaves, mcs, ntree)).to_parquet(f, index=False)
            cv = pd.read_parquet(f)
            r = dict(num_leaves=leaves, min_child_samples=mcs, n_estimators=ntree,
                     **summarize(series_metrics(cv, "LGBM", sc)))
            rows.append(r)
            print(leaves, mcs, ntree, round(r["rmsse_mean"], 4), f"{time.time() - t0:.0f}초", flush=True)
        res = pd.DataFrame(rows).sort_values("rmsse_mean")
        res.to_parquet(OUT / "val_grid.parquet", index=False)
        best = res.iloc[0]
        json.dump({k: int(best[k]) for k in ["num_leaves", "min_child_samples", "n_estimators"]} |
                  {"val_rmsse": float(best["rmsse_mean"])}, open(OUT / "selected.json", "w"))
        print(res.round(4).to_string())
    elif mode == "test":
        b = json.load(open(OUT / "selected.json"))
        for seed in range(5):
            f = OUT / f"test_s{seed}.parquet"
            if f.exists():
                continue
            t0 = time.time()
            p = params(b["num_leaves"], b["min_child_samples"], b["n_estimators"], seed)
            run_cv(df, gs, norm, TEST_WIN, TEST_STEP, level=[80], params=p,
                   conformal_windows=12).to_parquet(f, index=False)
            print("test seed", seed, f"{time.time() - t0:.0f}초", flush=True)


if __name__ == "__main__":
    main()
