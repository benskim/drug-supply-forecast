"""R2: 2단계 수요 예측 신호를 3-1단계 경보에 더해 판정 (docs/revision_design.md 1.3절)

수요 신호 묶음 H (예측 시점 t에 t-3월 값, 3-1단계 S5와 같은 시점 규칙):
  dm_exceed    : 실제 ÷ 2단계 ARIMAX 80% 상한 − 1 (1개월 앞 예측, 정합 전), −1 ~ 3으로 자름
  dm_flag      : 상한을 넘었나 (0/1)
  dm_n_exceed3 : 최근 3개월 넘은 횟수
  dm_resid     : 신호 출처. 0 = 성분 자기 예측(461개), 1 = 소속 약효군 잔차 노드, 빈칸 = 신호 없음
  성분이 2단계 461개면 C_성분, 아니고 대표 약효군이 2단계 73개면 R_약효군, 둘 다 아니면 빈칸.
예측값: 2단계 data/processed/stage2/base/{val,test}_*.parquet (32시점) + revision/arimax_fill/fill_*.parquet (19시점)
라벨·나머지 변수: R5-3 수정 라벨 (data/processed/revision/r5/stage3/features.parquet)
판정: 로지스틱 전체 + H 대 로지스틱 전체, 시험 PR-AUC 차이의 성분 부트스트랩 95% CI 하한 > 0 이면 "돕는다".
산출: data/processed/revision/r2/
"""
import sys, json
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
import numpy as np
import pandas as pd
import stage3_models as M
from stage3_features import shift_to, mi

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data/processed/revision/r2"
OUT.mkdir(parents=True, exist_ok=True)
H = ["dm_exceed", "dm_flag", "dm_n_exceed3", "dm_resid"]


def node_signal():
    fs = sorted((ROOT / "data/processed/stage2/base").glob("val_*.parquet")) + \
         sorted((ROOT / "data/processed/stage2/base").glob("test_*.parquet")) + \
         sorted((ROOT / "data/processed/revision/arimax_fill").glob("fill_*.parquet"))
    a = pd.concat([pd.read_parquet(f, columns=["unique_id", "ds", "y", "ARIMAX-hi-80", "cutoff"]) for f in fs])
    a = a[mi(a["ds"]) - mi(a["cutoff"]) == 1]                    # 1개월 앞 예측만
    assert not a.duplicated(["unique_id", "ds"]).any()
    a = a.sort_values(["unique_id", "ds"])
    months = pd.date_range(a["ds"].min(), a["ds"].max(), freq="MS")
    print("예측 시점", a["cutoff"].nunique(), "| 대상 월", a["ds"].min().date(), "~", a["ds"].max().date(),
          "| 빠진 달", len(months) - a["ds"].nunique())
    a["dm_exceed"] = (a["y"] / a["ARIMAX-hi-80"] - 1).clip(-1, 3)
    a["dm_flag"] = (a["y"] > a["ARIMAX-hi-80"]).astype(float)
    a["dm_n_exceed3"] = a.groupby("unique_id")["dm_flag"].transform(lambda s: s.rolling(3).sum())
    return a[["unique_id", "ds", "dm_exceed", "dm_flag", "dm_n_exceed3"]]


def main():
    f = pd.read_parquet(ROOT / "data/processed/revision/r5/stage3/features.parquet")
    meta = pd.read_parquet(ROOT / "data/processed/stage2/meta.parquet")
    comps = set(meta.loc[meta["level"] == "comp", "unique_id"].str[2:])
    g73 = set(meta.loc[meta["level"] == "group", "cls"].astype(str))
    c4, cls = f["c4"].astype(str), f["rep_cls"].astype(str)
    f["node"] = np.where(c4.isin(comps), "C_" + c4, np.where(cls.isin(g73), "R_" + cls, None))
    f["dm_resid"] = np.where(c4.isin(comps), 0.0, np.where(cls.isin(g73), 1.0, np.nan))
    s = shift_to(node_signal().rename(columns={"unique_id": "node"}), 3, keys=("node",))
    f = f.merge(s, on=["node", "ds"], how="left")
    f = f[~f["ongoing"]].reset_index(drop=True)

    tr, te = M.split(f, "y3", 3, M.TRAIN0, *M.TEST)
    for nm, d in [("학습", tr), ("시험", te)]:
        cov = d["dm_exceed"].notna()
        print(f"{nm}: {len(d)}행 양성 {int(d['y3'].sum())} | 신호 있음 행 {cov.mean():.1%}, 양성 중 {cov[d['y3']].mean():.1%}"
              f" | 출처 {d['dm_resid'].value_counts(dropna=False).to_dict()}")
    M.LOGIT_COLS["logit_all_H"] = M.ALL + H
    M.NAMES["logit_all_H"] = "로지스틱 (전체 + 수요 신호 H)"
    M.SUB_MODELS = ("logit_all", "logit_all_H")
    pred, _ = M.run(tr, te, "y3", ["base", "logit_all", "logit_all_H"])
    subsets = {"자기 성분 예측": (te["dm_resid"] == 0).values, "잔차 노드": (te["dm_resid"] == 1).values,
               "신호 없음": te["dm_resid"].isna().values}
    point, diffs, sub, hyp, _ = M.evaluate(te, "y3", pred, [("logit_all_H", "logit_all"), ("logit_all_H", "base")],
                                           subsets, "test_R2")
    pd.set_option("display.width", 250)
    print(point.drop(columns=["name"]).round(4).to_string())
    print(diffs.round(4).to_string())
    print(sub.round(4).to_string())
    point.to_parquet(OUT / "point.parquet", index=False)
    diffs.to_parquet(OUT / "diffs.parquet", index=False)
    sub.to_parquet(OUT / "subsets.parquet", index=False)
    P = te[["c4", "ds", "y3", "dm_resid"]].copy()
    for m, v in pred.items():
        P[m] = v
    P.to_parquet(OUT / "pred_test.parquet", index=False)
    d = diffs.iloc[0]
    json.dump(dict(diff=d["diff"], lo=d["lo"], hi=d["hi"], helps=bool(d["lo"] > 0)),
              open(OUT / "verdict.json", "w"), ensure_ascii=False, indent=1)
    print("판정:", "돕는다" if d["lo"] > 0 else "확인되지 않음", round(d["diff"], 4), (round(d["lo"], 4), round(d["hi"], 4)))


if __name__ == "__main__":
    main()
