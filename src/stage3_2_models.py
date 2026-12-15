"""3-2단계 모델과 평가 (docs/stage3_2_design.md 4·6·7·8절)

단위: 9자리 코드-월(진행 중은 4자리 기준으로 뺌). 학습 라벨 y3(9자리 주 라벨).
채점: 성분-월 점수 = 그 성분 9자리 코드 점수의 최댓값(사전 고정) -> 3-1단계 수정 라벨(R5-3)의 시험지와 같은 행에서 채점.
      민감도: 1 - prod(1 - 코드 점수). 부록: 9자리 라벨로 9자리 점수 채점.
분할: 3-1단계와 같음. 검증 = 학습 2022.01~2023.04, 평가 2023.07~12 (LightGBM 설정 고르기에만 씀)
      시험 = 학습 2022.01~2023.10, 평가 2024.01~2025.12
모델: 3-1 로지스틱 전체(R5-3에서 다시 학습한 점수 재사용), 3-2 로지스틱 전체 / D 뺌 / B 뺌, 3-2 LightGBM 전체(참고)
산출: data/processed/stage3_2/models/
사용: python src/stage3_2_models.py [--quick]
"""
import sys, json
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
import stage3_models as M
from stage1_common import LGB_PARAMS
from stage3_2_features import GROUPS, CATS, mi

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data/processed/stage3_2/models"
OUT.mkdir(parents=True, exist_ok=True)
R5M = ROOT / "data/processed/revision/r5/stage3/models"
SEEDS = [0, 1, 2, 3, 4]
TRAIN0 = pd.Timestamp("2022-01-01")
VAL, TEST = M.VAL, M.TEST
ALL = [c for g in GROUPS.values() for c in g]
LOGIT_CATS = ["route", "form", "rep_cls", "atc_l2"]                 # 성분·함량 일련번호는 LightGBM에만
LOGIT_ALL = [c for c in ALL if c not in ("ingr", "str_serial")]
LOGIT_COLS = {"c92_logit_all": LOGIT_ALL,
              "c92_logit_-D": [c for c in LOGIT_ALL if c not in GROUPS["D"]],
              "c92_logit_-B": [c for c in LOGIT_ALL if c not in GROUPS["B"]]}
NAMES = {"logit_all": "3-1 로지스틱 전체 (수정 라벨)", "logit_S1": "3-1 로지스틱 S1",
         "c92_logit_all": "3-2 로지스틱 전체", "c92_logit_-D": "3-2 로지스틱 (행정처분 D 뺌)",
         "c92_logit_-B": "3-2 로지스틱 (가격 B 뺌)", "c92_lgbm_all": "3-2 LightGBM 전체 (참고)",
         "c92_logit_all_prod": "3-2 로지스틱 전체 [1-∏(1-p)로 올림]"}
GRID = [dict(n_estimators=n, num_leaves=l) for n in (250, 500, 1000) for l in (15, 31)]


def logit(cols, tr, te, y="y3"):
    num = [c for c in cols if c not in LOGIT_CATS]
    cat = [c for c in cols if c in LOGIT_CATS]
    pre = ColumnTransformer([("num", make_pipeline(SimpleImputer(strategy="median", add_indicator=True),
                                                   StandardScaler()), num),
                             ("cat", make_pipeline(SimpleImputer(strategy="constant", fill_value="NA"),
                                                   OneHotEncoder(handle_unknown="ignore")), cat)])
    m = make_pipeline(pre, LogisticRegression(max_iter=5000))
    X = lambda d: d[cols].astype({c: object for c in cat})
    m.fit(X(tr), tr[y].astype(int))
    return m.predict_proba(X(te))[:, 1], m


def lgbm(params, tr, te, seeds=SEEDS, y="y3"):
    ps = [lgb.LGBMClassifier(**dict(LGB_PARAMS, **params, random_state=s, n_jobs=6))
          .fit(tr[ALL], tr[y].astype(int)).predict_proba(te[ALL])[:, 1] for s in seeds]
    return np.mean(ps, 0)


def rollup(te, s, how="max"):
    d = te[["c4", "ds"]].assign(s=s)
    if how == "max":
        return d.groupby(["c4", "ds"])["s"].max()
    return 1 - d.assign(q=np.log1p(-d["s"].clip(upper=1 - 1e-12))).groupby(["c4", "ds"])["q"].sum().pipe(np.exp)


def prep(f):
    # 제형: 학습 구간 9자리 코드 20개 미만인 제형은 "기타" (설계안 6절)
    tr = f[f["ds"] <= pd.Timestamp("2023-10-01")]
    keep = tr.groupby("form", observed=True)["c9"].nunique()
    keep = set(keep[keep >= 20].index)
    f["form"] = f["form"].astype(str).where(f["form"].astype(str).isin(keep), "기타")
    for c in CATS:
        f[c] = f[c].astype(str).astype("category")
    return f


def split(f, lo, hi):
    last = pd.Timestamp(lo) - pd.DateOffset(months=3)
    return f[(f["ds"] >= TRAIN0) & (f["ds"] <= last)], f[f["ds"].between(lo, hi)].reset_index(drop=True)


def main():
    f = pd.read_parquet(ROOT / "data/processed/stage3_2/features_c9.parquet")
    f = prep(f[~f["ongoing"]].reset_index(drop=True))
    log = {}
    # ---------------- 검증: LightGBM 설정 고르기 (4자리로 올린 PR-AUC, 시드 1개)
    tr, va = split(f, *VAL)
    yv = va.groupby(["c4", "ds"])["y3_c4"].max()
    print(f"검증: 학습 {len(tr)}행 양성 {int(tr['y3'].sum())} | 평가 코드-월 {len(va)}, 성분-월 {len(yv)} 양성 {int(yv.sum())}", flush=True)
    grid = []
    for p in GRID:
        s = rollup(va, lgbm(p, tr, va, seeds=[0]))
        grid.append(dict(p, prauc=M.ap(yv.loc[s.index].values.astype(bool), s.values)))
        print("  ", grid[-1], flush=True)
    s, _ = logit(LOGIT_ALL, tr, va)
    s = rollup(va, s)
    log["val_logit_all"] = M.ap(yv.loc[s.index].values.astype(bool), s.values)
    best = max(grid, key=lambda r: r["prauc"])
    sel = {k: best[k] for k in ("n_estimators", "num_leaves")}
    pd.DataFrame(grid).to_csv(OUT / "val_grid.csv", index=False)
    log["lgbm_selected"] = best
    print("고른 설정:", best, "| 검증 3-2 로지스틱 전체", round(log["val_logit_all"], 4), flush=True)
    # ---------------- 시험
    tr, te = split(f, *TEST)
    print(f"\n시험: 학습 {tr['ds'].min():%Y.%m}~{tr['ds'].max():%Y.%m} {len(tr)}행 양성 {int(tr['y3'].sum())}"
          f" (코드 {tr.loc[tr['y3'], 'c9'].nunique()}) | 평가 {len(te)}행 양성 {int(te['y3'].sum())}", flush=True)
    sc = {}
    for m, cols in LOGIT_COLS.items():
        sc[m], fit = logit(cols, tr, te)
        if m == "c92_logit_all":
            coef = pd.Series(fit[-1].coef_[0], index=fit[0].get_feature_names_out())
            coef.rename("coef").to_frame().to_parquet(OUT / "logit_all_coef.parquet")
        print(f"  {m} 완료", flush=True)
    sc["c92_lgbm_all"] = lgbm(sel, tr, te)
    imp = np.mean([lgb.LGBMClassifier(**dict(LGB_PARAMS, **sel, random_state=s, n_jobs=6, importance_type="gain"))
                   .fit(tr[ALL], tr["y3"].astype(int)).booster_.feature_importance("gain") for s in SEEDS], 0)
    pd.Series(imp / imp.sum(), index=ALL).sort_values(ascending=False).rename("gain_share").to_frame() \
        .to_parquet(OUT / "importance.parquet")
    print("  c92_lgbm_all 완료", flush=True)
    # 9자리 예측 저장, 9자리 라벨 채점(부록)
    P9 = te[["c9", "c4", "ds", "y3", "y3_c4"]].copy()
    for m, s in sc.items():
        P9[m] = s
    P9.to_parquet(OUT / "pred_test_c9.parquet", index=False)
    log["c9_label_prauc"] = {m: M.ap(te["y3"].values.astype(bool), s) for m, s in sc.items()}
    log["c9_label_base"] = float(te["y3"].mean())
    # 4자리로 올려 3-1단계 시험지에 붙임
    T = pd.read_parquet(R5M / "pred_test.parquet")
    T["c4"] = T["c4"].astype(str)
    T = T[["c4", "ds", "y3", "mono", "status_l3", "route3", "bundle1", "nf", "base", "logit_S1", "logit_all"]]
    up = {m: rollup(te, s) for m, s in sc.items()}
    up["c92_logit_all_prod"] = rollup(te, sc["c92_logit_all"], "prod")
    U = pd.DataFrame(up).reset_index()
    chk = te.groupby(["c4", "ds"])["y3_c4"].max().rename("y3_c4").reset_index()
    T = T.merge(U, on=["c4", "ds"], how="left").merge(chk, on=["c4", "ds"], how="left")
    miss = T["c92_logit_all"].isna()
    log["rows_31"] = len(T)
    log["rows_missing_32"] = int(miss.sum())
    log["pos_missing_32"] = int(T.loc[miss, "y3"].sum())
    log["label_mismatch"] = int((T.loc[~miss, "y3"] != T.loc[~miss, "y3_c4"].astype(bool)).sum())
    for m in up:                                       # 3-2에 코드가 없는 성분-월: 그 모델의 최저 점수
        T[m] = T[m].fillna(T[m].min())
    T.to_parquet(OUT / "pred_test_c4.parquet", index=False)
    print(f"\n3-1 시험지 {len(T)}행, 3-2 점수 없는 행 {log['rows_missing_32']} (양성 {log['pos_missing_32']}),"
          f" 라벨 불일치 {log['label_mismatch']}", flush=True)
    # ---------------- 채점 (3-1단계 evaluate 그대로)
    M.NAMES.update(NAMES)
    M.SUB_MODELS = ("logit_all", "c92_logit_all", "c92_lgbm_all")
    pred = {m: T[m].values for m in ["base", "logit_S1", "logit_all", *up]}
    pairs = [("c92_logit_all", "logit_all"),                  # 질문 1 (판정)
             ("c92_logit_all", "c92_logit_-D"),               # 질문 3
             ("c92_logit_all", "c92_logit_-B"),               # 질문 4
             ("c92_logit_all_prod", "logit_all"), ("c92_lgbm_all", "logit_all"),
             ("c92_lgbm_all", "c92_logit_all"), ("c92_logit_all_prod", "c92_logit_all")]
    subs = {k: v for k, v in M.subsets_of(T).items() if k in ("독과점", "경쟁", "public", "nonpublic", "내복", "주사")}
    point, diffs, sub, hyp, flags = M.evaluate(T, "y3", pred, pairs, subs, "test")
    point.to_parquet(OUT / "point.parquet", index=False)
    diffs.to_parquet(OUT / "diffs.parquet", index=False)
    sub.to_parquet(OUT / "subsets.parquet", index=False)
    json.dump({"log": log, "hyp": hyp}, open(OUT / "summary.json", "w"), ensure_ascii=False, indent=1, default=float)
    pd.set_option("display.width", 250)
    print(point.drop(columns=["name"]).round(4).to_string())
    print(diffs.round(4).to_string())
    print(sub.round(4).to_string())
    print(json.dumps(log, ensure_ascii=False, default=float, indent=1))
    print("\n중요도 상위 15:\n", pd.read_parquet(OUT / "importance.parquet").head(15).round(3).to_string())


if __name__ == "__main__":
    main()
