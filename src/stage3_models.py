"""3단계 3: 모델과 평가 (docs/stage3_design.md "모델", "분할과 평가", 판정 원칙)

분할 (예측 시점 t, 진행 중 제외)
  검증: 학습 2022.01 ~ (2023.07 - N), 평가 2023.07 ~ 2023.12
  시험: 학습 2022.01 ~ (2024.01 - N), 평가 2024.01 ~ 2025.12  (학습 마지막 N개월은 라벨이 시험 시작 뒤를 보므로 뺀다)
모델 (2026-12-05 설계 수정)
  본문: 기저율, 규칙(업체 ≤2), 로지스틱(S1), 로지스틱(전체), LightGBM(전체, 사전 설정 그대로)
  사후 분석: 로지스틱 누적 추가 L1 = S1 -> L2 = +가격(S3)·과거 이력(S8) -> L3 = +수요(S4~S6)
  가설용: 로지스틱·LightGBM 각각 S2 뺀 것(H2), 성분 수요 S6 뺀 것(H3 주), 수요 S4~S6 뺀 것(H3 보조)
  부록: LightGBM 묶음 하나씩 뺀 것
민감도: (1) N = 6, (2) 학습 2018.01부터(기간 확장, pre2022 표시 변수 추가), (3) 시험 매달 다시 학습
지표: PR-AUC(주), 기준 모델과의 PR-AUC 차이와 95% CI(성분 단위 부트스트랩 10,000회), 경보 예산 재현율(매달 상위 10%·5%), Brier
산출: data/processed/stage3/models/

사용: python src/stage3_models.py [--quick]   (--quick: 부트스트랩 500회, 점검용)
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
from stage1_common import LGB_PARAMS
from stage3_features import GROUPS, CATS, mi, from_mi

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data/processed/stage3/models"
OUT.mkdir(parents=True, exist_ok=True)
SEEDS = [0, 1, 2, 3, 4]
B = 500 if "--quick" in sys.argv else 10000
MAX_DROP = B // 100   # 빈 표본이 1%(10,000번 중 100번)를 넘으면 "불안정" (2026-12-05 사용자 결정)
TRAIN0 = pd.Timestamp("2022-01-01")
VAL = (pd.Timestamp("2023-07-01"), pd.Timestamp("2023-12-01"))
TEST = (pd.Timestamp("2024-01-01"), pd.Timestamp("2025-12-01"))
REF = "logit_S1"
ALL = [c for g in GROUPS.values() for c in g]
DEMAND = GROUPS["S4"] + GROUPS["S5"] + GROUPS["S6"]
NAMES = {"base": "기저율", "rule": "규칙: 업체 ≤2", "logit_S1": "로지스틱 (S1 시장 구조만) = L1",
         "logit_L2": "로지스틱 L2 (S1 + 가격 S3 + 과거 이력 S8)", "logit_L3": "로지스틱 L3 (L2 + 수요 S4~S6)",
         "logit_all": "로지스틱 (전체)", "logit_-S2": "로지스틱 (전체에서 S2 뺌)",
         "logit_-demand": "로지스틱 (전체에서 수요 S4~S6 뺌)", "logit_-S6": "로지스틱 (전체에서 성분 수요 S6 뺌)",
         "lgbm_all": "LightGBM (전체)", "lgbm_-demand": "LightGBM (수요 S4~S6 뺌)"}
LOGIT_COLS = {"logit_S1": GROUPS["S1"], "logit_L2": GROUPS["S1"] + GROUPS["S3"] + GROUPS["S8"],
              "logit_L3": GROUPS["S1"] + GROUPS["S3"] + GROUPS["S8"] + DEMAND, "logit_all": ALL,
              "logit_-S2": [c for c in ALL if c not in GROUPS["S2"]],
              "logit_-demand": [c for c in ALL if c not in DEMAND],
              "logit_-S6": [c for c in ALL if c not in GROUPS["S6"]]}
NAMES.update({f"lgbm_-{g}": f"LightGBM ({g} 뺌)" for g in GROUPS})


# ---------------------------------------------------------------- 모델
def fit_predict(name, tr, te, ycol, extra=()):
    if name == "base":
        return np.full(len(te), tr[ycol].mean())
    if name == "rule":
        return (te["nf"] <= 2).astype(float).values
    if name.startswith("logit"):
        cols = LOGIT_COLS[name] + list(extra)
        num = [c for c in cols if c not in CATS]
        cat = [c for c in cols if c in CATS]
        pre = ColumnTransformer([("num", make_pipeline(SimpleImputer(strategy="median", add_indicator=True),
                                                       StandardScaler()), num),
                                 ("cat", make_pipeline(SimpleImputer(strategy="constant", fill_value="NA"),
                                                       OneHotEncoder(handle_unknown="ignore", min_frequency=20)), cat)])
        m = make_pipeline(pre, LogisticRegression(max_iter=5000))
        X = lambda d: d[cols].astype({c: object for c in cat})
        m.fit(X(tr), tr[ycol].astype(int))
        return m.predict_proba(X(te))[:, 1]
    drop = DEMAND if name == "lgbm_-demand" else GROUPS.get(name.replace("lgbm_-", ""), []) if name != "lgbm_all" else []
    cols = [c for c in ALL if c not in drop] + list(extra)
    ps = [lgb.LGBMClassifier(**dict(LGB_PARAMS, random_state=s, n_jobs=6)).fit(tr[cols], tr[ycol].astype(int))
          .predict_proba(te[cols])[:, 1] for s in SEEDS]
    return np.mean(ps, 0), ps


MODELS = ["base", "rule", "logit_S1", "logit_L2", "logit_L3", "logit_all", "logit_-S2", "logit_-S6", "logit_-demand",
          "lgbm_all"] + [f"lgbm_-{g}" for g in GROUPS] + ["lgbm_-demand"]
SUB_MODELS = ("rule", "logit_S1", "logit_all", "logit_-S6", "logit_-demand", "lgbm_all", "lgbm_-S6", "lgbm_-demand")


def run(tr, te, ycol, models, extra=()):
    pred, seeds = {}, {}
    for m in models:
        r = fit_predict(m, tr, te, ycol, extra)
        if isinstance(r, tuple):
            pred[m], seeds[m] = r
        else:
            pred[m] = r
        print(f"    {m}: PR-AUC {ap(te[ycol].values, pred[m]):.4f}", flush=True)
    return pred, seeds


# ---------------------------------------------------------------- 지표 (가중치 = 부트스트랩 중복 횟수)
def _blocks(score):
    o = np.argsort(-score, kind="stable")
    s = score[o]
    ends = np.r_[np.nonzero(np.diff(s))[0], len(s) - 1]      # 같은 점수 묶음의 끝 (sklearn과 같은 동점 처리)
    return o, ends


def ap_w(y, score, W):
    """W: (R, n) 가중치 -> 길이 R의 average precision"""
    o, ends = _blocks(score)
    yo = y[o].astype(float)
    Wo = W[:, o]
    tp = np.cumsum(Wo * yo, 1)[:, ends]
    fp = np.cumsum(Wo * (1 - yo), 1)[:, ends]
    prec = tp / np.maximum(tp + fp, 1e-12)
    dtp = np.diff(np.c_[np.zeros(len(W)), tp], axis=1)
    return (dtp * prec).sum(1) / np.maximum(tp[:, -1], 1e-12)


def ap(y, score):
    return float(ap_w(y, score, np.ones((1, len(y))))[0])


def top_flag(score, month, q, seed=0):
    """매달 점수 상위 q 비율에 경보 (동점은 고정 난수로 순서를 정함)"""
    rng = np.random.default_rng(seed)
    tie = rng.random(len(score))
    d = pd.DataFrame({"m": month, "s": score, "t": tie})
    r = d.sort_values(["s", "t"], ascending=False).groupby("m").cumcount()
    n = d.groupby("m")["s"].transform("size")
    return (r.reindex(d.index) < np.ceil(q * n)).values


def boot_weights(cid, n_c, rng, R):
    cnt = np.stack([np.bincount(rng.integers(0, n_c, n_c), minlength=n_c) for _ in range(R)])
    return cnt[:, cid].astype(float)


def evaluate(te, ycol, pred, pairs, subsets, tag):
    """점 추정 + 성분 단위 부트스트랩. pairs: [(a, b)] -> a - b 차이; subsets: {이름: bool 배열}"""
    y = te[ycol].values.astype(bool)
    cid, uniq = pd.factorize(te["c4"])
    n_c = len(uniq)
    month = mi(te["ds"]).values
    flags = {(m, q): top_flag(pred[m], month, q) for m in pred for q in (0.10, 0.05)}
    rng = np.random.default_rng(20261205)
    # 점 추정
    rows = []
    for m, s in pred.items():
        rows.append(dict(split=tag, model=m, name=NAMES.get(m, m), n=len(y), pos=int(y.sum()), base=y.mean(),
                         prauc=ap(y, s), rec10=(flags[(m, .10)] & y).sum() / y.sum(),
                         rec05=(flags[(m, .05)] & y).sum() / y.sum(),
                         prec10=(flags[(m, .10)] & y).sum() / flags[(m, .10)].sum(),   # 상위 10% 경보 중 실제 보고 비율
                         brier=float(np.mean((s - y) ** 2))))
    point = pd.DataFrame(rows)
    point["x_base"] = point["prauc"] / point["base"]
    # 부트스트랩
    acc = {k: [] for k in ["ap", "rec10", "sub"]}
    for start in range(0, B, 100):
        R = min(100, B - start)
        W = boot_weights(cid, n_c, rng, R)
        acc["ap"].append({m: ap_w(y, s, W) for m, s in pred.items()})
        yw = W * y
        acc["rec10"].append({m: (yw * flags[(m, .10)]).sum(1) / yw.sum(1) for m in pred})
        sub = {}
        for sn, mask in subsets.items():
            Ws = W[:, mask]
            ys = y[mask]
            # 빈 표본 (2026-12-05): 그 집단의 공급부족이 0개인 표본은 지표를 계산할 수 없어 NaN으로 두고 빼고 CI를 구한다
            empty = (Ws * ys).sum(1) == 0
            base = np.where(empty, np.nan, (Ws * ys).sum(1) / Ws.sum(1))
            for m in SUB_MODELS:
                if m in pred:
                    sub[(sn, m)] = np.where(empty, np.nan, ap_w(ys, pred[m][mask], Ws))
            sub[(sn, "base")] = base
            sub[(sn, "_empty")] = empty
        acc["sub"].append(sub)
    cat = lambda key: {k: np.concatenate([a[k] for a in acc[key]]) for k in acc[key][0]}
    A, R10, S = cat("ap"), cat("rec10"), cat("sub")
    ci = lambda x: (float(np.nanpercentile(x, 2.5)), float(np.nanpercentile(x, 97.5)))   # 빈 표본(NaN) 제외
    point[["prauc_lo", "prauc_hi"]] = [ci(A[m]) for m in point["model"]]
    point[["rec10_lo", "rec10_hi"]] = [ci(R10[m]) for m in point["model"]]
    diffs = []
    for a, b in pairs:
        if a in pred and b in pred:
            d = A[a] - A[b]
            r = R10[a] - R10[b]
            diffs.append(dict(split=tag, a=a, b=b, diff=ap(y, pred[a]) - ap(y, pred[b]), lo=ci(d)[0], hi=ci(d)[1],
                              rec10_diff=float((flags[(a, .1)] & y).sum() - (flags[(b, .1)] & y).sum()) / y.sum(),
                              rec10_lo=ci(r)[0], rec10_hi=ci(r)[1]))
    diffs = pd.DataFrame(diffs)
    subrows = []
    for sn, mask in subsets.items():
        ys = y[mask]
        n_drop = int(S[(sn, "_empty")].sum())      # 버린 빈 표본 수. MAX_DROP(1%) 넘으면 "불안정", 해석하지 않음
        for m in SUB_MODELS:
            if m not in pred:
                continue
            p = ap(ys, pred[m][mask])
            x = S[(sn, m)] / S[(sn, "base")]
            subrows.append(dict(split=tag, subset=sn, model=m, n=int(mask.sum()), pos=int(ys.sum()),
                                pos_c4=int(te.loc[mask & y, "c4"].nunique()), base=ys.mean(),
                                prauc=p, lo=ci(S[(sn, m)])[0], hi=ci(S[(sn, m)])[1], x_base=p / ys.mean(),
                                x_lo=ci(x)[0], x_hi=ci(x)[1], n_drop=n_drop, unstable=n_drop > MAX_DROP))
    subrows = pd.DataFrame(subrows)
    hyp = {}
    for full, nod, no6 in [("logit_all", "logit_-demand", "logit_-S6"), ("lgbm_all", "lgbm_-demand", "lgbm_-S6")]:
        if full not in pred or (("독과점", full) not in S):
            continue
        # H1: 시장 구조만 쓴 로지스틱이 전체 모델 PR-AUC의 몇 %인가 (기준 80%)
        hyp[f"H1_S1_over_{full}"] = dict(point=ap(y, pred["logit_S1"]) / ap(y, pred[full]),
                                         ci=ci(A["logit_S1"] / A[full]))
        # H3 (주): 공개 성분에서 성분 수요 S6을 넣었을 때 PR-AUC 차이. 비공개 성분에 없는 수요 정보는 S6뿐이다
        # H3 (보조): 수요 S4~S6 전체. 집단별 값은 전체 모델 점수를 그 집단에 한정해 계산한다
        if ("public", full) in S:
            mk = subsets["public"]
            for tag3, other in [("S6", no6), ("S4S6", nod)]:
                if other in pred:
                    hyp[f"H3_{tag3}_public_{full}_minus_{other}"] = dict(
                        point=ap(y[mk], pred[full][mk]) - ap(y[mk], pred[other][mk]),
                        ci=ci(S[("public", full)] - S[("public", other)]),
                        pos=int(y[mk].sum()), pos_c4=int(te.loc[mk & y, "c4"].nunique()),
                        n_drop=int(S[("public", "_empty")].sum()))
        # H4: 기저율 대비 배수, 독과점 - 경쟁
        xm = S[("독과점", full)] / S[("독과점", "base")]
        xc = S[("경쟁", full)] / S[("경쟁", "base")]
        pm_ = subrows.query("subset=='독과점' and model==@full")["x_base"].iloc[0]
        pc_ = subrows.query("subset=='경쟁' and model==@full")["x_base"].iloc[0]
        hyp[f"H4_xbase_mono_minus_comp_{full}"] = dict(
            point=pm_ - pc_, ci=ci(xm - xc), mono=pm_, comp=pc_,
            pos_c4_mono=int(te.loc[subsets["독과점"] & y, "c4"].nunique()),
            pos_c4_comp=int(te.loc[subsets["경쟁"] & y, "c4"].nunique()),
            n_drop=int((S[("독과점", "_empty")] | S[("경쟁", "_empty")]).sum()))
    # 보고서 결론 기준 (설계 수정 2): PR-AUC CI 하한 > 기저율 그리고 상위 10% 재현율 CI 하한 > 10%
    for m in ("logit_S1", "logit_all", "lgbm_all"):
        if m in pred:
            r = point.set_index("model").loc[m]
            hyp[f"usable_{m}"] = dict(prauc_lo=r["prauc_lo"], base=r["base"], rec10_lo=r["rec10_lo"],
                                      prec10=r["prec10"], n_met=int(r["prauc_lo"] > r["base"]) + int(r["rec10_lo"] > 0.10))
    return point, diffs, subrows, hyp, flags


def subsets_of(te):
    s = {"독과점": (te["mono"] == "독과점").values, "경쟁": (te["mono"] == "경쟁").values}
    for k, v in {"public": "public", "nonpublic": "nonpublic", "missing_ge3": "missing_ge3"}.items():
        s[k] = (te["status_l3"].astype(str) == v).values
    for r in ["내복", "주사", "외용"]:
        s[r] = (te["route3"] == r).values
    for b in ["호흡기·감염", "만성질환", "기타"]:
        s[b] = (te["bundle1"] == b).values
    return {k: v for k, v in s.items() if v.sum() > 0 and te.loc[v, "y3"].sum() > 0}


def split(f, ycol, n, start, lo, hi, train0=TRAIN0):
    last = from_mi([mi(pd.Series([lo]))[0] - n])[0]
    tr = f[(f["ds"] >= train0) & (f["ds"] <= last)]
    te = f[f["ds"].between(lo, hi)].reset_index(drop=True)
    return tr, te


def main():
    f = pd.read_parquet(OUT.parent / "features.parquet")
    f = f[~f["ongoing"]].reset_index(drop=True)
    pd.set_option("display.width", 250)
    pairs = [(m, REF) for m in MODELS if m != REF] + [(m, "lgbm_all") for m in MODELS if m.startswith("lgbm_-")] + \
        [("logit_L2", "logit_S1"), ("logit_L3", "logit_L2"), ("logit_all", "logit_L3"), ("logit_all", "lgbm_all"),
         ("logit_all", "logit_-S2"), ("lgbm_all", "lgbm_-S2"), ("logit_all", "logit_-S6"), ("lgbm_all", "lgbm_-S6"),
         ("logit_all", "logit_-demand")]
    res = {}
    # 본 분석: 검증, 시험 (N = 3)
    for tag, (lo, hi) in {"val": VAL, "test": TEST}.items():
        tr, te = split(f, "y3", 3, TRAIN0, lo, hi)
        print(f"\n== {tag}: 학습 {tr['ds'].min():%Y.%m}~{tr['ds'].max():%Y.%m} {len(tr)}행 양성 {int(tr['y3'].sum())}"
              f" | 평가 {len(te)}행 양성 {int(te['y3'].sum())}", flush=True)
        pred, seeds = run(tr, te, "y3", MODELS)
        point, diffs, sub, hyp, flags = evaluate(te, "y3", pred, pairs, subsets_of(te), tag)
        point["seed_min"] = point["model"].map(lambda m: min(ap(te["y3"].values, s) for s in seeds[m]) if m in seeds else np.nan)
        point["seed_max"] = point["model"].map(lambda m: max(ap(te["y3"].values, s) for s in seeds[m]) if m in seeds else np.nan)
        res[tag] = (point, diffs, sub, hyp)
        if tag == "test":
            P = te[["c4", "ds", "y3", "mono", "status_l3", "route3", "bundle1", "nf"]].copy()
            for m, s in pred.items():
                P[m] = s
            P["flag10_lgbm_all"] = flags[("lgbm_all", .1)]
            P.to_parquet(OUT / "pred_test.parquet", index=False)
            cols = ALL
            imp = np.mean([lgb.LGBMClassifier(**dict(LGB_PARAMS, random_state=s, n_jobs=6, importance_type="gain"))
                           .fit(tr[cols], tr["y3"].astype(int)).feature_importances_ for s in SEEDS], 0)
            pd.Series(imp / imp.sum(), index=cols).sort_values(ascending=False).rename("gain_share") \
                .to_frame().to_parquet(OUT / "importance.parquet")
    # 민감도 1: N = 6
    sens_models = ["base", "rule", "logit_S1", "logit_all", "lgbm_all"]
    tr, te = split(f, "y6", 6, TRAIN0, *TEST)
    print(f"\n== N=6: 학습 ~{tr['ds'].max():%Y.%m} 양성 {int(tr['y6'].sum())} | 평가 양성 {int(te['y6'].sum())}", flush=True)
    pred, _ = run(tr, te, "y6", sens_models)
    te6 = te.assign(y3=te["y6"])
    p6, d6, s6, h6, _ = evaluate(te6, "y3", pred, [(m, REF) for m in sens_models if m != REF] + [("logit_all", "lgbm_all")],
                                 {k: v for k, v in subsets_of(te6).items() if k in ("독과점", "경쟁")}, "test_N6")
    res["test_N6"] = (p6, d6, s6, h6)
    # 민감도 2: 학습 2018.01부터 (pre2022 표시 변수)
    tr, te = split(f, "y3", 3, None, *TEST, train0=pd.Timestamp("2018-01-01"))
    print(f"\n== 학습 2018~: {len(tr)}행 양성 {int(tr['y3'].sum())}", flush=True)
    pred18, _ = run(tr, te, "y3", sens_models, extra=("pre2022",))
    main_pred = pd.read_parquet(OUT / "pred_test.parquet")
    pred_both = {**{f"{m}_2018": pred18[m] for m in sens_models if m not in ("base", "rule")},
                 **{m: main_pred[m].values for m in sens_models}}
    for m in sens_models:
        NAMES[f"{m}_2018"] = NAMES[m] + " [학습 2018~]"
    p18, d18, s18, h18, _ = evaluate(te, "y3", pred_both,
                                     [(f"{m}_2018", m) for m in ("logit_S1", "logit_all", "lgbm_all")] +
                                     [(f"{m}_2018", REF) for m in ("logit_all", "lgbm_all")],
                                     {k: v for k, v in subsets_of(te).items() if k in ("독과점", "경쟁")}, "test_2018")
    res["test_2018"] = (p18, d18, s18, h18)
    # 민감도 3: 시험 매달 다시 학습 (LightGBM 전체)
    tr_, te = split(f, "y3", 3, TRAIN0, *TEST)
    out = np.zeros(len(te))
    for t0 in sorted(te["ds"].unique()):
        trm = f[(f["ds"] >= TRAIN0) & (f["ds"] <= from_mi([mi(pd.Series([t0]))[0] - 3])[0])]
        k = (te["ds"] == t0).values
        out[k] = np.mean([lgb.LGBMClassifier(**dict(LGB_PARAMS, random_state=s, n_jobs=6))
                          .fit(trm[ALL], trm["y3"].astype(int)).predict_proba(te.loc[k, ALL])[:, 1] for s in SEEDS], 0)
    out_lg = np.zeros(len(te))
    for t0 in sorted(te["ds"].unique()):
        trm = f[(f["ds"] >= TRAIN0) & (f["ds"] <= from_mi([mi(pd.Series([t0]))[0] - 3])[0])]
        k = (te["ds"] == t0).values
        out_lg[k] = fit_predict("logit_all", trm, te[k], "y3")
    NAMES["lgbm_all_monthly"] = "LightGBM (전체) [매달 재학습]"
    NAMES["logit_all_monthly"] = "로지스틱 (전체) [매달 재학습]"
    pm, dm, sm, hm, _ = evaluate(te, "y3", {"lgbm_all": main_pred["lgbm_all"].values, "lgbm_all_monthly": out,
                                            "logit_all": main_pred["logit_all"].values, "logit_all_monthly": out_lg,
                                            "logit_S1": main_pred["logit_S1"].values},
                                 [("lgbm_all_monthly", "lgbm_all"), ("logit_all_monthly", "logit_all"),
                                  ("lgbm_all_monthly", REF), ("logit_all_monthly", REF)], {}, "test_monthly")
    res["test_monthly"] = (pm, dm, sm, hm)

    for i, name in enumerate(["point", "diffs", "subsets"]):
        pd.concat([r[i] for r in res.values()], ignore_index=True).to_parquet(OUT / f"{name}.parquet", index=False)
    json.dump({k: r[3] for k, r in res.items()}, open(OUT / "hypotheses.json", "w"), ensure_ascii=False, indent=1)
    for k, r in res.items():
        print(f"\n######## {k}")
        print(r[0].drop(columns=["name"]).round(4).to_string())
        print(r[1].round(4).to_string())
        if len(r[2]):
            print(r[2].round(4).to_string())
        print(json.dumps(r[3], ensure_ascii=False))
    print("\n변수 중요도(gain 비율) 상위 15:")
    print(pd.read_parquet(OUT / "importance.parquet").head(15).round(3).to_string())


if __name__ == "__main__":
    main()
