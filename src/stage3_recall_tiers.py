"""3단계 사후 분석: 경보가 잡은 비율을 분모 세 가지로 다시 센다 (2026-12-08)

질문: 보고서의 "상위 10% 경보가 잡는 비율"(성분-월 기준 재현율)은 모델이 맞힐 수 있게 정한 범위
(급여목록 성분, 새 공급부족, 진행 중 제외)가 분모다. 현실의 공급부족·공급중단 보고 전체를 분모로 하면,
그리고 수요 자료(사용량 공개)가 있는 성분으로 좁히면 얼마인가.

단위: 보고 1건 (식약처 보고 일련번호). 한 보고가 성분 여럿에 연결되면 그중 하나라도 경보에 오르면 잡은 것으로 본다.
잡음: 보고 달 M의 k개월 전 예측 시점(M-k)의 위험 상위 10% 경보 목록에 그 성분이 있었다. k = 1, 2, 3을 따로 센다.
      (세 시점 중 한 번이라도로 세면 무작위 기준이 목록이 달마다 얼마나 바뀌는지에 따라 10~27%로 달라져 비교가 어렵다.)
대상 보고 달: 2024.04~2026.01 (세 예측 시점이 모두 시험 기간 2024.01~2025.12 안에 있는 달).
모델: 판단 모델(로지스틱, 정보 전체). 비교로 LightGBM(정보 전체).
추가 (2026-12-08): 공개 성분-월 재현율(분모 ⑤의 성분-월 판)의 신뢰구간.
출력: 표준출력 (data/processed/stage3/recall_tiers_stdout.log 로 저장)
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from stage3_models import top_flag  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
S3 = ROOT / "data/processed/stage3"
M0, M1 = pd.Timestamp("2024-04-01"), pd.Timestamp("2026-01-01")


def mi(s):
    s = pd.to_datetime(s)
    return s.dt.year * 12 + s.dt.month - 1


pred = pd.read_parquet(S3 / "models/pred_test.parquet")
pred["t"] = mi(pred["ds"])
for m in ["logit_all", "lgbm_all"]:
    pred["f_" + m] = top_flag(pred[m].values, pred["ds"].values, 0.10)
scored = set(zip(pred["c4"].astype(str), pred["t"]))
pub = set(zip(pred.loc[pred["status_l3"] == "public", "c4"].astype(str), pred.loc[pred["status_l3"] == "public", "t"]))
flag = {m: set(zip(pred.loc[pred["f_" + m], "c4"].astype(str), pred.loc[pred["f_" + m], "t"])) for m in ["logit_all", "lgbm_all"]}

# 기준: 보고서의 성분-월 재현율
for m in ["logit_all", "lgbm_all"]:
    y = pred["y3"].values
    f = pred["f_" + m].values
    p = (pred["status_l3"] == "public").values
    print(f"[성분-월 재현율] {m}: 전체 {f[y].mean():.3f} ({int(f[y].sum())}/{int(y.sum())}) | "
          f"공개 성분-월만 {f[y & p].mean():.3f} ({int(f[y & p].sum())}/{int((y & p).sum())})")
    # 공개 성분-월 재현율의 95% 신뢰구간 (본문과 같은 성분 단위 부트스트랩 10,000번)
    d = pred[(pred["status_l3"] == "public") & pred["y3"]]
    g = d.groupby(d["c4"].astype(str))["f_" + m].agg(["sum", "size"])
    kk, nn = g["sum"].values, g["size"].values
    rng = np.random.default_rng(0)
    bs = [kk[i].sum() / nn[i].sum() for i in (rng.integers(0, len(g), len(g)) for _ in range(10000))]
    lo, hi = np.percentile(bs, [2.5, 97.5])
    print(f"    공개 성분-월 재현율 95% 신뢰구간 {lo:.3f}~{hi:.3f} (성분 {len(g)}개)")


def load(kind):
    d = pd.read_csv(ROOT / f"data/shortage/supply_{kind}_c4_2018.csv", dtype={"c4": str})
    d["rm"] = pd.to_datetime(d["report_month"])
    d = d[d["valid"] & (d["rm"] >= M0) & (d["rm"] <= M1)].copy()
    d["c4"] = d["c4"].str.zfill(4).where(d["c4"].notna())
    d["t"] = mi(d["rm"])
    return d


def tiers(d, model, k):
    """보고 단위 표 (예측 시점 M-k)"""
    rows = []
    for seq, g in d.groupby("report_seq"):
        c4s = [c for c in g["c4"].dropna().unique()]
        o = int(g["t"].iloc[0]) - k
        rows.append(dict(seq=seq, linked=len(c4s) > 0, inb=bool(g["in_benefit"].fillna(False).any()),
                         new=bool(g["new_event"].fillna(False).any()),
                         scored=any((c, o) in scored for c in c4s), public=any((c, o) in pub for c in c4s),
                         caught=any((c, o) in flag[model] for c in c4s)))
    r = pd.DataFrame(rows)
    r["p_rand"] = np.where(r["scored"], 0.10, 0.0)
    return r


def wilson(k, n, z=1.96):
    ph = k / n
    c = (ph + z * z / (2 * n)) / (1 + z * z / n)
    h = z * np.sqrt(ph * (1 - ph) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return c - h, c + h


def show(name, r):
    L = r["linked"] & r["inb"]
    steps = [("① 현실: 유효 보고 전체", np.ones(len(r), bool)),
             ("② 성분에 연결되고 급여목록에 있음", L.values),
             ("③ ② 중 새 보고 (직전 보고와 6개월 넘게 떨어짐)", (L & r["new"]).values),
             ("④ ③ 중 그 시점 경보 점수가 있음 (진행 중 아님)", (L & r["new"] & r["scored"]).values),
             ("⑤ ④ 중 그 시점 사용량 공개 성분", (L & r["new"] & r["scored"] & r["public"]).values)]
    print(f"\n== {name}")
    for lab, m in steps:
        n, kk = int(m.sum()), int((m & r["caught"].values).sum())
        if not n:
            print(f"  {lab}: 0건"); continue
        lo, hi = wilson(kk, n)
        print(f"  {lab}: 보고 {n}건, 잡음 {kk}건, 잡은 비율 {kk / n:.1%} (95% {lo:.1%}~{hi:.1%}), "
              f"무작위 기댓값 {r['p_rand'].values[m].mean():.1%}")
    print(f"  (② 밖 {int((~L).sum())}건: 성분 연결 안 됨 {int((~r['linked']).sum())}, 급여목록 밖 {int((r['linked'] & ~r['inb']).sum())})"
          f" | (재보고 {int((L & ~r['new']).sum())}건 중 잡음 {int((L & ~r['new'] & r['caught']).sum())})")


lack, stop = load("lack"), load("stop")
print(f"\n대상 보고 달 {M0:%Y.%m}~{M1:%Y.%m}: 공급부족 유효 {lack['report_seq'].nunique()}건, 공급중단 유효 {stop['report_seq'].nunique()}건")
for model in ["logit_all", "lgbm_all"]:
    for k in [1, 2, 3]:
        print(f"\n######## 모델 {model}, 보고 {k}개월 전 경보 목록")
        rl, rs = tiers(lack, model, k), tiers(stop, model, k)
        show("공급부족", rl)
        show("공급중단 (모델이 맞히도록 학습하지 않음, 참고)", rs)
        show("공급부족 + 공급중단", pd.concat([rl, rs], ignore_index=True))
