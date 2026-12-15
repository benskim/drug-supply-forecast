"""블로그 시리즈 「공개 데이터로 의약품 수급 예측하기」 그림 (내부 용어 없이 다시 그림)
출력: self-intro-main/ko/series/supply-forecast/images/
p2_*  0단계 결과, p3_*·p4_* 1단계(학습 시작 2018) 결과, p5_* 2단계 결과. 6부는 3단계 그림을 그대로 복사.
그림 번호는 글의 캡션에서 붙이므로 그림 안에는 넣지 않는다.
"""
import os, sys, shutil
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
P = ROOT / "data/processed"
IMG = Path(os.environ.get("BLOG_IMG_DIR", Path.home() / "Projects/self-intro-main/ko/series/supply-forecast/images"))
C1, C2, C3, C4, C5 = "#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"
INK, INK2, GRID, NEUTRAL = "#191919", "#666666", "#e6e6e6", "#b5b5b5"
plt.rcParams.update({"font.family": "Apple SD Gothic Neo", "axes.unicode_minus": False, "font.size": 10,
                     "axes.edgecolor": NEUTRAL, "axes.labelcolor": INK2, "xtick.color": INK2,
                     "ytick.color": INK2, "text.color": INK, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
                     "axes.axisbelow": True, "savefig.dpi": 200, "savefig.bbox": "tight"})


def save(fig, name):
    IMG.mkdir(parents=True, exist_ok=True)
    fig.savefig(IMG / name)
    plt.close(fig)
    print("저장", name)


# ---------------------------------------------------------------- 2부
def p2_mapping():
    ms = pd.read_parquet(P / "multi_scale.parquet")
    ms["year"] = ms["year"].astype(str)
    allr, yrs = ms[ms["year"] == "all"].iloc[0], ms[ms["year"] != "all"]
    cats = [("성분 수로 세면", "pct_c4"), ("제품 수로 세면", "pct_prod"), ("사용량으로 세면", "pct_qty")]
    fig, ax = plt.subplots(figsize=(8.5, 4.2))
    x = np.arange(3); w = 0.36
    for k, (lab, col, off) in enumerate([("제품 하나라도 다른 약효군이면", C1, -w / 2 - 0.01),
                                         ("다른 약효군 제품이 5% 이상일 때만", C2, w / 2 + 0.01)]):
        pre = "strict_" if k == 0 else "nonminor_"
        v = [allr[pre + c] for _, c in cats]
        lo = [allr[pre + c] - yrs[pre + c].min() for _, c in cats]
        hi = [yrs[pre + c].max() - allr[pre + c] for _, c in cats]
        bars = ax.bar(x + off, v, w, color=col, label=lab)
        ax.errorbar(x + off, v, yerr=[np.clip(lo, 0, None), np.clip(hi, 0, None)], fmt="none", ecolor=INK,
                    capsize=3, lw=1)
        for r, val in zip(bars, v):
            ax.text(r.get_x() + r.get_width() / 2, 0.3, f"{val:.1f}%", ha="center", va="bottom", fontsize=9,
                    color="white", weight="bold")
    ax.axhline(10, color=INK2, lw=1, ls="--")
    ax.text(2.62, 10.2, "미리 정한 기준 10%", fontsize=8, color=INK2, ha="right")
    ax.set_xticks(x); ax.set_xticklabels([c[0] for c in cats])
    ax.set_ylabel("두 약효군 이상에 걸친 성분의 비율 (%)")
    ax.grid(axis="x", visible=False)
    ax.legend(loc="upper left", frameon=False, fontsize=8.5, title="여러 약효군에 걸쳤다고 보는 기준",
              title_fontsize=8.5)
    ax.set_title("같은 현상이 세는 방법에 따라 3%로도 11%로도 보인다 (2018~2025, 막대 끝 선은 연도별 범위)",
                 loc="left", fontsize=10.5)
    save(fig, "p2_mapping.png")


def p2_hidden_vs_resid():
    cd = pd.read_parquet(P / "class_diagnostics.parquet")
    d = cd[cd["resid_node"].isin(["가능: 단일 매핑", "조건부: 오염 있음"]) & cd["nonpub_c4_share"].notna()].copy()
    d["x"] = d["nonpub_c4_share"] * 100
    d["y"] = d["nonpub_qty_share"] * 100
    below, gap = (d["y"] < d["x"]).mean(), (d["x"] - d["y"]).median()
    fig, ax = plt.subplots(figsize=(8.5, 6.2))
    sz = lambda q: 14 + 420 * np.sqrt(q / d["off_qty"].max())
    for key, lab, col, mk in [("조건부: 오염 있음", "다중 소속 약효군 (다른 약효군에도 걸친 성분이 있음)", NEUTRAL, "s"),
                              ("가능: 단일 매핑", "단일 소속 약효군 (모든 성분이 이 약효군에만 속함)", C1, "o")]:
        g = d[d["resid_node"] == key]
        ax.scatter(g["x"], g["y"], s=sz(g["off_qty"]), c=col, marker=mk, edgecolors="white", linewidths=0.8,
                   alpha=0.9, label=f"{lab}, {len(g)}개", zorder=3 if col == C1 else 2)
    ax.plot([0, 100], [0, 100], color=INK2, lw=1, ls="--", zorder=1)
    ax.text(99, 70, "대각선:\n두 비율이 같은 선", fontsize=8, color=INK2, ha="right")
    lab = {"214": "214 혈압강하제", "218": "218 동맥경화용제", "222": "222 진해거담제", "396": "396 당뇨병용제",
           "243": "243 갑상선호르몬제", "322": "322 무기질제제", "223": "223 의료용 산소 등", "117": "117 정신신경용제"}
    off = {"223": (-6, -14, "right"), "243": (-8, 6, "right"), "322": (6, 2, "left"), "218": (8, -10, "left"),
           "117": (-8, 6, "right"), "222": (8, 4, "left"), "214": (8, -6, "left"), "396": (10, 0, "left")}
    for cid, name in lab.items():
        if cid not in d.index:
            continue
        r = d.loc[cid]
        dx, dy, ha = off[cid]
        ax.annotate(name, (r["x"], r["y"]), xytext=(dx, dy), textcoords="offset points", fontsize=7.8, ha=ha,
                    color=C1 if r["resid_node"].startswith("가능") else INK2)
    ax.text(97, 3, f"대각선 아래 {below:.0%}, 두 비율의 차이 중앙값 {gap:.0f}%p:\n가려진 성분은 많지만 그 사용량은 작다",
            fontsize=8.5, color=INK2, ha="right", va="bottom")
    ax.set_xlabel("가려진 성분의 비율 (%): 그 약효군 성분 중 사용량이 공개되지 않은 성분 (개수 기준)")
    ax.set_ylabel("잔차 비율 (%): (공식 합계 - 공개 성분 합) ÷ 공식 합계 (사용량 기준)")
    ax.set_xlim(-3, 103); ax.set_ylim(-3, 103)
    ax.legend(loc="upper left", bbox_to_anchor=(0, -0.1), ncol=1, frameon=False, fontsize=8.5, markerscale=0.6)
    ax.set_title("가려진 성분은 개수로는 많아도 사용량으로는 작다 (점 크기 = 약효군 사용량, 2018~2025 평균)",
                 loc="left", fontsize=10.5)
    save(fig, "p2_hidden_vs_resid.png")


def p2_residual_examples():
    b = pd.read_parquet(P / "class_month_bottomup.parquet")
    b["ds"] = pd.to_datetime(b["ym"].astype(str) + "01")
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, cid, title in [(axes[0], "396", "396 당뇨병용제: 다른 약효군과 섞인 성분이 없다"),
                           (axes[1], "236", "236 이담제: 다른 약효군 몫이 섞여 들어온다")]:
        x = b[b["rep_cls"] == cid].sort_values("ds")
        ax.plot(x["ds"], x["off_qty"] / 1e6, color=INK, lw=2, label="약효군 공식 합계")
        ax.plot(x["ds"], x["bu_qty"] / 1e6, color=C1, lw=2, label="공개된 성분 사용량의 합")
        ax.plot(x["ds"], x["resid_qty"] / 1e6, color=C2, lw=2, label="잔차 = 공식 합계 - 공개 성분 합")
        ax.axhline(0, color=INK2, lw=0.8)
        ratio = x["bu_qty"].sum() / x["off_qty"].sum()
        ax.set_title(f"{title}\n공개 성분 합 ÷ 공식 합계 = {ratio:.2f}배", loc="left", fontsize=10)
        ax.set_ylabel("사용량 (백만 개)")
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    axes[0].legend(loc="upper left", bbox_to_anchor=(0, -0.1), ncol=3, frameon=False, fontsize=8.5)
    save(fig, "p2_residual_examples.png")


# ---------------------------------------------------------------- 3·4부 (학습 시작 2018)
S1 = P / "stage1_2018"


def p3_info_vs_model():
    """3-2부 그림 1: 정보(근무일수) × 모델(ARIMA, LightGBM), 검증·시험 두 기간 (2×2를 기간별로)"""
    t = pd.read_parquet(S1 / "cells_summary.parquet")
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.3), sharey=True)
    for ax, (split, title) in zip(axes, [("val", "검증 기간 (2023.01~2024.02)"), ("test", "시험 기간 (2024.03~2025.12)")]):
        tt = t[t["split"] == split]
        g = lambda a, b: tt[(tt["a"] == a) & (tt["b"] == b)].iloc[0]
        ar, lg = g("ARIMA", "ARIMAX"), g("cell_none", "cell_wd")
        vals = {"ARIMA": (ar["mean_a"], ar["mean_b"]), "LightGBM": (lg["mean_a"], lg["mean_b"])}
        x = np.arange(2); w = 0.36
        for k, (lab, col) in enumerate([("과거 사용량만", NEUTRAL), ("+ 예측할 달의 근무일수", C1)]):
            v = [vals["ARIMA"][k], vals["LightGBM"][k]]
            bars = ax.bar(x + (k - 0.5) * (w + 0.02), v, w, color=col, label=lab)
            for r, val in zip(bars, v):
                ax.text(r.get_x() + r.get_width() / 2, val + 0.015, f"{val:.3f}", ha="center", va="bottom", fontsize=9)
        for i, (a_, b_) in enumerate(vals.values()):
            ax.text(i + 0.19, b_ - 0.06, f"{b_ / a_ - 1:+.0%}", ha="center", va="top", fontsize=10.5,
                    color="white", weight="bold")
        ax.set_xticks(x); ax.set_xticklabels(["약효군마다 따로\n맞춘 ARIMA", "global model인 LightGBM\n(모든 약효군을 함께 학습)"])
        ax.axhline(1, color=INK2, lw=1, ls=":")
        ax.grid(axis="x", visible=False)
        ax.set_title(title, loc="left", fontsize=10)
    axes[0].set_ylabel("오차 (평균 RMSSE, 낮을수록 좋음)")
    axes[0].set_ylim(0, 1.3)
    axes[0].text(-0.45, 1.01, "지난달 값을 그대로 쓰는 예측 수준", fontsize=8, color=INK2, ha="left", va="bottom")
    axes[1].legend(loc="upper right", frameon=False, fontsize=9, bbox_to_anchor=(1, 1.0))
    fig.suptitle("근무일수는 ARIMA를 두 기간 모두 좋게 했고, LightGBM에는 일관되지 않았다 (약효군 107개)",
                 x=0.06, ha="left", fontsize=10.5)
    fig.tight_layout()
    save(fig, "p3_info_vs_model.png")


def p6_denominators():
    """6-2부 그림: 재현율의 분모 ①~⑤ (로지스틱 정보 전체, 보고 3개월 전 경보 목록).
    값은 stage3_recall_tiers.py 출력(recall_tiers_stdout.log, k=3)과 같다."""
    rows = [  # (라벨, 보고, 잡음, 무작위 기댓값 %)
        ("공급부족 + 공급중단\n① 유효 보고 전체", 406, 82, 7.7),
        ("공급부족\n① 유효 보고 전체", 153, 47, 7.3),
        ("② 급여목록 성분에 이어진 보고", 133, 47, 8.3),
        ("③ 새 보고", 86, 31, 9.7),
        ("④ 모델 대상", 83, 31, 10.0),
        ("⑤ 사용량 공개 성분", 27, 10, 10.0),
    ]
    fig, ax = plt.subplots(figsize=(9, 4.4))
    y = np.arange(len(rows))[::-1]
    for yi, (lab, n, k, rnd) in zip(y, rows):
        ax.barh(yi, n, color=GRID, height=0.62)
        ax.barh(yi, k, color=C1 if "공급중단" not in lab else C2, height=0.62)
        ax.text(n + 6, yi, f"{k}/{n} = {k / n:.0%}   (무작위 {rnd:.0f}%)", va="center", fontsize=9)
    ax.set_yticks(y); ax.set_yticklabels([r[0] for r in rows], fontsize=9)
    ax.set_xlim(0, 560)
    ax.set_xlabel("보고 수 (진한 부분 = 3개월 전 경보 목록에 있었던 보고)")
    ax.grid(axis="y", visible=False)
    ax.axhline(y[0] - 0.5, color=NEUTRAL, lw=0.8)
    ax.set_title("분모를 좁힐수록 재현율이 오른다: 현실 20% → 공급부족 31% → 모델 대상 37%",
                 loc="left", fontsize=10.5)
    save(fig, "p6_denominators.png")


def p4_by_horizon():
    d = pd.read_parquet(S1 / "by_h.parquet")
    S = [("ARIMAX", "ARIMAX (근무일수)", C1, "o", "-"), ("ENS", "근무일수 보정 ETS + LightGBM 반씩", C3, "D", "--"),
         ("LGBM", "LightGBM", C5, "v", "-"), ("ETS", "ETS (근무일수 없음)", C4, "^", "-")]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for j, (col, title) in enumerate([("mean", "오차 (평균 RMSSE, 낮을수록 좋음)"),
                                      ("cov80", "80% 예측구간에 실제 값이 든 비율 (80%에 가까울수록 좋음)")]):
        ax = axes[j]
        for k, name, c, mk, ls in S:
            x = d[d["model"] == k].sort_values("h")
            v = x[col] * (100 if col == "cov80" else 1)
            ax.plot(x["h"], v, color=c, marker=mk, ms=6, lw=2, ls=ls, label=name, markeredgecolor="white")
        if col == "cov80":
            ax.axhline(80, color=INK2, lw=1, ls=":")
        ax.set_xticks([1, 2, 3], ["1개월 뒤", "2개월 뒤", "3개월 뒤"])
        ax.set_title(title, loc="left", fontsize=10)
        ax.grid(axis="x", visible=False)
    axes[1].legend(loc="upper left", bbox_to_anchor=(1.02, 1), frameon=False, fontsize=8.5)
    save(fig, "p4_by_horizon.png")


def p4_bundles():
    t = pd.read_parquet(S1 / "bundles.parquet")
    order = ["호흡기·감염", "만성질환", "기타"]
    S = [("ETS", "ETS", C4), ("ARIMA", "ARIMA (근무일수 없음)", NEUTRAL), ("ARIMAX", "ARIMAX (근무일수)", C1),
         ("LGBM", "LightGBM", C5)]
    m = t.groupby("bundle")[[s[0] for s in S]].mean().reindex(order)
    n = t.groupby("bundle").size().reindex(order)
    fig, ax = plt.subplots(figsize=(9, 4))
    x = np.arange(3); w = 0.2
    for j, (k, name, c) in enumerate(S):
        bars = ax.bar(x + (j - 1.5) * (w + 0.01), m[k], w, color=c, label=name)
        for r, val in zip(bars, m[k]):
            ax.text(r.get_x() + r.get_width() / 2, val + 0.015, f"{val:.2f}", ha="center", va="bottom", fontsize=8.5)
    ax.set_xticks(x, [f"{b} ({n[b]}개)" for b in order])
    ax.set_ylabel("오차 (평균 RMSSE, 낮을수록 좋음)")
    ax.grid(axis="x", visible=False)
    ax.legend(loc="upper left", bbox_to_anchor=(1.0, 1), frameon=False, fontsize=8.5)
    ax.set_title("호흡기·감염 계열은 모든 모델이 어렵고, 근무일수도 덜 듣는다 (시험 기간)", loc="left", fontsize=10.5)
    save(fig, "p4_bundles.png")


# ---------------------------------------------------------------- 5부
RD2 = P / "stage2/report"
LV = {"group": "약효군 (73개)", "comp": "성분 (461개)", "resid": "잔차 (73개)"}


def p5_reconcile():
    t = pd.read_parquet(RD2 / "compare.parquet")
    t = t[t["table"] == "recon"]
    sc = pd.read_parquet(RD2 / "sens_clean.parquet")
    C2L = "#f9b48f"
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.8), sharey=True)
    w = 0.26
    for ax, lv in zip(axes, ["group", "comp", "resid"]):
        x = np.arange(2)
        bars = [("ARIMAX_BU", "bottom-up", C1, None),
                ("ARIMAX_MinT", "MinT(Shrink)", C2, None),
                ("clean", "MinT(Shrink), 단일 소속 약효군 28개만", C2L, "//")]
        for j, (m, lab, c, hatch) in enumerate(bars):
            xx = x + (j - 1) * (w + 0.02)
            if m == "ARIMAX_BU" and lv != "group":
                for xi in xx:
                    ax.text(xi, -0.15, "변하지\n않음", ha="center", va="top", fontsize=7.5, color=INK2)
                ax.bar(xx, [0, 0], w, color=c)
                continue
            if m == "clean":
                v = [sc[(sc["level"] == lv) & (sc["split"] == s)]["mean_chg"].iloc[0] * 100 for s in ["val", "test"]]
            else:
                v = [t[(t["level"] == lv) & (t["model"] == m) & (t["split"] == s)]["mean_chg"].iloc[0] * 100
                     for s in ["val", "test"]]
            b = ax.bar(xx, v, w, color=c, hatch=hatch, edgecolor="white" if hatch else None, lw=0,
                       label=lab if lv == "group" else None)
            for r, vv in zip(b, v):
                ax.text(r.get_x() + r.get_width() / 2, vv + (0.3 if vv >= 0 else -0.3), f"{vv:+.1f}%",
                        ha="center", va="bottom" if vv >= 0 else "top", fontsize=8)
        ax.axhline(0, color=INK2, lw=1)
        ax.set_xticks(x, ["검증 기간", "시험 기간"])
        ax.set_title(LV[lv], loc="left", fontsize=10.5)
        ax.grid(axis="x", visible=False)
    axes[0].set_ylabel("정합 전 대비 오차 변화 (%, 아래가 좋음)")
    lo, hi = axes[0].get_ylim()
    axes[0].set_ylim(min(lo, -1) * 1.2, max(hi, 1) * 1.6)
    axes[0].legend(loc="upper left", bbox_to_anchor=(0, -0.12), ncol=3, frameon=False, fontsize=9)
    save(fig, "p5_reconcile.png")


def p5_where_gain():
    g = pd.read_parquet(RD2 / "group_gain_test.parquet")
    ax_t = pd.read_parquet(RD2 / "axes_test.parquet")
    rho, pv = spearmanr(g["resid_share"], g["gain"])
    YL = (-30, 20)
    JL = {"깨끗": "단일 소속", "조건부": "다중 소속"}
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(12, 4.8), gridspec_kw={"width_ratios": [1.35, 1]})
    for (judg, c), (tr, mk) in [(j, t) for j in [("깨끗", C1), ("조건부", C2)] for t in [("없음", "o"), ("있음", "^")]]:
        s = g[(g["judg"] == judg) & (g["trans_test"] == tr)]
        ax.scatter(s["resid_share"] * 100, (s["gain"] * 100).clip(*YL), c=c, marker=mk, s=36,
                   edgecolors="white", linewidths=0.8, zorder=3, label=f"{JL[judg]}, 공개 상태 변화 {tr} ({len(s)}개)")
    for _, r in g[g["gain"] * 100 > YL[1]].iterrows():
        x = r["resid_share"] * 100
        ax.annotate(f"{int(r['cls'])}: {r['gain'] * 100:+.0f}%\n(정합 전 오차가 매우 작음)",
                    xy=(x, YL[1] - 0.3), xytext=(x + 4, YL[1] - 6.5), fontsize=7.5, color=INK2,
                    arrowprops=dict(arrowstyle="->", color=INK2, lw=0.8))
    ax.set_ylim(YL[0] - 1, YL[1] + 0.5)
    ax.axhline(0, color=INK2, lw=1)
    ax.set_xlabel("잔차 비율 (%, 2018~2021 합계)")
    ax.set_ylabel("정합 후 오차 변화 (%, 아래가 좋음)")
    ax.set_title(f"(가) 잔차 비율과는 관계없다 (순위 상관 {rho:.2f})", loc="left", fontsize=10.5)
    ax.legend(loc="upper left", bbox_to_anchor=(0, -0.13), ncol=2, frameon=False, fontsize=8.5)
    rows = [("judg", "깨끗", "단일 소속"), ("judg", "조건부", "다중 소속"),
            ("share_bin", "<20%", "잔차 비율 20% 미만"), ("share_bin", "20~50%", "잔차 비율 20~50%"),
            ("share_bin", "≥50%", "잔차 비율 50% 이상"),
            ("trans_test", "있음", "공개 상태 변화 있음"), ("trans_test", "없음", "공개 상태 변화 없음")]
    for i, (a, gname, lab) in enumerate(rows):
        r = ax_t[(ax_t["axis"] == a) & (ax_t["group"] == gname)].iloc[0]
        sig = r["hi"] < 0
        y = -i - (0.5 if i >= 2 else 0) - (0.5 if i >= 5 else 0)
        bx.plot([r["lo"], r["hi"]], [y, y], color=C2 if sig else NEUTRAL, lw=2.2, solid_capstyle="round")
        bx.plot(r["diff_med"], y, "o", color=C2 if sig else NEUTRAL, ms=7, markeredgecolor="white")
        bx.text(-0.105, y, f"{lab} ({int(r['n'])}개)", ha="right", va="center", fontsize=9)
    bx.axvline(0, color=INK2, lw=1)
    bx.set_xlim(-0.1, 0.03)
    bx.set_yticks([])
    bx.spines["left"].set_visible(False)
    bx.grid(axis="y", visible=False)
    bx.set_xlabel("약효군별 오차 차이의 중앙값과 95% 신뢰구간 (정합 후 - 정합 전)")
    bx.set_title("(나) 이득이 몰린 곳 (주황: 신뢰구간이 0을 포함하지 않음)", loc="left", fontsize=10.5)
    fig.subplots_adjust(wspace=0.55)
    save(fig, "p5_where_gain.png")


# ---------------------------------------------------------------- 6부
def p6_copy():
    for src, dst in [("stage3_fig1_models.png", "p6_models.png"), ("stage3_fig2_cumulative.png", "p6_cumulative.png")]:
        IMG.mkdir(parents=True, exist_ok=True)
        shutil.copy(ROOT / "reports/figures" / src, IMG / dst)
        print("복사", dst)


# ---------------------------------------------------------------- 도식 (1·3·5·7부)
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch


def _box(ax, x, y, w, h, title, sub="", fc="white", ec=NEUTRAL, tc=INK, fs=10.5, dy=0.09):
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0.02,rounding_size=0.06",
                                fc=fc, ec=ec, lw=1.2))
    ax.text(x, y + (dy if sub else 0), title, ha="center", va="center", fontsize=fs, weight="bold", color=tc)
    if sub:
        ax.text(x, y - (0.13 if dy == 0.09 else 0.12), sub, ha="center", va="center", fontsize=8.5, color=INK2)


def _arrow(ax, a, b, label="", color=INK2, ls="-", lx=0, ly=0.06, both=False):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle="<|-|>" if both else "-|>", mutation_scale=12, color=color,
                                 lw=1.4, ls=ls, shrinkA=2, shrinkB=2))
    if label:
        ax.text((a[0] + b[0]) / 2 + lx, (a[1] + b[1]) / 2 + ly, label, ha="center", va="bottom", fontsize=8.5,
                color=color)


def p1_data_links():
    fig, ax = plt.subplots(figsize=(9, 4.8))
    ax.set_xlim(0, 9); ax.set_ylim(0, 4.8); ax.axis("off")
    _box(ax, 1.5, 3.95, 2.5, 0.75, "성분 사용량 통계", "성분 × 월 · 주성분코드만 있음", fc="#eaf2fc", ec=C1)
    _box(ax, 7.5, 3.95, 2.5, 0.75, "약효군별 사용량", "약효군 × 월 · 약효분류번호만 있음", fc="#eaf2fc", ec=C1)
    _box(ax, 5.3, 2.35, 3.0, 0.9, "약제급여목록", "제품 × 월 · 주성분코드와 약효분류번호가\n한 줄에 함께 있음", fc="#fdeee5", ec=C2, dy=0.22)
    _box(ax, 1.5, 2.2, 2.5, 0.75, "약가마스터 (2026)", "포장·제품 단위 · 지금 있는 약만", fc="#f3f3f3", ec=NEUTRAL)
    _box(ax, 1.5, 0.5, 2.5, 0.75, "공급부족 보고", "제품 단위 · 업체가 식약처에 보고", fc="#f3f3f3", ec=NEUTRAL)
    ax.text(4.5, 4.2, "두 통계끼리는 바로 이을 수 없다", ha="center", fontsize=9, color=INK2)
    ax.plot([2.8, 6.2], [3.95, 3.95], color=NEUTRAL, lw=1.2, ls=(0, (3, 3)))
    _arrow(ax, (2.4, 3.55), (4.3, 2.82), "주성분코드 앞 4자리", color=C2, lx=0.55, ly=0.12, both=True)
    _arrow(ax, (7.3, 3.55), (6.2, 2.82), "약효분류번호 3자리", color=C2, lx=0.95, ly=-0.12, both=True)
    _arrow(ax, (1.5, 0.9), (1.5, 1.8), "", color=INK2)
    ax.text(1.65, 1.35, "① 표준코드 ·\n품목기준코드 · 제품코드", ha="left", va="center", fontsize=8.5, color=INK2)
    _arrow(ax, (1.5, 2.6), (1.5, 3.55), "주성분코드", color=INK2, lx=0.5, ly=-0.08)
    _arrow(ax, (2.8, 0.55), (5.0, 1.88), "", color=INK2, ls=(0, (3, 3)))
    ax.text(4.75, 0.75, "② 약가마스터에 없는 단종 약:\n제품코드 · 표준코드 앞 8자리", ha="left", va="center",
            fontsize=8.5, color=INK2)
    ax.set_title("성분과 약효군은 급여목록으로, 공급부족 보고는 약가마스터로 잇는다", loc="left", fontsize=10.5)
    save(fig, "p1_data_links.png")


def p3_split_timeline():
    fig, ax = plt.subplots(figsize=(9, 3.6))
    ym = lambda y, m: y + (m - 1) / 12
    ax.set_xlim(2017.8, 2026.35); ax.set_ylim(-0.6, 4.4)
    ax.set_yticks([]); ax.grid(axis="y", visible=False)
    ax.spines["left"].set_visible(False)
    rows = [(3.2, ym(2022, 12), "검증 첫 예측", C1), (2.4, ym(2023, 11), "검증 마지막 예측", C1),
            (1.4, ym(2024, 2), "시험 첫 예측", C2), (0.6, ym(2025, 9), "시험 마지막 예측", C2)]
    for y, o, lab, col in rows:
        ax.barh(y, o + 1 / 12 - 2018, left=2018, height=0.42, color=GRID, edgecolor="white")
        ax.barh(y, 3 / 12, left=o + 1 / 12, height=0.42, color=col)
        ax.text(2018.05, y, f"{lab}: 2018.01~{int(o)}.{round((o - int(o)) * 12) + 1:02d}로 학습", va="center",
                fontsize=8.5, color=INK)
        ax.text(o + 4 / 12 + 0.05, y, "다음 1~3개월 예측", va="center", fontsize=8.5, color=col)
    ax.axvspan(ym(2023, 1), ym(2024, 3), color=C1, alpha=0.07, lw=0)
    ax.axvspan(ym(2024, 3), ym(2026, 1), color=C2, alpha=0.07, lw=0)
    ax.text(ym(2024, 3) - 0.06, 3.75, "검증 대상 2023.01~2024.02\n예측 12회 · 모델 고르기", ha="right", fontsize=8.5, color=C1)
    ax.text(ym(2024, 3) + 0.06, 3.75, "시험 대상 2024.03~2025.12\n예측 20회 · 한 번만 평가", ha="left", fontsize=8.5, color=C2)
    ax.annotate("", xy=(2022, -0.35), xytext=(2018, -0.35),
                arrowprops=dict(arrowstyle="<|-|>", color=INK2, lw=1))
    ax.text(2020, -0.3, "RMSSE 분모를 재는 기간 2018~2021", ha="center", va="bottom", fontsize=8.5, color=INK2)
    ax.set_xticks(range(2018, 2027)); ax.set_xticklabels([str(y) for y in range(2018, 2027)])
    ax.set_title("예측 시점을 한 달씩 옮기며 매번 처음부터 다시 학습한다 (회색 = 학습, 색 = 예측 대상)",
                 loc="left", fontsize=10.5)
    save(fig, "p3_split_timeline.png")


def p5_hierarchy():
    fig, axs = plt.subplots(1, 2, figsize=(10, 4.2), gridspec_kw={"width_ratios": [1.15, 1]})
    ax = axs[0]; ax.set_xlim(0, 6); ax.set_ylim(0, 4); ax.axis("off")
    _box(ax, 3, 3.3, 2.6, 0.65, "약효군 공식 합계", "예: 396 당뇨병용제", fc="#eaf2fc", ec=C1)
    kids = [(0.75, "성분 A", "늘 공개"), (2.25, "성분 B", "늘 공개"), (3.75, "성분 C", "늘 공개"), (5.25, "잔차", "가려진 성분 등")]
    for x, t, sub in kids:
        hl = t == "잔차"
        _box(ax, x, 1.55, 1.3, 0.65, t, sub, fc="#fdeee5" if hl else "white", ec=C2 if hl else NEUTRAL)
        ax.plot([3, x], [2.97, 1.88], color=NEUTRAL, lw=1.1)
    ax.text(3, 0.55, "약효군 73개 · 성분 461개 · 잔차 73개 = 607개 계열\n매달 실제 값은 위 = 아래의 합", ha="center",
            fontsize=9, color=INK2)
    ax.set_title("(가) 계열의 구조", loc="left", fontsize=10.5)
    ax = axs[1]
    rows = [("약효군 예측", 1000), ("아래 계열 예측의 합", 1050)]
    for i, (lab, v) in enumerate(rows):
        y = 1 - i
        ax.annotate("", xy=(1015, y), xytext=(v, y), arrowprops=dict(arrowstyle="-|>", color=INK2, lw=1.2,
                                                                      shrinkA=6, shrinkB=6))
        ax.scatter([v], [y], s=90, color=NEUTRAL, zorder=3, label="계열마다 따로 예측" if i == 0 else None)
        ax.scatter([1015], [y], s=90, color=C1, zorder=3, label="정합 후" if i == 0 else None)
        ax.text(v, y + 0.13, f"{v:,}", ha="center", fontsize=9, color=INK2)
        ax.text(1015, y - 0.2, "1,015", ha="center", fontsize=9, color=C1)
    ax.set_yticks([1, 0]); ax.set_yticklabels([r[0] for r in rows])
    ax.set_ylim(-0.6, 1.6); ax.set_xlim(985, 1065)
    ax.grid(axis="y", visible=False); ax.set_xlabel("예측값 (가상의 숫자)")
    ax.legend(frameon=False, fontsize=8.5, loc="upper right", ncol=2)
    ax.set_title("(나) 정합: 어긋난 두 값을 하나로 고친다", loc="left", fontsize=10.5)
    fig.tight_layout()
    save(fig, "p5_hierarchy.png")


def p7_rates():
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.9), gridspec_kw={"width_ratios": [1.5, 1]}, sharey=True)
    firms = ["1", "2", "3", "4~5", "6~10", "11 이상"]
    pan = pd.read_parquet(P / "stage3/panel.parquet")                       # 3단계 사전점검 5절과 같은 기준
    pan = pan[pan["ds"].between("2022-01-01", "2025-12-01") & ~pan["ongoing"]]
    fb = pd.cut(pan["nf"], [0, 1, 2, 3, 5, 10, np.inf], labels=firms)
    fr = (pan.groupby(fb, observed=True)["y3"].mean() * 100).round(2).reindex(firms).tolist()
    ax = axs[0]
    cols = [C2 if f in ("2", "3") else (C1 if f == "1" else NEUTRAL) for f in firms]
    bars = ax.bar(firms, fr, color=cols, width=0.62)
    for r, v in zip(bars, fr):
        ax.text(r.get_x() + r.get_width() / 2, v + 0.02, f"{v:.2f}%", ha="center", fontsize=9)
    ax.set_xlabel("급여목록 업체 수"); ax.set_ylabel("새 공급부족이 생긴 성분-월 비율 (%)")
    ax.grid(axis="x", visible=False)
    ax.set_title("(가) 업체 1개가 2~3개보다 낮다 (2022~2025)", loc="left", fontsize=10.5)
    ax = axs[1]
    rt = ["먹는 약", "주사제", "바르거나\n넣는 약"]
    pt = pd.read_parquet(P / "stage3/models/pred_test.parquet", columns=["route3", "y3"])   # 시험 기간 성분-월
    rr = (pt.groupby("route3")["y3"].mean() * 100).round(2).reindex(["내복", "주사", "외용"]).tolist()
    bars = ax.bar(rt, rr, color=[C1, C2, C2], width=0.55)
    ax.text(2, 0.88, "공급부족 성분 16개\n(적어서 불안정)", ha="center", fontsize=8, color=INK2)
    for r, v in zip(bars, rr):
        ax.text(r.get_x() + r.get_width() / 2, v + 0.02, f"{v:.2f}%", ha="center", fontsize=9)
    ax.set_xlabel("성분의 주된 투여 경로"); ax.grid(axis="x", visible=False)
    ax.set_title("(나) 주사제는 먹는 약의 약 두 배 (시험 기간)", loc="left", fontsize=10.5)
    fig.tight_layout()
    save(fig, "p7_rates.png")


def p8_firm_units():
    """8부 그림: 업체 수 구간별 새 공급부족 비율, 단위 세 가지 (학습 2022.01~2023.10, 3-2단계 실행 전 점검 3)"""
    bins = ["1", "2", "3", "4~5", "6 이상"]
    pc = pd.read_csv(P / "stage3_2/precheck_3_firms.csv")                    # stage3_2_precheck.py 점검 3
    vals = {"9자리 코드 (함량·투여 경로·제형까지)": pc["9자리 코드 비율%"].tolist(),
            "성분 + 투여 경로 + 제형": pc["4자리+투여경로+제형 비율%"].tolist(),
            "성분 (6부의 단위)": pc["4자리 성분 비율%"].tolist()}
    fig, ax = plt.subplots(figsize=(9, 3.9))
    x = np.arange(len(bins)); w = 0.26
    for i, ((lab, v), c) in enumerate(zip(vals.items(), [C1, C3, NEUTRAL])):
        bars = ax.bar(x + (i - 1) * w, v, w * 0.92, color=c, label=lab)
        for r, val in zip(bars, v):
            ax.text(r.get_x() + r.get_width() / 2, val + 0.02, f"{val:.2f}", ha="center", fontsize=7.8)
    ax.set_xticks(x); ax.set_xticklabels(bins)
    ax.set_xlabel("그 단위 안의 업체 수"); ax.set_ylabel("새 공급부족 비율 (%)")
    ax.grid(axis="x", visible=False)
    ax.legend(loc="upper right", frameon=False, fontsize=8.5)
    ax.set_title("단위를 좁힐수록 '업체가 많으면 덜 위험하다'가 뚜렷해진다 (2022.01~2023.10)", loc="left", fontsize=10.5)
    save(fig, "p8_firm_units.png")


def p8_compare():
    """8부 그림: 6부 모델(성분 단위) 대 9자리 코드 모델, 같은 시험지 (2024~2025, 새 공급부족 278개).
    값은 3-2단계 point.parquet (부트스트랩 10,000번)."""
    d = pd.read_parquet(P / "stage3_2/models/point.parquet").set_index("model")
    rows = [("6부 모델\n(성분 단위, 로지스틱)", "logit_all", C2), ("9자리 코드 모델\n(로지스틱, 판단)", "c92_logit_all", C1),
            ("9자리 코드 모델\n(LightGBM, 참고)", "c92_lgbm_all", NEUTRAL)]
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.8))
    for ax, (col, lo, hi, scale, ttl, base) in zip(axs, [
            ("x_base", "prauc_lo", "prauc_hi", None, "(가) 무작위 대비 배수 (PR-AUC ÷ 기저율)", 1.0),
            ("rec10", "rec10_lo", "rec10_hi", 100, "(나) 상위 10% 경보의 재현율 (%)", 10.0)]):
        for i, (lab, m, c) in enumerate(rows):
            r = d.loc[m]
            if scale is None:
                v, l, h = r["x_base"], r["prauc_lo"] / r["base"], r["prauc_hi"] / r["base"]
            else:
                v, l, h = r[col] * 100, r[lo] * 100, r[hi] * 100
            ax.bar(i, v, color=c, width=0.58)
            ax.errorbar(i, v, yerr=[[v - l], [h - v]], color=INK2, capsize=4, lw=1)
            ax.text(i + 0.33, v, f"{v:.1f}", va="center", fontsize=9)
        ax.axhline(base, color=INK2, lw=0.8, ls="--")
        ax.text(2.45, base, "무작위", fontsize=8, color=INK2, va="bottom", ha="right")
        ax.set_xticks(range(3)); ax.set_xticklabels([r[0] for r in rows], fontsize=8.5)
        ax.grid(axis="x", visible=False)
        ax.set_title(ttl, loc="left", fontsize=10.5)
    fig.suptitle("9자리 코드로 바꿔도 6부 모델을 넘지 못했다 (선: 95% 신뢰구간)", x=0.06, ha="left", fontsize=10.5)
    fig.tight_layout()
    save(fig, "p8_compare.png")


if __name__ == "__main__":
    which = sys.argv[1:] or ["p2", "p3", "p4", "p5", "p6"]
    if "p2" in which:
        p2_mapping(); p2_hidden_vs_resid(); p2_residual_examples()
    if "p3" in which:
        p3_info_vs_model()
    if "p4" in which:
        p4_by_horizon(); p4_bundles()
    if "p5" in which:
        p5_reconcile(); p5_where_gain()
    if "p6" in which:
        p6_copy(); p6_denominators()
    if "diag" in which:
        p1_data_links(); p3_split_timeline(); p5_hierarchy(); p7_rates()
    if "p8" in which:
        p8_firm_units(); p8_compare()
