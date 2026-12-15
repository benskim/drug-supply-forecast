"""3단계 보고서 그림 1~2 (reports/figures/stage3_fig*.png)
1 모델별 시험 PR-AUC의 기저율 대비 배수(왼쪽)와 상위 10% 경보 재현율(오른쪽), 95% 신뢰구간
2 로지스틱에 정보를 하나씩 쌓을 때의 무작위 대비 배수(왼쪽)와 바로 위 모델보다 늘어난 배수(오른쪽) (사후 분석)
   그림 3(집단별)은 2026-12-05 사용자 지시로 뺌. 집단 결과는 본문 표로만 낸다
"""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import NullFormatter

ROOT = Path(__file__).resolve().parents[1]
M = ROOT / "data/processed/stage3/models"
FIG = ROOT / "reports/figures"
FIG.mkdir(parents=True, exist_ok=True)
C1, C2 = "#257de0", "#f47230"                    # 로지스틱, LightGBM (1·2단계와 같은 색)
INK, INK2, GRID, NEUTRAL = "#191919", "#666666", "#e6e6e6", "#b5b5b5"
plt.rcParams.update({"font.family": "Apple SD Gothic Neo", "axes.unicode_minus": False, "font.size": 10,
                     "axes.edgecolor": NEUTRAL, "axes.labelcolor": INK2, "xtick.color": INK2,
                     "ytick.color": INK2, "text.color": INK, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
                     "axes.axisbelow": True, "savefig.dpi": 200, "savefig.bbox": "tight"})
P = pd.read_parquet(M / "point.parquet")
S = pd.read_parquet(M / "subsets.parquet")
T = P[P["split"] == "test"].set_index("model")
MODELS = [("base", "무작위 (기저율)", NEUTRAL), ("rule", "규칙: 업체 2개 이하", NEUTRAL), ("logit_S1", "로지스틱 (시장 구조만)", NEUTRAL),
          ("logit_all", "로지스틱 (전체)", C1), ("lgbm_all", "LightGBM (전체)", C2)]


def dots(ax, vals, los, his, labels, colors, ref, fmt, mul=False):
    y = np.arange(len(vals))[::-1]
    for yi, v, lo, hi, c in zip(y, vals, los, his, colors):
        ax.plot([lo, hi], [yi, yi], color=c, lw=2, solid_capstyle="round")
        ax.plot(v, yi, "o", ms=8, color=c, mec="white", mew=2)
        ax.text(hi * 1.06 if mul else hi + 1, yi, fmt(v), ha="left", va="center", fontsize=8.5, color=INK)
    ax.axvline(ref, color=INK2, lw=1, ls="--")
    ax.set_yticks(y, labels)
    ax.grid(axis="y", visible=False)
    ax.set_ylim(-0.6, len(vals) - 0.3)


def fig1():
    fig, (a, b) = plt.subplots(1, 2, figsize=(10, 3.6), sharey=True)
    r = T.loc[[m for m, _, _ in MODELS]]
    lab, col = [l for _, l, _ in MODELS], [c for _, _, c in MODELS]
    dots(a, r["x_base"], r["prauc_lo"] / r["base"], r["prauc_hi"] / r["base"], lab, col, 1, lambda v: f"{v:.1f}배", mul=True)
    a.set_xscale("log")
    a.xaxis.set_minor_formatter(NullFormatter())
    a.set_xticks([0.5, 1, 2, 4, 8], ["0.5", "1", "2", "4", "8"])
    a.set_xlim(0.5, 14)
    a.set_xlabel("무작위 대비 배수 (로그 눈금, 점선 1배 = 무작위)")
    a.set_title("위험 순서를 얼마나 잘 매기나", loc="left", fontsize=10)
    dots(b, r["rec10"] * 100, r["rec10_lo"] * 100, r["rec10_hi"] * 100, lab, col, 10, lambda v: f"{v:.0f}건")
    b.set_xlabel("공급부족 100건 중 잡는 건수 (점선 10건 = 무작위)")
    b.set_title("위험 상위 10% 경보가 공급부족을 몇 건 잡나", loc="left", fontsize=10)
    b.set_xlim(0, 60)
    fig.suptitle("업체 수 규칙은 무작위와 같고, 정보 전체를 쓴 두 모델이 가장 낫다 (시험 2024.01~2025.12, 새 공급부족 281건, 성분 99개)", x=0.02, ha="left", fontsize=10.5)
    fig.tight_layout()
    fig.savefig(FIG / "stage3_fig1_models.png")
    plt.close(fig)


def fig2():
    steps = [("logit_S1", "① 시장 구조만"), ("logit_L2", "② ① + 가격, 과거 공급부족 이력"), ("logit_L3", "③ ② + 약효군·성분 수요"),
             ("logit_all", "④ ③ + 공개 상태, 고정 정보,\n제형·품목 구성 (= 전체)")]
    r = T.loc[[m for m, _ in steps]]
    base = T.loc["base", "prauc"]
    D = pd.read_parquet(M / "diffs.parquet")
    D = D[D["split"] == "test"].drop_duplicates(["a", "b"]).set_index(["a", "b"])
    fig, (a, b) = plt.subplots(1, 2, figsize=(10.5, 3.6), sharey=True, gridspec_kw={"width_ratios": [1.15, 1]})
    dots(a, r["x_base"], r["prauc_lo"] / base, r["prauc_hi"] / base, [l for _, l in steps], [C1] * 4,
         1, lambda v: f"{v:.1f}배", mul=True)
    a.set_xscale("log")
    a.xaxis.set_minor_formatter(NullFormatter())
    a.set_xticks([1, 2, 4, 8], ["1", "2", "4", "8"])
    a.set_xlim(0.8, 14)
    a.set_xlabel("무작위 대비 배수 (로그 눈금, 점선 1배 = 무작위)")
    a.set_title("모델 성능 (정보를 위에서부터 쌓음)", loc="left", fontsize=10)
    y = np.arange(4)[::-1]
    b.text(0.3, y[0], "비교 기준", ha="left", va="center", fontsize=8.5, color=INK2)
    for yi, ((m, _), (p, _)) in zip(y[1:], zip(steps[1:], steps[:-1])):
        d = D.loc[(m, p)]
        v, lo, hi = d["diff"] / base, d["lo"] / base, d["hi"] / base
        ok = lo > 0
        c = C1 if ok else NEUTRAL
        b.plot([lo, hi], [yi, yi], color=c, lw=2, solid_capstyle="round")
        b.plot(v, yi, "o", ms=8, color=c, mec="white", mew=2)
        b.text(hi + 0.15, yi, f"{v:+.1f}배  " + ("나아짐 (확인됨)" if ok else "구분되지 않음"), va="center",
               fontsize=8.5, color=INK, fontweight="bold" if ok else "normal")
    b.axvline(0, color=INK2, lw=1, ls="--")
    b.set_xlim(-2.5, 8.5)
    b.grid(axis="y", visible=False)
    b.set_xlabel("바로 위 모델보다 늘어난 배수 (점선 0 = 변화 없음)")
    b.set_title("정보를 더해서 늘어난 몫", loc="left", fontsize=10)
    fig.suptitle("가격과 과거 이력을 더할 때만 성능이 확실히 오른다 (③·④의 높은 배수는 ②에서 온 것)", x=0.02, ha="left", fontsize=10.5)
    fig.tight_layout()
    fig.savefig(FIG / "stage3_fig2_cumulative.png")
    plt.close(fig)


if __name__ == "__main__":
    fig1(); fig2()
    print("저장:", sorted(p.name for p in FIG.glob("stage3_fig*.png")))
