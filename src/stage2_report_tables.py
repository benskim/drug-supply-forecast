"""2단계 평가 표: 판정 원칙 네 지표 + 80% 적중률, 가설 H1~H4, 분석 축 3개, 예측 거리, 민감도 2개.

판정 원칙: 평균 RMSSE(주), 짝지은 차이 중앙값과 95% CI(핵심 보조), 승률(일관성), 중앙값 RMSSE(분포).
동률 규칙: 짝지은 차이 CI가 0을 포함하면 "비슷하다".
신뢰구간: 약효군·잔차 수준은 노드 단위, 성분 수준은 약효군 단위 군집 부트스트랩(10,000회).
LightGBM 계열은 노드별 RMSSE를 시드 3회 평균한 값으로 비교한다.
"""
import sys, json
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from stage2_common import OUT, load_nodes, scales, add_h, node_metrics, paired_boot

SEEDS = [0, 1, 2]
RD = OUT / "report"
RD.mkdir(exist_ok=True)
LOG = []


def say(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True)
    LOG.append(s)


def per_node(res, sc, models):
    """split별 노드 RMSSE·적중률. 시드 모델(…_s{k}…)은 시드 평균 열도 만든다."""
    out = {}
    for split, d in res.groupby("split"):
        cols = {}
        for m in models:
            if m not in d:
                continue
            nm = node_metrics(d, m, sc)
            cols[(m, "rmsse")] = nm["rmsse"]
            if "cov80" in nm:
                cols[(m, "cov80")] = nm["cov80"]
        t = pd.DataFrame(cols)
        # 시드 평균
        for base in {m.replace("_s0", "_sX") for m in models if "_s0" in m}:
            for k in ["rmsse", "cov80"]:
                cs = [(base.replace("_sX", f"_s{s}"), k) for s in SEEDS]
                if all(c in t for c in cs):
                    t[(base.replace("_sX", ""), k)] = t[cs].mean(1)
        out[split] = t
    return out


def compare(t, meta, a, b, level):
    """a 대 b(기준). 차이 = a − b, 음수면 a가 낫다."""
    mm = meta.set_index("unique_id")
    ids = mm.index[mm["level"] == level]
    ra, rb = t[(a, "rmsse")].reindex(ids), t[(b, "rmsse")].reindex(ids)
    cl = mm["cls"].reindex(ids) if level == "comp" else None
    bt = paired_boot(ra, rb, cluster=cl)
    tie = bt["med_lo"] <= 0 <= bt["med_hi"]
    return dict(level=level, model=a, ref=b, n=bt["n"], mean_a=ra.mean(), mean_b=rb.mean(),
                mean_chg=ra.mean() / rb.mean() - 1, median_a=ra.median(), median_b=rb.median(),
                diff_med=bt["median"], med_lo=bt["med_lo"], med_hi=bt["med_hi"],
                diff_mean=bt["mean"], mean_lo=bt["mean_lo"], mean_hi=bt["mean_hi"],
                win_a=float((ra < rb).mean()), tie=tie)


def main():
    y, S, meta = load_nodes()
    sc = scales(y)
    res = pd.read_parquet(OUT / "recon_all.parquet")
    res = add_h(res)
    base = ["SeasonalNaive", "ETS", "ETS_wd", "ARIMAX", "ARIMAX_BU", "ARIMAX_MinT"]
    seeded = [f"{m}_s{s}" for m in ["LGBM", "ENS", "ALT", "ALT", "ALT"] for s in SEEDS]
    seeded = [f"LGBM_s{s}" for s in SEEDS] + [f"ENS_s{s}" for s in SEEDS] + \
             [f"ALT_s{s}{x}" for s in SEEDS for x in ["", "_BU", "_MinT"]]
    pn = per_node(res, sc, base + seeded)
    for split, t in pn.items():
        t.to_parquet(RD / f"node_metrics_{split}.parquet")

    mm = meta.set_index("unique_id")
    rows = []
    # --- 결과 1: 정합 (기준 = ARIMAX 정합 없음)
    for split, t in pn.items():
        for level in ["group", "comp", "resid"]:
            for m in ["ARIMAX_BU", "ARIMAX_MinT"]:
                r = compare(t, meta, m, "ARIMAX", level)
                ids = mm.index[mm["level"] == level]
                r.update(split=split, table="recon", cov_a=t[(m, "cov80")].reindex(ids).mean(),
                         cov_b=t[("ARIMAX", "cov80")].reindex(ids).mean())
                rows.append(r)
    # --- 결과 2: 성분 모델 비교 (기준 = ARIMAX)
    for split, t in pn.items():
        ids = mm.index[mm["level"] == "comp"]
        for m in ["SeasonalNaive", "ETS", "ETS_wd", "LGBM", "ENS"]:
            r = compare(t, meta, m, "ARIMAX", "comp")
            r.update(split=split, table="comp_models", cov_a=t[(m, "cov80")].reindex(ids).mean(),
                     cov_b=t[("ARIMAX", "cov80")].reindex(ids).mean())
            if m in ["LGBM", "ENS"]:
                v = [t[(f"{m}_s{s}", "rmsse")].reindex(ids).mean() for s in SEEDS]
                r.update(seed_min=min(v), seed_max=max(v))
            rows.append(r)
    # --- 민감도 2: 대체 조합 (기준 = 대체 조합 정합 없음, 그리고 본 실험 ARIMAX_MinT와 비교)
    for split, t in pn.items():
        for level in ["group", "comp", "resid"]:
            for m in ["ALT_BU", "ALT_MinT"]:
                r = compare(t, meta, m, "ALT", level)
                r.update(split=split, table="alt_recon")
                rows.append(r)
            r = compare(t, meta, "ALT_MinT", "ARIMAX_MinT", level)
            r.update(split=split, table="alt_vs_main")
            rows.append(r)
    tab = pd.DataFrame(rows)
    tab.to_parquet(RD / "compare.parquet", index=False)

    # --- 검증 규칙: mint_shrink가 BottomUp보다 뚜렷하게 나쁜가 (약효군, 검증)
    tv = pn["val"]
    r = compare(tv, meta, "ARIMAX_MinT", "ARIMAX_BU", "group")
    bad = (r["mean_chg"] >= 0.01) and (r["med_lo"] > 0)
    info = pd.read_parquet(OUT / "recon_info.parquet")
    say("검증 규칙: MinT 대 BU (약효군, 검증) 평균 변화", f"{r['mean_chg']:+.2%}",
        "차이 중앙값", f"{r['diff_med']:+.4f} [{r['med_lo']:+.4f}, {r['med_hi']:+.4f}]",
        "| 계산 실패", int((~info['mint_ok']).sum()), "| → MinT(ols) 추가 필요:", bad or (~info["mint_ok"]).any())
    say("수축 강도 λ: 검증", info.loc[info.split == "val", "lam"].describe()[["min", "50%", "max"]].round(3).to_dict(),
        "시험", info.loc[info.split == "test", "lam"].describe()[["min", "50%", "max"]].round(3).to_dict(),
        "| 공분산 추정 개월 수", info["T"].min(), "~", info["T"].max())

    # --- H3와 분석 축 (시험, 약효군, MinT 대 정합 없음)
    tt = pn["test"]
    g = mm[mm["level"] == "group"].copy()
    g["base"] = tt[("ARIMAX", "rmsse")].reindex(g.index)
    g["mint"] = tt[("ARIMAX_MinT", "rmsse")].reindex(g.index)
    g["bu"] = tt[("ARIMAX_BU", "rmsse")].reindex(g.index)
    g["gain"] = g["mint"] / g["base"] - 1
    g.to_parquet(RD / "group_gain_test.parquet")
    rho, pv = spearmanr(g["resid_share"], g["gain"])
    say(f"H3: Spearman ρ(잔차 비율, 이득률) = {rho:.3f}, p = {pv:.4f}, n = {len(g)}")
    ax = []
    for col, order in [("judg", ["깨끗", "조건부"]), ("share_bin", ["<20%", "20~50%", "≥50%"]),
                       ("trans_test", ["있음", "없음"])]:
        for k in order:
            s = g[g[col] == k]
            bt = paired_boot(s["mint"], s["base"])
            ax.append(dict(axis=col, group=k, n=len(s), base=s["base"].mean(), mint=s["mint"].mean(),
                           gain_mean=s["gain"].mean(), diff_med=bt["median"], lo=bt["med_lo"], hi=bt["med_hi"],
                           win=float((s["mint"] < s["base"]).mean())))
    ax = pd.DataFrame(ax)
    ax.to_parquet(RD / "axes_test.parquet", index=False)
    say(ax.round(4).to_string())

    # --- 예측 거리별 (그림 3)
    hz = []
    for split, d in res.groupby("split"):
        d = d.join(mm["level"], on="unique_id")
        for h, dh in d.groupby("h"):
            for m in ["ARIMAX", "ARIMAX_BU", "ARIMAX_MinT", "ETS", "LGBM_s0", "LGBM_s1", "LGBM_s2",
                      "ENS_s0", "ENS_s1", "ENS_s2"]:
                nm = node_metrics(dh, m, sc).join(mm["level"])
                for lv, x in nm.groupby("level"):
                    hz.append(dict(split=split, h=h, model=m, level=lv, rmsse=x["rmsse"].mean(),
                                   cov80=x["cov80"].mean() if "cov80" in x else np.nan))
    hz = pd.DataFrame(hz)
    for m in ["LGBM", "ENS"]:
        k = hz[hz["model"].str.startswith(m + "_s")].groupby(["split", "h", "level"])[["rmsse", "cov80"]].mean()
        hz = pd.concat([hz, k.reset_index().assign(model=m)])
    hz.to_parquet(RD / "by_h.parquet", index=False)

    # --- 민감도 1: 깨끗 28개만
    clean = mm.index[mm["judg"] == "깨끗"]
    sens = []
    for split, t in pn.items():
        for level in ["group", "comp", "resid"]:
            ids = [i for i in clean if mm.loc[i, "level"] == level]
            tc = t.reindex(ids)
            r = compare(tc, meta[meta["unique_id"].isin(ids)], "ARIMAX_MinT", "ARIMAX", level)
            r.update(split=split, sens="clean28")
            sens.append(r)
    pd.DataFrame(sens).to_parquet(RD / "sens_clean.parquet", index=False)

    # --- 성분 앙상블 오차 상관 (시험, 시드 0): 근무일수 보정 ETS 대 LightGBM
    d = res[(res["split"] == "test") & res["unique_id"].str.startswith("C_")]
    ec = d.assign(e1=d["y"] - d["ETS_wd"], e2=d["y"] - d["LGBM_s0"]).groupby("unique_id")[["e1", "e2"]].corr()
    ec = ec.xs("e1", level=1)["e2"]
    say("성분 오차 상관(근무일수 보정 ETS × LightGBM, 시험, 시드 0): 중앙값", round(ec.median(), 3),
        "사분위", ec.quantile([.25, .75]).round(3).tolist(), "| <0.5 비율", round((ec < 0.5).mean(), 3))

    pd.set_option("display.width", 250)
    say(tab.round(4).to_string())
    say(pd.DataFrame(sens).round(4).to_string())
    (RD / "tables_stdout.log").write_text("\n".join(LOG))


if __name__ == "__main__":
    main()
