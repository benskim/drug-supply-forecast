"""0단계 보고서(템플릿 v2) 신규 수치
- 약효군별 비공개 성분 수 (project_plan 0단계 "성분 몇 개" 요구)
- 오염도 ≥10% 약효군 수의 연도 범위 (엄격·비경미)
- 성분4자리 요약통계, 입력 파일 해시
출력: data/processed/stage0_report/*.parquet, 표준출력
"""
import re
import hashlib
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
P = ROOT / "data/processed"
RD = P / "stage0_report"
RD.mkdir(exist_ok=True)
pd.set_option("display.width", 250)


def sha(f: Path) -> str:
    h = hashlib.sha256()
    with open(f, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def main():
    cd = pd.read_parquet(P / "class_diagnostics.parquet")
    # ---------------- 1. 약효군별 비공개 성분 수 (월 평균, 대표 트리 기준)
    d = cd[cd["c4_listed_avg"].notna()].copy()          # 급여목록 성분이 있는 123개
    tot_listed, tot_np, tot_m3 = d["c4_listed_avg"].sum(), d["c4_nonpub_avg"].sum(), d["c4_miss3_avg"].sum()
    print(f"== 전체: 월 평균 등재 성분 {tot_listed:.0f}, 비공개 {tot_np:.0f} ({tot_np / tot_listed:.1%}), "
          f"missing_ge3 {tot_m3:.0f} ({tot_m3 / tot_listed:.1%})")
    bins = [-0.001, 0, 0.25, 0.5, 0.75, 0.999, 1.0]
    labs = ["0%", "0~25%", "25~50%", "50~75%", "75~99.9%", "100%"]
    d["bin"] = pd.cut(d["nonpub_c4_share"], bins, labels=labs)
    off_tot = cd["off_qty"].sum()
    tb = d.groupby("bin", observed=False).agg(n=("name", "size"), listed=("c4_listed_avg", "sum"),
                                              nonpub=("c4_nonpub_avg", "sum"), off_qty=("off_qty", "sum"))
    tb["off_qty_share_%"] = 100 * tb["off_qty"] / off_tot
    print("== 비공개 성분 비율 구간별 약효군 수\n", tb.round(2).to_string())
    tb.to_parquet(RD / "nonpub_c4_bins.parquet")
    q = d[["c4_listed_avg", "c4_nonpub_avg", "nonpub_c4_share"]].quantile([0, .25, .5, .75, 1]).T
    print("== 약효군별 분위수\n", q.round(3).to_string())
    top = d.sort_values("c4_nonpub_avg", ascending=False).head(10)[
        ["name", "c4_listed_avg", "c4_nonpub_avg", "nonpub_c4_share", "nonpub_qty_share", "resid_node"]]
    print("== 비공개 성분 수 상위 10\n", top.round(3).to_string())
    top.to_parquet(RD / "nonpub_c4_top.parquet")
    ok = d[(d["nonpub_qty_share"] >= 0) & (d["nonpub_qty_share"] <= 1)]
    rho = ok["nonpub_c4_share"].corr(ok["nonpub_qty_share"], method="spearman")
    gap = (ok["nonpub_c4_share"] - ok["nonpub_qty_share"])
    print(f"== 성분 비율 대 수량 비율: Spearman {rho:.3f} (n={len(ok)}), 성분 비율이 더 높은 약효군 "
          f"{(gap > 0).mean():.1%}, 차이 중앙값 {gap.median():.3f}")
    d.to_parquet(RD / "class_nonpub_counts.parquet")

    # ---------------- 2. 오염도 ≥10% 약효군 수: 연도별
    cy = pd.read_parquet(P / "class_contamination_year.parquet")
    yr = cy.groupby("year").agg(strict_ge10=("contam_strict", lambda s: (s >= 10).sum()),
                                nonminor_ge10=("contam_nonminor", lambda s: (s >= 10).sum()),
                                n_cls=("rep_cls", "nunique"))
    cc = pd.read_parquet(P / "class_contamination.parquet")
    print("== 오염도 ≥10% 약효군 수 (연도별)\n", yr.to_string())
    print("전체 기간: 엄격", int((cc["contam_strict"] >= 10).sum()), "비경미", int((cc["contam_nonminor"] >= 10).sum()),
          "| 비경미 ≥10% 공식 수량 비중",
          round(100 * cc.loc[cc["contam_nonminor"] >= 10, "official_qty_k"].sum() * 1000 / off_tot, 2), "%")
    yr.to_parquet(RD / "contam_by_year.parquet")

    # ---------------- 3. 성분4자리 요약통계 (공개 이력이 있는 성분)
    pn = pd.read_parquet(P / "panel_c4_month.parquet", columns=["c4", "ym", "qty", "status", "nf"])
    pub = pn[pn["status"] == "public"]
    g = pub.groupby("c4")
    st = pd.DataFrame({"월 평균 수량(공개 달)": g["qty"].mean(), "공개 개월 수": g.size(),
                       "급여목록 업체 수(평균)": pn[pn["c4"].isin(g.groups)].groupby("c4")["nf"].mean()})
    qs = st.quantile([0, .25, .5, .75, 1]).T
    qs.columns = ["최소", "25%", "중앙값", "75%", "최대"]
    print(f"== 공개 이력 성분 {len(st)}개 요약통계\n", qs.round(1).to_string())
    print("96개월 내내 공개:", int((st["공개 개월 수"] == 96).sum()))
    qs.to_parquet(RD / "c4_stats.parquet")

    # ---------------- 4. 입력 파일 해시
    files = sorted(f for f in (ROOT / "data/benefit").glob("*") if not f.name.startswith(".")) + [ROOT / "data/meft_2014-2025.csv",
                                                         ROOT / "data/dim_drug_code_map_26.parquet",
                                                         ROOT / "data/dim_drug_info_26.parquet",
                                                         ROOT / "data/usage.zip"]
    # usage.zip이 없으면(압축을 풀어 둔 경우) 사용량 CSV 96개를 각각 해시한다
    if not (ROOT / "data/usage.zip").exists():
        files = files[:-1] + sorted((ROOT / "data/usage").glob("cmpn_stat_*/MEDICINE_*.csv"))
    hs = pd.DataFrame([dict(file=str(f.relative_to(ROOT)), mb=round(f.stat().st_size / 1e6, 1), sha256=sha(f))
                       for f in files if not f.is_dir()])
    n_csv = len(list((ROOT / "data/usage").glob("**/*.csv")))
    print("== 입력 해시 (usage CSV", n_csv, "개)\n", hs.to_string())
    hs.to_parquet(RD / "input_hashes.parquet", index=False)


if __name__ == "__main__":
    main()
