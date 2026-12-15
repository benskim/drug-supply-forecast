"""2단계 정합: 예측 시점마다 정합 없음 / BottomUp / MinT(shrink).

본 실험: 모든 노드 ARIMAX → 정합
대체 조합(민감도): 성분 = 성분 앙상블(근무일수 보정 ETS + LightGBM 시드 s) ÷ 2, 약효군·잔차 = ARIMAX → 정합
- MinT의 오차 공분산 W는 ARIMAX의 학습 기간 적합 오차로 추정한다(LightGBM은 학습 기간 적합 오차가
  과적합으로 작게 나와 쓰지 않는다). 대체 조합에도 같은 W를 쓴다. 보고서 한계에 적는다.
- 80% 예측구간(정규 근사): 노드별 기본 예측의 구간 폭으로 표준편차를 되돌리고(σ = (hi − lo) / 2z),
  상관은 수축 공분산 W의 상관을 써서 Σ_h = D R D, 정합 후 공분산 = S P Σ_h P' S'.
"""
import sys, json
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
import numpy as np
import pandas as pd
from stage2_common import OUT, H, Z80, SPLITS, load_nodes, shrink_cov, mint_P, bu_P

SEEDS = [0, 1, 2]


def recon(yhat, sig, S, P, R):
    """yhat, sig: (n × H) 기본 예측과 표준편차. 반환: 정합 예측, lo, hi (n × H)."""
    SP = S @ P
    yt = SP @ yhat
    lo, hi = np.empty_like(yt), np.empty_like(yt)
    for h in range(yhat.shape[1]):
        D = np.diag(sig[:, h])
        V = SP @ (D @ R @ D) @ SP.T
        sd = np.sqrt(np.clip(np.diag(V), 0, None))
        lo[:, h], hi[:, h] = yt[:, h] - Z80 * sd, yt[:, h] + Z80 * sd
    return yt, lo, hi


def wide(fc, col, ids, ds):
    return fc.pivot(index="unique_id", columns="ds", values=col).reindex(index=ids, columns=ds).values


def main():
    y, Sdf, meta = load_nodes()
    ids = list(Sdf.index)
    S = Sdf.values
    bottom = np.array([u[0] != "G" for u in ids])
    Pbu = bu_P(S, bottom)
    lg = {(sp, s): pd.read_parquet(OUT / "lgbm" / f"{sp}_s{s}.parquet") for sp in SPLITS for s in SEEDS}
    rows, info = [], []
    for split, cutoffs in SPLITS.items():
        for cutoff in cutoffs:
            fc = pd.read_parquet(OUT / "base" / f"{split}_{cutoff:%Y%m}.parquet")
            fv = pd.read_parquet(OUT / "base" / f"fitted_{split}_{cutoff:%Y%m}.parquet")
            ds = sorted(fc["ds"].unique())
            # W: ARIMAX 학습 기간 적합 오차 (모든 노드 값이 있는 달)
            E = (fv.assign(e=fv["y"] - fv["ARIMAX"]).pivot(index="ds", columns="unique_id", values="e")[ids]
                 .dropna())
            ok = True
            try:
                W, lam = shrink_cov(E.values)
                Pm = mint_P(S, W)
            except Exception as ex:                       # 설계 검증 규칙: 실패 시 기록
                ok, lam, Pm = False, np.nan, None
                print("MinT 실패", split, cutoff, ex, flush=True)
            sd = np.sqrt(np.diag(W))
            R = W / np.outer(sd, sd)
            info.append(dict(split=split, cutoff=cutoff, T=len(E), lam=lam, mint_ok=ok))

            out = fc[["unique_id", "ds", "y"]].copy()
            for c in ["SeasonalNaive", "ETS", "ETS_wd", "ARIMAX"]:
                for suf in ["", "-lo-80", "-hi-80"]:
                    out[c + suf] = fc[c + suf].values
            def put(name, yt, lo, hi):
                for arr, suf in [(yt, ""), (lo, "-lo-80"), (hi, "-hi-80")]:
                    m = pd.DataFrame(arr, index=ids, columns=ds).stack().rename(name + suf)
                    m.index.names = ["unique_id", "ds"]
                    nonlocal out
                    out = out.merge(m.reset_index(), on=["unique_id", "ds"], how="left")
            # 본 실험: ARIMAX
            yh = wide(fc, "ARIMAX", ids, ds)
            sg = (wide(fc, "ARIMAX-hi-80", ids, ds) - wide(fc, "ARIMAX-lo-80", ids, ds)) / (2 * Z80)
            put("ARIMAX_BU", *recon(yh, sg, S, Pbu, R))
            if ok:
                put("ARIMAX_MinT", *recon(yh, sg, S, Pm, R))
            # 성분 LightGBM, 성분 앙상블, 대체 조합 (시드별)
            for s in SEEDS:
                l = lg[(split, s)]
                l = l[l["cutoff"] == cutoff][["unique_id", "ds", "LGBM", "LGBM-lo-80", "LGBM-hi-80"]]
                l = l.rename(columns=lambda c: c.replace("LGBM", f"LGBM_s{s}"))
                out = out.merge(l, on=["unique_id", "ds"], how="left")
                for suf in ["", "-lo-80", "-hi-80"]:
                    out[f"ENS_s{s}{suf}"] = (out[f"ETS_wd{suf}"] + out[f"LGBM_s{s}{suf}"]) / 2
                isC = out["unique_id"].str.startswith("C_")
                for suf in ["", "-lo-80", "-hi-80"]:
                    out[f"ALT_s{s}{suf}"] = np.where(isC, out[f"ENS_s{s}{suf}"], out[f"ARIMAX{suf}"])
                ya = wide(out, f"ALT_s{s}", ids, ds)
                sa = (wide(out, f"ALT_s{s}-hi-80", ids, ds) - wide(out, f"ALT_s{s}-lo-80", ids, ds)) / (2 * Z80)
                put(f"ALT_s{s}_BU", *recon(ya, sa, S, Pbu, R))
                if ok:
                    put(f"ALT_s{s}_MinT", *recon(ya, sa, S, Pm, R))
            out["cutoff"] = cutoff
            out["split"] = split
            rows.append(out)
            print(split, f"{cutoff:%Y-%m}", "T", len(E), "λ", round(lam, 3), flush=True)
    res = pd.concat(rows, ignore_index=True)
    res.to_parquet(OUT / "recon_all.parquet", index=False)
    pd.DataFrame(info).to_parquet(OUT / "recon_info.parquet", index=False)
    # 정합 확인: 정합한 방법은 G = Σ 하위
    print("완료", res.shape)


if __name__ == "__main__":
    main()
