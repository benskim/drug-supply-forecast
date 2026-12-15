"""R5-3: 수정 라벨로 3-1단계 다시 채점 (docs/revision_design.md 3.2절)

라벨 수정 (data/processed/stage3_2/label_audit_string.csv, docs/stage3_2_design.md 3.3절):
  - 2024000098 사메주: 급여목록 밖 → 연결 끊음 (3-1단계는 3796에 이음)
  - 2022000144 싸이록사신점이현탁액: 성분 5422 → 5420
  - 2026000041 훈기존, 2026000043 코티소루: 급여목록 밖 → 연결 끊음 (3-1단계 라벨 기간 밖이라 영향 없음)
변수·설정·분할은 3-1단계 그대로. 과거 이력 변수(S8)와 진행 중 표시도 수정 사건으로 다시 계산된다.

방법: 3-1단계 파일은 건드리지 않고 data/processed/revision/r5/stage3/ 에 같은 구조를 만든다
(products_month, arimax_h1 은 링크), stage3_features·stage3_models 의 출력 경로만 바꿔 그대로 실행한다.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
import numpy as np
import pandas as pd
import stage3_data as D
import stage3_labels as L

ROOT = Path(__file__).resolve().parents[1]
S3 = ROOT / "data/processed/stage3"
OUT = ROOT / "data/processed/revision/r5/stage3"
(OUT / "models").mkdir(parents=True, exist_ok=True)
FIX = {"2024000098": [], "2026000041": [], "2026000043": [], "2022000144": ["5420"]}


def events_fixed():
    d = pd.read_parquet(ROOT / "data/shortage/supply_lack.parquet").drop_duplicates().reset_index(drop=True)
    d["rm"] = L.date(d["REPORT_DATE"]).dt.to_period("M").dt.to_timestamp()
    d = d[~d["REPORT_PGS_CODE"].isin(L.DROP_STATUS) & d["rm"].notna()]
    d["c4"] = [L.link(i, e, n)[0] for i, e, n in zip(d["ITEM_SEQ"], d["EDI_CODE"], d["ITEM_NAME"])]
    seq = d["SHORT_SUPPLY_REPORT_SEQ"].astype(str)
    for k, v in FIX.items():
        hit = seq == k
        assert hit.sum() >= 1, k
        print(k, "원래", d.loc[hit, "c4"].tolist(), "→", v)
        d.loc[hit, "c4"] = pd.Series([list(v)] * int(hit.sum()), index=d.index[hit])
    e = d.explode("c4").dropna(subset=["c4"])[["c4", "rm"]].drop_duplicates().sort_values(["c4", "rm"])
    gap = D.mi(e["rm"]) - D.mi(e.groupby("c4")["rm"].shift())
    e["new"] = gap.isna() | (gap > D.NEW_GAP)
    return e.reset_index(drop=True)


def main():
    for f in ["products_month.parquet", "arimax_h1.parquet"]:
        p = OUT / f
        if not p.exists():
            p.symlink_to(S3 / f)
    ev = events_fixed()
    old = pd.read_parquet(S3 / "events.parquet")
    print("사건(성분-월)", len(old), "→", len(ev), "| 새 사건", int(old["new"].sum()), "→", int(ev["new"].sum()))
    ev.to_parquet(OUT / "events.parquet", index=False)
    u = pd.read_parquet(S3 / "panel.parquet")
    keys, t = u["c4"].values, D.mi(u["ds"]).values
    new = ev[ev["new"]]
    before = u[["y3", "y6", "ongoing"]].copy()
    u["y3"] = D.window_any(keys, t, new, 1, 3)
    u["y6"] = D.window_any(keys, t, new, 1, 6)
    u["ongoing"] = D.window_any(keys, t, ev, -(D.ONGOING - 1), 0)
    ch = u[(before["y3"] != u["y3"]) | (before["ongoing"] != u["ongoing"])]
    print("라벨·진행 중이 바뀐 성분-월:\n", ch[["c4", "ds", "y3", "ongoing"]].assign(
        y3_old=before.loc[ch.index, "y3"], ongoing_old=before.loc[ch.index, "ongoing"]).to_string())
    u.to_parquet(OUT / "panel.parquet", index=False)

    import stage3_features as F
    F.OUT = OUT
    F.main()
    import stage3_models as M
    M.OUT = OUT / "models"
    M.main()


if __name__ == "__main__":
    main()
