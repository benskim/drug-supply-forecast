"""계층 커버리지 점검: 약효군 → ATC3 → ATC4 → 성분(일반명코드) 단계마다 남는 비율 (docs/data_quality.md 2.5).

D3 상병별 사용량 API(msupUserInfoService1.2)는 코드 없이 요청하면 0건이라 한 달 전체를 받을 수 없다.
그래서 계층이 깔끔한 약효군 하나(234 제산제: 성분 9개가 모두 ATC3 A02A에 속하고, A02A에는 다른 약효군 성분이 없음)를
골라 한 달(2025.01)의 모든 단계 코드를 받아 비교한다. 2025.01은 D1·D2와도 대조할 수 있다.

    .venv/bin/python src/data_quality_hierarchy.py --collect   # 수집 + 집계
    .venv/bin/python src/data_quality_hierarchy.py             # 집계만 (받은 파일 사용)
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data/raw_api/hierarchy_234"
OUT = ROOT / "data/processed/data_quality"
YM = "202501"
CLS = "234"
CODES = {  # 단계 → 코드. 성분 코드는 2025년 급여목록(map_c9_class)에서 약효군 234인 일반명코드, ATC는 약가마스터 표준코드
    "meft": [CLS],
    "atc3": ["A02A"],
    "atc4": ["A02AA", "A02AB", "A02AC", "A02AD"],
    "cmpn": ["187402ATB", "187501ATB", "105902ATB", "121801ATB",
             "105201ASS", "105203ATB", "105230ASS", "187201ASS", "187203ATB"],
}
LEVEL = {"meft": "약효군 234", "atc3": "ATC3 A02A", "atc4": "ATC4 4개 합", "cmpn": "성분 9개 합"}
INSUP = {"4": "건강보험", "5": "의료급여", "7": "보훈"}
C4 = sorted({c[:4] for c in CODES["cmpn"]})


def collect() -> None:
    RAW.mkdir(parents=True, exist_ok=True)
    for ep, codes in CODES.items():
        subprocess.run([sys.executable, "-m", "api.hira_msup", ep, *codes, "--start", YM, "--end", YM,
                        "--out", str(RAW), "--workers", "1" if len(codes) == 1 else "4"], cwd=ROOT, check=True)


def load(ep: str) -> pd.DataFrame:
    key = {"meft": "meftDivNo", "atc3": "atcStep3Cd", "atc4": "atcStep4Cd", "cmpn": "gnlNmCd"}[ep]
    rows = []
    for code in CODES[ep]:
        f = RAW / f"{ep}_{code}_{YM}_0_01.parquet"
        d = pd.read_parquet(f)  # 없으면 오류: --collect로 먼저 받는다
        if d.empty:
            rows.append(dict(level=LEVEL[ep], code=code, insup="전체", qty=0.0, amt=0.0, n_rows=0))
            continue
        d["qty"] = pd.to_numeric(d["totUseQty"])
        d["amt"] = pd.to_numeric(d["msupUseAmt"])
        g = d.groupby(d["insupTpCd"].astype(str).map(INSUP))[["qty", "amt"]].sum()
        g.loc["전체"] = g.sum()
        for ins, r in g.iterrows():
            rows.append(dict(level=LEVEL[ep], code=code, insup=ins, qty=r.qty, amt=r.amt,
                             n_rows=len(d) if ins == "전체" else int((d["insupTpCd"].astype(str).map(INSUP) == ins).sum())))
        assert (d[key].astype(str) == code).all()
    return pd.DataFrame(rows)


def main() -> None:
    if "--collect" in sys.argv:
        collect()
    by_code = pd.concat([load(ep) for ep in CODES])
    by_code.to_csv(OUT / "hierarchy_234_by_code.csv", index=False, encoding="utf-8-sig")

    lv = by_code.groupby(["level", "insup"], sort=False)[["qty", "amt"]].sum().reset_index()
    out = []
    for m in ("qty", "amt"):
        p = lv.pivot(index="level", columns="insup", values=m).reindex(list(LEVEL.values())).fillna(0)
        for ins in ["건강보험", "의료급여", "보훈", "전체"]:
            s = p[ins]
            for i, name in enumerate(s.index):
                out.append(dict(measure=m, insup=ins, level=name, total=s.iloc[i],
                                vs_class=s.iloc[i] / s.iloc[0],
                                vs_parent=s.iloc[i] / s.iloc[i - 1] if i else 1.0))
    res = pd.DataFrame(out)
    res.to_csv(OUT / "hierarchy_234.csv", index=False, encoding="utf-8-sig")

    # 공식 합계 대조: D2 약효군 엑셀, D1 성분 사용량(건강보험)
    m = pd.read_csv(ROOT / "data/meft_2014-2025.csv", dtype={"약효분류코드": str})
    d2 = m[(m["약효분류코드"] == CLS) & (m["진료년월"] == f"{YM[:4]}-{YM[4:]}")].iloc[0]
    u = pd.read_parquet(ROOT / "data/processed/usage_c4_month.parquet")
    u = u[(u.ym.astype(str) == YM) & u.c4.isin(C4)].set_index("c4")[["qty", "amt"]]
    api_c4 = (by_code[(by_code.level == LEVEL["cmpn"]) & (by_code.insup == "건강보험")]
              .assign(c4=lambda x: x.code.str[:4]).groupby("c4")[["qty", "amt"]].sum())
    api_cls = lv[(lv.level == LEVEL["meft"]) & (lv.insup == "전체")].iloc[0]
    off = pd.DataFrame([
        dict(check="API 약효군 합 ÷ D2", qty=api_cls.qty / (d2["수량_천개"] * 1e3), amt=api_cls.amt / (d2["사용금액_백만원"] * 1e6)),
        dict(check="D1 성분 합 ÷ D2", qty=u.qty.sum() / (d2["수량_천개"] * 1e3), amt=u.amt.sum() / (d2["사용금액_백만원"] * 1e6)),
        *[dict(check=f"API 성분(건강보험) ÷ D1, {c}", qty=api_c4.qty.get(c, 0) / u.qty[c], amt=api_c4.amt.get(c, 0) / u.amt[c])
          for c in u.index],
    ])
    off.to_csv(OUT / "hierarchy_234_vs_official.csv", index=False, encoding="utf-8-sig")

    pd.set_option("display.width", 200)
    print(res.pivot_table(index=["measure", "level"], columns="insup", values="vs_class", sort=False).round(4))
    print(by_code[by_code.insup == "전체"][["level", "code", "n_rows", "qty", "amt"]].to_string(index=False))
    print(off.round(3).to_string(index=False))
    print("D1에 없는 성분4자리(비공개):", sorted(set(C4) - set(u.index)))


if __name__ == "__main__":
    main()
