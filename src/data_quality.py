"""수급예측 전 데이터 품질 점검 (docs/data_quality.md의 수치를 만드는 스크립트).

원본 파일을 직접 읽어 점검하고, 결과 표를 data/processed/data_quality/에 저장한다.
급여목록 월별 표는 3단계 캐시(data/processed/stage3/products_month.parquet, src/stage3_data.py가 원본에서 만듦)를 쓰고,
원본 엑셀은 열 이름만 읽는다.

    .venv/bin/python src/data_quality.py          # 전부
    .venv/bin/python src/data_quality.py usage    # 하나만 (usage, meft, recon, disease, benefit, shortage, mfds, dim)
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data/processed/data_quality"
OUT.mkdir(parents=True, exist_ok=True)
START, END = "2018-01", "2025-12"
RESULTS: list[dict] = []


def kglob(folder: Path, pattern: str) -> list[Path]:
    """한글 파일 이름 glob. macOS는 이름을 NFD로 저장하므로 NFC로 맞춰 비교한다."""
    import fnmatch
    import unicodedata
    pat = unicodedata.normalize("NFC", pattern)
    return sorted(f for f in folder.iterdir() if fnmatch.fnmatch(unicodedata.normalize("NFC", f.name), pat))


def rec(data: str, check: str, value, rule: str = "", ok: bool | None = None, note: str = ""):
    """점검 결과 한 줄. ok=None은 판정 없이 기록만."""
    RESULTS.append({"data": data, "check": check, "value": value, "rule": rule,
                    "ok": "" if ok is None else ("통과" if ok else "주의"), "note": note})
    flag = "" if ok is None else ("  [통과]" if ok else "  [주의]")
    print(f"  {check}: {value}{flag} {note}", flush=True)


def save(df: pd.DataFrame, name: str):
    df.to_csv(OUT / f"{name}.csv", index=False, encoding="utf-8-sig")


def months(a=START, b=END):
    return [p.strftime("%Y%m") for p in pd.period_range(a, b, freq="M")]


# ------------------------------------------------------------------ 수요 1: 성분 사용량 (건보공단)
def usage():
    print("\n[성분 사용량 통계] data/usage/cmpn_stat_*/MEDICINE_*.csv")
    files = sorted((ROOT / "data/usage").glob("cmpn_stat_*/MEDICINE_*.csv"))
    fm = [re.search(r"MEDICINE_(\d{6})", f.name).group(1) for f in files]
    rec("usage", "파일 수", len(files), "96 (2018.01~2025.12 월 1개씩)", len(files) == 96)
    rec("usage", "빠진 달", ",".join(sorted(set(months()) - set(fm))) or "없음", "없음",
        set(months()) <= set(fm))
    # 열 구성 비교
    con = duckdb.connect()
    heads = {f.name: tuple(open(f, encoding="utf-8-sig", errors="replace").readline().strip().split(",")) for f in files}
    kinds = pd.Series(heads).value_counts()
    rec("usage", "열 구성 종류", len(kinds), "1", len(kinds) == 1, "열: " + ",".join(kinds.index[0]))
    # 공개 시점(폴더 이름 괄호 안 날짜)
    pub = sorted({re.search(r"\((.+?)\)", f.parent.name).group(1) for f in files})
    rec("usage", "내려받은 판(폴더 날짜)", " / ".join(pub), note="연도별로 판이 다름")

    lst = [str(f) for f in files]
    src = f"read_csv({lst!r}, union_by_name=true, filename=true, types={{'WK_COMPN_4':'VARCHAR','STD_YYYYMM':'VARCHAR'}})"
    con.execute(f"CREATE TABLE u AS SELECT * FROM {src}")
    n = con.execute("select count(*) from u").fetchone()[0]
    rec("usage", "전체 행 수", f"{n:,}")
    # 파일 이름과 기준월 일치
    bad = con.execute(r"""select count(*) from u where STD_YYYYMM <> regexp_extract(filename, 'MEDICINE_(\d{6})', 1)""").fetchone()[0]
    rec("usage", "파일 이름과 STD_YYYYMM 불일치 행", bad, "0", bad == 0)
    # 결측
    cols = ["STD_YYYYMM", "WK_COMPN_4", "AGE_G", "SEX_TYPE", "SIDO", "YOYANG_CLSFC_CD_ADJ", "OUT_IN_HOS",
            "PRSCRPTN_TNDN_CNT", "PRSCRPTN_AMT", "PATIENT_CNT", "PRSCRPTN_TOT_USE"]
    nulls = con.execute("select " + ",".join(f"sum(case when {c} is null then 1 else 0 end) as {c}" for c in cols) + " from u").df().T
    nulls.columns = ["null_rows"]
    save(nulls.reset_index(names="column"), "usage_nulls")
    rec("usage", "빈 값이 있는 열", ", ".join(f"{k}={int(v)}" for k, v in nulls["null_rows"].items() if v) or "없음", "없음",
        int(nulls["null_rows"].sum()) == 0)
    # 음수·0
    neg = con.execute("""select sum(case when PRSCRPTN_TOT_USE<0 then 1 else 0 end), sum(case when PRSCRPTN_AMT<0 then 1 else 0 end),
                     sum(case when PATIENT_CNT<0 then 1 else 0 end), sum(case when PRSCRPTN_TOT_USE=0 then 1 else 0 end),
                     sum(case when PATIENT_CNT>PRSCRPTN_TNDN_CNT then 1 else 0 end) from u""").fetchone()
    rec("usage", "음수 행 (수량/금액/환자)", f"{neg[0]}/{neg[1]}/{neg[2]}", "0", sum(neg[:3]) == 0)
    rec("usage", "수량 0 행", neg[3], note="반올림·반품 정정 가능성")
    rec("usage", "환자 수 > 처방 건수 행", neg[4], "0", neg[4] == 0)
    # 성분 코드 형식
    fmt = con.execute("""select sum(case when regexp_full_match(lpad(WK_COMPN_4,4,'0'), '[0-9]{4}') then 0 else 1 end),
                     sum(case when length(WK_COMPN_4)<4 then 1 else 0 end) from u""").fetchone()
    rec("usage", "성분 코드가 숫자 4자리가 아닌 행", fmt[0], "0", fmt[0] == 0)
    rec("usage", "앞자리 0이 빠져 4자리 미만인 행", f"{fmt[1]:,}", note="lpad로 4자리 복원 필요")
    # 키 중복
    key = "STD_YYYYMM, lpad(WK_COMPN_4,4,'0'), AGE_G, SEX_TYPE, SIDO, YOYANG_CLSFC_CD_ADJ, OUT_IN_HOS"
    dup = con.execute(f"select count(*) from (select {key}, count(*) c from u group by all having c>1)").fetchone()[0]
    rec("usage", "키 중복 (월·성분·연령·성별·시도·종별·외래입원)", dup, "0", dup == 0)
    # 범주값
    cats = {c: con.execute(f"select {c} v, count(*) n from u group by 1 order by 1").df() for c in
            ["AGE_G", "SEX_TYPE", "SIDO", "YOYANG_CLSFC_CD_ADJ", "OUT_IN_HOS"]}
    for c, d in cats.items():
        rec("usage", f"{c} 값", " ".join(map(str, d["v"].tolist())))
    # 월별 합계와 급변
    m = con.execute("""select STD_YYYYMM ym, count(*) n_rows, count(distinct lpad(WK_COMPN_4,4,'0')) n_c4,
                   sum(PRSCRPTN_TOT_USE) qty, sum(PRSCRPTN_AMT) amt, sum(PRSCRPTN_TNDN_CNT) cnt
                   from u group by 1 order by 1""").df()
    m["qty_mom"] = np.log(m["qty"]).diff()
    m["qty_yoy"] = np.log(m["qty"]).diff(12)
    m["amt_per_qty"] = m["amt"] / m["qty"]
    save(m, "usage_month")
    rec("usage", "월별 공개 성분 수 (최소~최대)", f"{m.n_c4.min()}~{m.n_c4.max()}")
    big = m.loc[m["qty_yoy"].abs() > np.log(1.3), "ym"].tolist()
    rec("usage", "총수량 전년 같은 달 대비 ±30% 넘는 달", ", ".join(big) or "없음", "없음", not big)
    big_m = m.loc[m["qty_mom"].abs() > np.log(1.25), "ym"].tolist()
    rec("usage", "총수량 전월 대비 ±25% 넘는 달", ", ".join(big_m) or "없음", note="2월(일수)·설 연휴 효과 가능")
    # 연도 경계(판이 바뀌는 곳)의 단가 수준
    y = m.assign(y=m.ym.str[:4]).groupby("y")[["qty", "amt", "cnt"]].sum()
    y["amt_per_qty"] = y.amt / y.qty
    y["qty_yoy"] = y.qty.pct_change()
    save(y.reset_index(), "usage_year")
    rec("usage", "연도별 총수량 증감률", " ".join(f"{i}:{v:+.1%}" for i, v in y.qty_yoy.dropna().items()))
    # 성분별 공개 달 수
    c = con.execute("select lpad(WK_COMPN_4,4,'0') c4, count(distinct STD_YYYYMM) n_m from u group by 1").df()
    rec("usage", "한 번이라도 나온 성분 / 96개월 모두 나온 성분", f"{len(c)} / {(c.n_m == 96).sum()}")
    # 급여목록에 없는 성분
    pm = ROOT / "data/processed/stage3/products_month.parquet"
    if pm.exists():
        b = set(pd.read_parquet(pm, columns=["c4"])["c4"].unique())
        miss = sorted(set(c.c4) - b)
        rec("usage", "급여목록(2018~2025)에 없는 성분", len(miss), "0", not miss, " ".join(miss[:10]))
    con.close()


# ------------------------------------------------------------------ 수요 2: 약효군 공식 합계 (심평원 엑셀)
def meft():
    print("\n[약효분류군별 사용량] data/meft_2014-2025.csv")
    d = pd.read_csv(ROOT / "data/meft_2014-2025.csv", dtype={"약효분류코드": str})
    rec("meft", "행 / 약효군 수", f"{len(d):,} / {d['약효분류코드'].nunique()}")
    rec("meft", "기간", f"{d['진료년월'].min()} ~ {d['진료년월'].max()}")
    dup = int(d.duplicated(["약효분류코드", "진료년월"]).sum())
    rec("meft", "키 중복 (약효군·월)", dup, "0", dup == 0)
    nn = d[["수량_천개", "사용금액_백만원"]].isna().sum()
    rec("meft", "빈 값 (수량/금액)", f"{nn.iloc[0]}/{nn.iloc[1]}", note="공개 안 된 칸")
    neg = int((d[["수량_천개", "사용금액_백만원"]] < 0).any(axis=1).sum())
    rec("meft", "음수 행", neg, "0", neg == 0)
    zero = int((d["수량_천개"] == 0).sum())
    rec("meft", "수량 0 행", zero)
    nm = d.groupby("약효분류코드")["약효분류명"].nunique()
    rec("meft", "이름이 둘 이상인 약효군", int((nm > 1).sum()), "0", int((nm > 1).sum()) == 0,
        " ".join(nm[nm > 1].index[:10]))
    fmt = int((~d["약효분류코드"].str.fullmatch(r"\d{3}")).sum())
    rec("meft", "코드가 숫자 3자리가 아닌 행", fmt, "0", fmt == 0)
    # 약효군별 달 수
    allm = pd.period_range(d["진료년월"].min(), d["진료년월"].max(), freq="M").strftime("%Y-%m")
    per = d.groupby("약효분류코드")["진료년월"].agg(["min", "max", "nunique"])
    per["full"] = per["nunique"] == len(allm)
    save(per.reset_index(), "meft_codes")
    rec("meft", "전 기간(144개월) 모두 있는 약효군", f"{per['full'].sum()} / {len(per)}")
    p18 = d[d["진료년월"] >= "2018-01"].groupby("약효분류코드")["진료년월"].nunique()
    rec("meft", "2018.01~2025.12에 96개월 모두 있는 약효군", f"{(p18 == 96).sum()} / {len(p18)}")
    rec("meft", "999(기타) 포함 여부", "있음" if "999" in set(d["약효분류코드"]) else "없음", note="분석에서 제외")
    # 2016 수량 단위 변경 흔적: 월 총수량과 단가
    t = d.groupby("진료년월")[["수량_천개", "사용금액_백만원"]].sum()
    t["원_per_개"] = t["사용금액_백만원"] * 1e6 / (t["수량_천개"] * 1e3)
    t["qty_yoy"] = np.log(t["수량_천개"]).diff(12)
    save(t.reset_index(), "meft_month")
    y = t.assign(y=t.index.str[:4]).groupby("y")[["수량_천개", "사용금액_백만원"]].sum()
    y["qty_yoy"] = y["수량_천개"].pct_change()
    y["원_per_개"] = y["사용금액_백만원"] * 1e3 / y["수량_천개"]
    save(y.reset_index(), "meft_year")
    rec("meft", "연도별 총수량 증감률", " ".join(f"{i}:{v:+.1%}" for i, v in y.qty_yoy.dropna().items()))
    rec("meft", "연도별 개당 금액(원)", " ".join(f"{i}:{v:.0f}" for i, v in y["원_per_개"].items()))
    # 2016년 전후 약효군별 수량 단절: 2016.12 대비 2017.12와 2015.12 대비 2016.12
    piv = d.pivot_table(index="약효분류코드", columns="진료년월", values="수량_천개")
    if {"2015-06", "2016-06", "2017-06"} <= set(piv.columns):
        r1 = np.log(piv["2016-06"] / piv["2015-06"])
        r2 = np.log(piv["2017-06"] / piv["2016-06"])
        r3 = np.log(piv["2019-06"] / piv["2018-06"]) if "2019-06" in piv else None
        k = pd.DataFrame({"y15_16": r1, "y16_17": r2, "y18_19": r3})
        save(k.reset_index(), "meft_2016_break")
        rec("meft", "6월 기준 전년 대비 수량이 2배 넘게 바뀐 약효군 수 (15→16 / 16→17 / 18→19)",
            f"{(k.y15_16.abs() > np.log(2)).sum()} / {(k.y16_17.abs() > np.log(2)).sum()} / {(k.y18_19.abs() > np.log(2)).sum()}",
            note="2016~2017 단위 변경 확인용")


# ------------------------------------------------------------------ 수요 3: 두 사용량 자료의 정합
def recon():
    print("\n[정합] 성분 사용량 합 vs 약효군 공식 합계 (월 전체 수량)")
    um = OUT / "usage_month.csv"
    if not um.exists():
        print("  usage를 먼저 돌려야 함"); return
    u = pd.read_csv(um, dtype={"ym": str})
    d = pd.read_csv(ROOT / "data/meft_2014-2025.csv", dtype={"약효분류코드": str})
    d = d[d["약효분류코드"] != "999"]
    t = d.groupby("진료년월")[["수량_천개", "사용금액_백만원"]].sum().reset_index()
    t["ym"] = t["진료년월"].str.replace("-", "")
    x = u.merge(t, on="ym")
    x["qty_ratio"] = x["qty"] / (x["수량_천개"] * 1e3)
    x["amt_ratio"] = x["amt"] / (x["사용금액_백만원"] * 1e6)
    save(x[["ym", "qty", "수량_천개", "qty_ratio", "amt", "사용금액_백만원", "amt_ratio"]], "recon_month")
    rec("recon", "성분 합 ÷ 약효군 합 (수량, 월 범위)", f"{x.qty_ratio.min():.3f}~{x.qty_ratio.max():.3f}",
        note=f"중앙값 {x.qty_ratio.median():.3f}")
    rec("recon", "성분 합 ÷ 약효군 합 (금액, 월 범위)", f"{x.amt_ratio.min():.3f}~{x.amt_ratio.max():.3f}",
        note=f"중앙값 {x.amt_ratio.median():.3f}")
    yr = x.assign(y=x.ym.str[:4]).groupby("y")[["qty", "수량_천개", "amt", "사용금액_백만원"]].sum()
    yr["qty_ratio"] = yr.qty / (yr["수량_천개"] * 1e3)
    yr["amt_ratio"] = yr.amt / (yr["사용금액_백만원"] * 1e6)
    save(yr.reset_index(), "recon_year")
    rec("recon", "연도별 수량 비율", " ".join(f"{i}:{v:.3f}" for i, v in yr.qty_ratio.items()))
    rec("recon", "연도별 금액 비율", " ".join(f"{i}:{v:.3f}" for i, v in yr.amt_ratio.items()))
    jump = x.qty_ratio.diff().abs()
    rec("recon", "수량 비율이 전월보다 0.03 넘게 바뀐 달", ", ".join(x.loc[jump > 0.03, "ym"]) or "없음",
        "없음", not (jump > 0.03).any())


# ------------------------------------------------------------------ 수요 4: 상병별 사용량 API 표본
def disease():
    print("\n[상병별 사용량 API 표본] data/api_sample/")
    s = ROOT / "data/api_sample/check_summary.csv"
    if not s.exists():
        print("  표본 없음"); return
    c = pd.read_csv(s, dtype={"diagYm": str})
    rec("disease", "점검 건수 / 통과", f"{len(c)} / {int(c.ok.sum())}", "모두 통과", bool(c.ok.all()))
    rows = []
    d = pd.read_csv(ROOT / "data/meft_2014-2025.csv", dtype={"약효분류코드": str})
    for f in sorted((ROOT / "data/api_sample").glob("meft_*.csv")):
        ym = re.search(r"meft_(\d{6})", f.name).group(1)
        a = pd.read_csv(f, dtype=str)
        a["totUseQty"] = pd.to_numeric(a["totUseQty"]); a["msupUseAmt"] = pd.to_numeric(a["msupUseAmt"])
        o = d[(d["약효분류코드"] == "117") & (d["진료년월"] == f"{ym[:4]}-{ym[4:]}")]
        by = a.groupby("insupTpCd")["totUseQty"].sum()
        rows.append({"ym": ym, "api_qty_all": a.totUseQty.sum(), "api_qty_4": by.get("4", np.nan),
                     "api_qty_5": by.get("5", np.nan), "api_qty_7": by.get("7", np.nan),
                     "api_amt_all": a.msupUseAmt.sum(),
                     "meft_qty": o["수량_천개"].sum() * 1e3 if len(o) else np.nan,
                     "meft_amt": o["사용금액_백만원"].sum() * 1e6 if len(o) else np.nan,
                     "dup_key": int(a.duplicated(["insupTpCd", "st3SickSym"]).sum()),
                     "empty_sick": int(a["st3SickSym"].isna().sum())})
    r = pd.DataFrame(rows)
    r["qty_ratio"] = r.api_qty_all / r.meft_qty
    r["amt_ratio"] = r.api_amt_all / r.meft_amt
    save(r, "disease_vs_meft_117")
    rr = r.dropna(subset=["meft_qty"])
    rec("disease", "약효군 117: 상병별 합 ÷ 약효군 공식 합 (수량)", " ".join(f"{a}:{b:.3f}" for a, b in zip(rr.ym, rr.qty_ratio)))
    rec("disease", "약효군 117: 상병별 합 ÷ 약효군 공식 합 (금액)", " ".join(f"{a}:{b:.3f}" for a, b in zip(rr.ym, rr.amt_ratio)))
    rec("disease", "약효군 117: 건강보험 몫 (수량)", " ".join(f"{a}:{b:.3f}" for a, b in zip(r.ym, r.api_qty_4 / r.api_qty_all)))
    rec("disease", "키 중복 (보험자·상병) 행 합계", int(r.dup_key.sum()), "0", int(r.dup_key.sum()) == 0)


# ------------------------------------------------------------------ 공급 1: 급여목록
def benefit():
    print("\n[급여목록] data/benefit/")
    from openpyxl import load_workbook
    xs = sorted((ROOT / "data/benefit").glob("*.xlsx"))
    heads, snaps = {}, []
    for f in xs:
        y, m, dd = re.search(r"\((\d{4})\.(\d{1,2})\.(\d{1,2})", f.name).groups()
        snaps.append(f"{y}{int(m):02d}")
        wb = load_workbook(f, read_only=True)
        ws = wb.worksheets[0]
        heads[f.name] = tuple(str(c).strip() for c in next(ws.iter_rows(max_row=1, values_only=True)) if c is not None)
        wb.close()
    kinds = pd.Series(heads).value_counts()
    save(pd.DataFrame({"columns": [" | ".join(k) for k in kinds.index], "n_files": kinds.values}), "benefit_xlsx_columns")
    rec("benefit", "엑셀 파일 수 (2018~2021)", len(xs), "48", len(xs) == 48)
    rec("benefit", "엑셀 열 구성 종류", len(kinds), note="열 이름이 다른 판이 있으면 읽을 때 맞춰야 함")
    pqs = sorted((ROOT / "data/benefit").glob("benefit_snapshot_table_*.parquet"))
    for f in pqs:
        x = pd.read_parquet(f, columns=["기준일자"])
        k = pd.to_datetime(x["기준일자"]).dt.strftime("%Y%m")
        snaps += sorted(k.unique())
    miss = sorted(set(months()) - set(snaps))
    dupm = pd.Series(snaps).value_counts()
    rec("benefit", "빠진 달 (2018.01~2025.12)", ", ".join(miss) or "없음", "없음", not miss)
    rec("benefit", "한 달에 판이 둘 이상", ", ".join(dupm[dupm > 1].index) or "없음", "없음", not (dupm > 1).any())

    drop = 0
    for f in pqs:
        x = pd.read_parquet(f, columns=["주성분코드", "제품코드"]).astype(str)
        x = x[x["제품코드"].str.strip().str.fullmatch(r"\d+")]
        cc = x["주성분코드"].str.strip().str.upper()
        drop += int((~cc.str.fullmatch(r"\d{6}[A-D][A-Z0-9]{2}")).sum())
    rec("benefit", "2022~2025 원본에서 3단계 정규식(함량 숫자 가정)에 걸려 빠지는 제품 행", drop,
        note="모두 성분 5300 함량 영문 코드(히알루론산나트륨 점안제), 한 달 4~8행")
    pm = ROOT / "data/processed/stage3/products_month.parquet"
    if not pm.exists():
        print("  products_month 없음: src/stage3_data.py 먼저"); return
    p = pd.read_parquet(pm)
    p["ym"] = p["ds"].dt.strftime("%Y%m")
    g = p.groupby("ym").agg(n_prod=("prod", "nunique"), n_c4=("c4", "nunique"), n_firm=("firm", "nunique"),
                            price_null=("price", lambda s: int(s.isna().sum())),
                            price_le0=("price", lambda s: int((s <= 0).sum())))
    g["prod_mom"] = g.n_prod.pct_change()
    save(g.reset_index(), "benefit_month")
    rec("benefit", "월별 품목 수 (최소~최대)", f"{g.n_prod.min():,}~{g.n_prod.max():,}")
    rec("benefit", "월별 성분(4자리) 수 (최소~최대)", f"{g.n_c4.min():,}~{g.n_c4.max():,}")
    jump = g.index[g.prod_mom.abs() > 0.05].tolist()
    rec("benefit", "품목 수가 전월 대비 5% 넘게 바뀐 달", ", ".join(jump) or "없음", "없음", not jump)
    rec("benefit", "상한금액 빈 값 / 0 이하 (전체 행)", f"{int(g.price_null.sum()):,} / {int(g.price_le0.sum()):,}")
    dk = int(p.duplicated(["ds", "prod"]).sum())
    rec("benefit", "같은 달 같은 제품코드 중복 (주성분코드 다름)", dk, note="복합 주성분 표기 등")
    # 제품코드의 성분이 시간에 따라 바뀌는지
    ch = p.groupby("prod")["c9"].nunique()
    rec("benefit", "기간 중 주성분코드가 바뀐 제품코드", int((ch > 1).sum()))
    # 업체명 표기 변화
    fn = p.groupby("prod")["firm"].nunique()
    rec("benefit", "기간 중 업체명이 바뀐 제품코드", int((fn > 1).sum()), note="양도양수·상호 변경")
    rec("benefit", "투여경로 값", " ".join(sorted(p["route"].astype(str).unique())[:10]))


# ------------------------------------------------------------------ 공급 2: 공급부족·공급중단
def shortage():
    for name, f, c4f, seq in [("lack", "supply_lack.parquet", "supply_lack_c4_2018.csv", "SHORT_SUPPLY_REPORT_SEQ"),
                              ("stop", "supply_stop.parquet", "supply_stop_c4_2018.csv", "SUSPEND_REPORT_SEQ")]:
        print(f"\n[식약처 {name}] data/shortage/{f}")
        d = pd.read_parquet(ROOT / "data/shortage" / f).astype(str)
        rec(name, "행 수", len(d))
        rec(name, "완전 중복 행", int(d.duplicated().sum()), "0", int(d.duplicated().sum()) == 0)
        rec(name, "보고번호·품목 중복", int(d.duplicated([seq, "ITEM_SEQ"]).sum()))
        rd = pd.to_datetime(d["REPORT_DATE"].replace({"None": None, "nan": None}), format="%Y%m%d", errors="coerce")
        rec(name, "보고일 빈 값 또는 해석 불가", int(rd.isna().sum()), "0", int(rd.isna().sum()) == 0)
        rec(name, "보고일 범위", f"{rd.min():%Y-%m-%d} ~ {rd.max():%Y-%m-%d}")
        st = d["REPORT_PGS_CODE"].value_counts()
        rec(name, "처리 상태", " ".join(f"{k}:{v}" for k, v in st.items()))
        it = (d["ITEM_SEQ"].isin(["None", "nan", ""])).sum()
        rec(name, "품목기준코드 빈 값", int(it))
        yr = rd.dt.year.value_counts().sort_index()
        rec(name, "연도별 보고 수 (2018~)", " ".join(f"{int(k)}:{v}" for k, v in yr.items() if k >= 2018))
        cf = ROOT / "data/shortage" / c4f
        if cf.exists():
            c = pd.read_csv(cf, dtype=str)
            c["y"] = c["report_date"].str[:4]
            v = c[c["valid"] == "True"]
            lk = v.groupby("y")["c4"].apply(lambda s: s.notna().mean())
            save(lk.reset_index(name="link_rate"), f"{name}_link_rate")
            rec(name, "유효 보고의 성분 연결률 (연도별)", " ".join(f"{k}:{x:.0%}" for k, x in lk.items()))
            hw = v["link_how"].value_counts(dropna=False)
            rec(name, "연결 경로", " ".join(f"{k}:{x}" for k, x in hw.items()))


# ------------------------------------------------------------------ 공급 3: 식약처 목록 (행정처분·필수·희귀)
def mfds():
    print("\n[식약처 목록 API] data/api_sample/mfds_check_*.csv")
    s = ROOT / "data/api_sample/mfds_check_summary.csv"
    if not s.exists():
        print("  python api/check_mfds.py 먼저"); return
    c = pd.read_csv(s)
    for _, r in c.iterrows():
        rec(f"mfds_{r['name']}", "받은 행 = 전체 건수", f"{r['rows']} = {r['totalCount']}", "같음", r["rows"] == r["totalCount"],
            f"중복 키 {r['dup_keys']}, 날짜 빈 값 {r['date_missing']}, 날짜 {r['min_date']}~{r['max_date']}")
    a = pd.read_csv(ROOT / "data/api_sample/mfds_admin.csv", dtype=str)
    rec("mfds_admin", "공개 종료일 최소", a["RLS_END_DATE"].min(), note="이미 공개가 끝난 처분은 목록에 없음")
    rec("mfds_admin", "품목기준코드 빈 값", int(a["ITEM_SEQ"].isna().sum()), note="업체 단위 처분·화장품 등")
    e = pd.read_csv(ROOT / "data/api_sample/mfds_essential.csv", dtype=str)
    rec("mfds_essential", "제품 코드 열", "없음 (품목명·효능·지정일 3개 열)", note="성분 연결은 이름 대조가 필요")
    rr = pd.read_csv(ROOT / "data/api_sample/mfds_rare.csv", dtype=str)
    rec("mfds_rare", "지정 취소일이 있는 행", int(rr["DSGN_RTRCN_YMD"].notna().sum()))
    rec("mfds_rare", "제품명 빈 행", int(rr["PRDT_NM"].isna().sum()))


# ------------------------------------------------------------------ 기준 정보: 2026 제품·코드 표
def dim():
    print("\n[기준 정보] data/dim_drug_info_26.parquet, data/dim_drug_code_map_26.parquet")
    a = pd.read_parquet(ROOT / "data/dim_drug_info_26.parquet")
    rec("dim_info", "행 / 품목기준코드 고유", f"{len(a):,} / {a['품목기준코드'].nunique():,}")
    rec("dim_info", "품목기준코드 중복 행", int(a.duplicated("품목기준코드").sum()), "0", int(a.duplicated("품목기준코드").sum()) == 0)
    atc = a["ATC코드"].astype(str).str.strip()
    rec("dim_info", "ATC코드 빈 값('nan' 문자열 포함) 비율", f"{atc.isin(['nan', 'None', '']).mean():.1%}",
        note="빈 값이 문자열 'nan'으로 저장됨")
    rec("dim_info", "ATC코드 길이 분포", " ".join(f"{k}자리:{v}" for k, v in atc[~atc.isin(['nan', 'None', ''])].str.len().value_counts().sort_index().items()),
        note="7자리가 아닌 것은 상위 단계까지만 부여")
    rec("dim_info", "취소/취하 상태", " ".join(f"{k}:{v}" for k, v in a["취소/취하"].value_counts(dropna=False).items()))
    rec("dim_info", "신약구분 값", " ".join(f"{k}:{v}" for k, v in a["신약구분"].value_counts(dropna=False).head(5).items()))
    b = pd.read_parquet(ROOT / "data/dim_drug_code_map_26.parquet")
    rec("dim_map", "행 / 표준코드 고유", f"{len(b):,} / {b['표준코드'].nunique():,}")
    rec("dim_map", "표준코드 중복 행", int(b.duplicated("표준코드").sum()))
    gc = b["일반명코드(성분명코드)"]
    rec("dim_map", "일반명코드 None 비율", f"{gc.isna().mean():.1%}", note="단종 품목은 비어 있음(3단계에서 확인)")
    at = b["국제표준코드(ATC코드)"].astype(str).str.strip()
    rec("dim_map", "ATC 빈 값 비율", f"{at.isin(['nan', 'None', '']).mean():.1%}")
    gs = gc.astype(str).str.strip()
    rec("dim_map", "일반명코드 빈 값('nan' 문자열 포함) 비율", f"{gs.isin(['nan', 'None', '']).mean():.1%}")


# ------------------------------------------------------------------ 기준 정보: 약가마스터 원본 (data/master)
MASTER = ROOT / "data/master"


def master():
    print("\n[약가마스터] data/master/")
    fs = kglob(MASTER, "*의약품표준코드_*.csv")
    fc = kglob(MASTER, "*의약품주성분_*.csv")
    if fs:
        s = pd.read_csv(fs[-1], dtype=str, encoding="cp949").apply(lambda c: c.str.strip())
        rec("master_std", "파일 / 행", f"{fs[-1].name} / {len(s):,}")
        rec("master_std", "표준코드 중복", int(s.duplicated("표준코드").sum()), "0", int(s.duplicated("표준코드").sum()) == 0)
        d = pd.read_parquet(ROOT / "data/dim_drug_code_map_26.parquet")
        same_cols = list(d.columns) == list(s.columns)
        dk = d["표준코드"].astype(str)
        same_keys = set(dk) == set(s["표준코드"])
        # 코드 열을 숫자로 맞춰 비교 (parquet은 숫자형으로 저장돼 있음)
        m = s.merge(d.assign(표준코드=dk), on="표준코드", suffixes=("", "_o"))
        diff = {}
        for c in ["일반명코드(성분명코드)", "제품코드(개정후)", "품목기준코드", "국제표준코드(ATC코드)", "취소일자", "한글상품명"]:
            a = m[c].fillna("")
            b = m[c + "_o"]
            b = (pd.to_numeric(b, errors="coerce").astype("Int64").astype(str).replace("<NA>", "")
                 if b.dtype.kind in "if" else b.astype(str).replace({"nan": "", "None": ""}).str.strip())
            diff[c] = int((a.str.lstrip("0") != b.str.lstrip("0")).sum())
        rec("master_std", "dim_drug_code_map_26과 같은가", "열·표준코드 같음" if same_cols and same_keys else "다름",
            "같음", same_cols and same_keys and not any(diff.values()),
            "값이 다른 행: " + ", ".join(f"{k}={v}" for k, v in diff.items()))
        rec("master_std", "dim 파일의 숫자형 코드 열", ", ".join(c for c in d.columns if d[c].dtype.kind in "if"),
            note="문자열로 다시 읽어야 앞 0·자릿수가 보존됨")
    if fc:
        c = pd.read_csv(fc[-1], dtype=str, encoding="cp949").apply(lambda x: x.str.strip())
        rec("master_cmpn", "파일 / 행", f"{fc[-1].name} / {len(c):,}")
        rec("master_cmpn", "열", ", ".join(c.columns))
        dup = int(c.duplicated("일반명코드").sum())
        rec("master_cmpn", "일반명코드 중복 행", dup, note="같은 코드에 함량·단위 행이 여럿인지 확인")
        g = c.groupby("일반명코드")["분류번호"].nunique()
        rec("master_cmpn", "일반명코드당 분류번호가 둘 이상", int((g > 1).sum()), "0", int((g > 1).sum()) == 0)
        c["c4"] = c["일반명코드"].str[:4]
        g4 = c.groupby("c4")["분류번호"].nunique()
        rec("master_cmpn", "성분 4자리 / 분류번호가 둘 이상인 성분 4자리", f"{len(g4):,} / {int((g4 > 1).sum()):,}",
            note="급여목록 기반 다대다와 비교용")
        rec("master_cmpn", "분류번호 빈 값", int(c["분류번호"].isna().sum()))
        g9 = c["일반명코드"]
        lead = ~g9.str[:4].str.isdigit()
        strength = g9.str[:4].str.isdigit() & g9.str[4:6].str.contains("[A-Z]")
        rec("master_cmpn", "앞 4자리(성분 번호)가 영문으로 시작하는 행 / 고유 코드",
            f"{int(lead.sum()):,} / {g9[lead].nunique():,}", note="급여목록에는 이런 성분 4자리가 없음")
        rec("master_cmpn", "함량 2자리에 영문이 있는 행 / 성분 4자리",
            f"{int(strength.sum())} / {', '.join(sorted(g9[strength].str[:4].unique()))}",
            note="숫자만 가정한 정규식에서 빠짐")
        rec("master_cmpn", "투여경로 자리가 A~D가 아닌 행", int((~g9.str[6].isin(list("ABCD"))).sum()))
        # 급여목록 대표 약효군과 비교
        rp = ROOT / "data/processed/map_c4_rep.parquet"
        if rp.exists():
            r = pd.read_parquet(rp)
            ccol = [x for x in r.columns if x == "rep_cls"]
            if ccol:
                top = c.groupby("c4")["분류번호"].agg(lambda s: s.value_counts().index[0])
                j = r.set_index("c4")[ccol[0]].astype(str).str.zfill(3).to_frame("rep").join(top.rename("mst"), how="inner")
                rec("master_cmpn", "급여목록 대표 약효군과 마스터 최빈 분류번호 일치율",
                    f"{(j.rep == j.mst).mean():.1%} ({len(j):,}개 성분)")


# ------------------------------------------------------------------ 공급: 퇴장방지·생산중단 보고대상 목록 (연도별 공고, 표본)
def lists():
    pm = ROOT / "data/processed/stage3/products_month.parquet"
    p = pd.read_parquet(pm) if pm.exists() else None
    for f in kglob(ROOT / "data", "*퇴장방지*.xlsx"):
        print(f"\n[퇴장방지 목록] {f.name}")
        x = pd.read_excel(f, sheet_name=0, header=1, dtype=str)
        x.columns = [str(c).replace("\n", "").strip() for c in x.columns]
        x = x[x["연번"].fillna("").str.fullmatch(r"\d+")]
        import unicodedata
        ym = re.search(r"(\d{4})년\s*(\d{1,2})월", unicodedata.normalize("NFC", f.name))
        ym = f"{ym.group(1)}{int(ym.group(2)):02d}" if ym else None
        rec("exit", "시트 / 품목 수", f"{pd.ExcelFile(f).sheet_names} / {len(x)}")
        rec("exit", "열", ", ".join(x.columns))
        rec("exit", "제품코드 중복", int(x.duplicated("제품코드").sum()), "0", int(x.duplicated("제품코드").sum()) == 0)
        rec("exit", "구분(퇴장방지 열)", " ".join(f"{k}:{v}" for k, v in x["퇴장방지"].value_counts().items()))
        rec("exit", "주성분코드 9자리 / 성분 4자리 수", f"{x['주성분코드'].nunique()} / {x['주성분코드'].str[:4].nunique()}")
        if p is not None and ym:
            b = p[p["ds"].dt.strftime("%Y%m") == ym]
            hit = x["제품코드"].isin(set(b["prod"])).mean()
            rec("exit", f"그달({ym}) 급여목록 제품코드와 일치", f"{hit:.1%}", "≥ 99%", hit >= 0.99)
    stoplist(p)


def read_stoplist(f: Path) -> pd.DataFrame:
    """중단 보고대상 목록 엑셀 1개 -> 표. 머리행 위치와 사유 열 이름이 연도마다 달라 '연번' 행을 찾는다."""
    raw = pd.read_excel(f, sheet_name=0, header=None, dtype=str)
    h = raw.index[raw.iloc[:, 0].astype(str).str.strip() == "연번"][0]
    x = raw.iloc[h + 1:].copy()
    x.columns = [str(c).strip() for c in raw.iloc[h]]
    x = x.rename(columns={c: "선정사유" for c in x.columns if c.replace(" ", "").startswith("선정")})
    x = x[x["연번"].fillna("").astype(str).str.strip().str.fullmatch(r"\d+")]
    for c in ["대표코드", "품목기준코드"]:
        x[c] = x[c].astype(str).str.strip().str.replace(r"\.0$", "", regex=True)
    return x


def stoplist(p=None):
    import unicodedata
    files = sorted((ROOT / "data/stop").glob("*.xlsx"))
    if not files:
        return
    print("\n[생산·수입·공급 중단 보고대상 목록] data/stop/")
    pm = ROOT / "data/processed/stage3/products_month.parquet"
    if p is None and pm.exists():
        p = pd.read_parquet(pm)
    d = pd.read_parquet(ROOT / "data/dim_drug_code_map_26.parquet")
    d["iq"] = d["품목기준코드"].astype(str)
    gm = d.dropna(subset=["일반명코드(성분명코드)"]).groupby("iq")["일반명코드(성분명코드)"].first()
    pr = d.dropna(subset=["제품코드(개정후)"]).assign(
        prod=lambda z: z["제품코드(개정후)"].astype("Int64").astype(str)).groupby("iq")["prod"].first()
    rows, prev = [], None
    for f in files:
        y = re.search(r"(\d{4})", unicodedata.normalize("NFC", f.name)).group(1)
        x = read_stoplist(f)
        iq = set(x["품목기준코드"])
        c9 = x["품목기준코드"].map(gm)
        r = {"year": y, "file": unicodedata.normalize("NFC", f.name), "sheet": pd.ExcelFile(f).sheet_names[0],
             "rows": len(x), "items": len(iq), "dup_code": int(x.duplicated("대표코드").sum()),
             "has_reason": "선정사유" in x, "link_c9": round(c9.notna().mean(), 3),
             "n_c4": c9.dropna().str[:4].nunique(),
             "added_items": len(iq - prev) if prev is not None else None,
             "removed_items": len(prev - iq) if prev is not None else None}
        if "선정사유" in x:
            rs = x["선정사유"].fillna("").str.findall(r"\d+호").explode().value_counts()
            r["reasons"] = " ".join(f"{k}:{v}" for k, v in rs.items())
        if p is not None:
            # N년 목록은 N년 11월(2020년까지)·12월(2021년부터)에 공고되어 N+1년에 적용된다
            tgt = pd.Timestamp(f"{int(y) + 1}-01-01")
            if tgt > p["ds"].max():
                tgt = pd.Timestamp(f"{y}-12-01")
            b = p[p["ds"] == tgt]
            r["benefit_month"] = f"{tgt:%Y.%m}"
            if len(b):
                r["in_benefit_jan"] = round(x["품목기준코드"].map(pr).isin(set(b["prod"])).mean(), 3)
                # 대표코드 4~11번째 자리(업체 4 + 품목 4) = 제품코드 앞 8자리 (3단계 공급부족 연결 7번 경로)
                b8 = b.assign(p8=b["prod"].str[:8]).drop_duplicates("p8").set_index("p8")["c4"]
                via8 = x["대표코드"].str[3:11].map(b8)
                r["in_benefit_jan_8"] = round(via8.notna().mean(), 3)
                r["link_c4_any"] = round((c9.str[:4].fillna(via8)).notna().mean(), 3)
        rows.append(r)
        prev = iq
    t = pd.DataFrame(rows)
    save(t, "stoplist_years")
    rec("stoplist", "연도별 파일", " ".join(t.year), "2017~2025", list(t.year) == [str(v) for v in range(2017, 2026)])
    rec("stoplist", "연도별 행(대표코드) 수", " ".join(f"{a}:{b}" for a, b in zip(t.year, t.rows)))
    rec("stoplist", "연도별 품목기준코드 수", " ".join(f"{a}:{b}" for a, b in zip(t.year, t["items"])))
    rec("stoplist", "대표코드 중복 (연도별 합)", int(t.dup_code.sum()), "0", int(t.dup_code.sum()) == 0)
    rec("stoplist", "선정 사유 열이 없는 해", " ".join(t.year[~t.has_reason]) or "없음")
    rec("stoplist", "품목기준코드 → 일반명코드 연결률", " ".join(f"{a}:{b:.0%}" for a, b in zip(t.year, t.link_c9)))
    rec("stoplist", "전년 대비 새로 들어온 / 빠진 품목", " ".join(f"{a}:+{b}/-{c}" for a, b, c in
                                                     zip(t.year[1:], t.added_items[1:].astype(int), t.removed_items[1:].astype(int))))
    if "in_benefit_jan" in t:
        rec("stoplist", "적용 첫 달(N+1년 1월) 급여목록에 있는 비율", " ".join(f"{a}:{b:.0%}" for a, b in zip(t.year, t.in_benefit_jan)))
        rec("stoplist", "적용 첫 달 급여목록에 있는 비율 (대표코드 앞 8자리 경로)", " ".join(f"{a}:{b:.0%}" for a, b in zip(t.year, t.in_benefit_jan_8)))
        rec("stoplist", "성분 4자리 연결률 (일반명코드 또는 8자리 경로)", " ".join(f"{a}:{b:.0%}" for a, b in zip(t.year, t.link_c4_any)))


STEPS = {"usage": usage, "meft": meft, "recon": recon, "disease": disease,
         "benefit": benefit, "shortage": shortage, "mfds": mfds, "dim": dim, "master": master, "lists": lists, "stoplist": stoplist}

if __name__ == "__main__":
    for k in (sys.argv[1:] or list(STEPS)):
        STEPS[k]()
    r = pd.DataFrame(RESULTS)
    tag = "_".join(sys.argv[1:]) or "all"
    save(r, f"results_{tag}")
    n_warn = int((r["ok"] == "주의").sum()) if len(r) else 0
    print(f"\n저장: {OUT}/results_{tag}.csv ({len(r)}줄, 주의 {n_warn})")
