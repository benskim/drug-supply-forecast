"""3단계 라벨 원천: 식약처 공급부족·공급중단 보고(2018.01~)를 성분4자리에 연결해 CSV로 저장한다.

입력 (공공데이터포털 API 전체, api/mfds_shortage.py)
  data/shortage/supply_lack.parquet  공급부족
  data/shortage/supply_stop.parquet  생산·수입·공급 중단
출력 (보고 × 성분4자리 한 행)
  data/shortage/supply_lack_c4_2018.csv
  data/shortage/supply_stop_c4_2018.csv

연결 순서 (docs/stage3_label_check.md 4절)
  1) 품목기준코드 -> 2026 마스터 일반명코드 앞 4자리
  2) 보고서 EDI의 9자리 보험코드 -> 급여목록 성분4자리
  3) 보고서 EDI의 13자리 표준코드 -> 2026 마스터 일반명코드
  4) 품목기준코드 -> 2026 마스터 보험코드 -> 급여목록 성분4자리
  5) 품목기준코드 -> 2026 품목 정보의 주성분 문자열 -> 같은 주성분 품목들의 성분4자리 (하나로 정해질 때만)
  6) 제품명 끝 괄호 안 성분명 -> 같은 주성분 문자열 품목들의 성분4자리 (하나로 정해질 때만, 취소 품목용)
  7) 보고서 EDI의 13자리 표준코드 앞 8자리(880 다음 업체 4 + 품목 4) -> 2018~2025 월별 급여목록 제품코드 앞 8자리
     -> 주성분코드 앞 4자리 (하나로 정해질 때만). 2026 마스터에 성분코드가 없는 단종 품목용 (2026-12-05 사용자 결정).
  EDI는 먼저 정리한다: 줄여 쓴 코드를 펴고 알려진 오타를 고친다(edi_codes, 2026-12-08 사용자 결정).
     표준코드 9번째 자리는 포장 단위라 제품코드 9번째 자리와 다르다(2026 마스터: 앞 8자리 일치 99.99%, 9자리 34%).
  연결 안 되면 c4를 비워 두고 행은 남긴다.
  8) 수동 지정(MANUAL_C4): 위 경로로 안 붙는 품목 중 사용자가 성분을 정한 것 (2026-12-05 사용자 결정)

라벨용 표시 (docs/stage3_design.md 라벨 정의)
  valid      : 삭제·취하가 아니고 보고일이 있음
  new_event  : valid이고, 같은 성분의 직전 valid 보고(2012.12부터 전체 이력으로 판단)와 6개월 넘게 떨어짐.
               같은 성분·같은 달의 여러 보고는 첫 행만 new_event 후보
"""
import re
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
START = pd.Timestamp("2018-01-01")
NEW_GAP_MONTHS = 6
DROP_STATUS = {"삭제", "취하"}

m = pd.read_parquet(ROOT / "data/dim_drug_code_map_26.parquet",
                    columns=["품목기준코드", "일반명코드(성분명코드)", "표준코드", "제품코드(개정후)"]).astype(str)
b = pd.read_parquet(ROOT / "data/processed/benefit_long.parquet", columns=["snap", "prod", "c4"])

ok = lambda x: x not in ("None", "nan", "") and len(x) >= 4
g_item = m.groupby("품목기준코드")["일반명코드(성분명코드)"].apply(lambda s: sorted({x[:4] for x in s if ok(x)}))
g_std = m.groupby("표준코드")["일반명코드(성분명코드)"].apply(lambda s: sorted({x[:4] for x in s if ok(x)}))
g_prod = b.drop_duplicates(["prod", "c4"]).groupby("prod")["c4"].apply(lambda s: sorted(set(s)))
info = pd.read_parquet(ROOT / "data/dim_drug_info_26.parquet", columns=["품목기준코드", "주성분"]).astype(str)
mc = m[m["일반명코드(성분명코드)"].str.match(r"^\d{4}")].assign(c4=lambda t: t["일반명코드(성분명코드)"].str[:4])
ing_c4 = mc.drop_duplicates(["품목기준코드", "c4"]).merge(info, on="품목기준코드").groupby("주성분")["c4"] \
    .apply(lambda s: sorted(set(s)))
item_ing = info.drop_duplicates("품목기준코드").set_index("품목기준코드")["주성분"]
g_item_prod = m[m["제품코드(개정후)"].str.fullmatch(r"\d{9}")].groupby("품목기준코드")["제품코드(개정후)"] \
    .apply(lambda s: sorted(set(s)))


# 수동 지정: 품목기준코드 -> 성분4자리 (2026-12-05 사용자 지정). 보고서 EDI가 잘못 적혀 7) 경로로 안 붙는 품목
# (2026-12-08부터 두 품목 모두 아래 EDI_FIX·줄임 펴기로 EDI가 바로 읽혀 앞 경로에서 붙는다. 남겨 두는 것은 안전장치)
MANUAL_C4 = {
    "200502636": "3562",   # 씨스코이알서방정10밀리그램(니솔디핀). EDI 880642006705 (12자리, 0 하나 빠짐)
    "199806411": "3591",   # 님벡스주(시스아트라쿠륨베실산염). EDI "8806533010-507,606" (줄여 씀)
}

# 보고서 EDI 정리 (2026-12-08 사용자 지정)
#   오타 수정(EDI_FIX): 원본에 잘못 적힌 코드를 바로잡는다
#   줄여 쓴 것: "8806533010-507,606" -> 8806533010507,8806533010606 (앞부분 + 뒷자리 = 13자리일 때만 편다)
EDI_FIX = {
    "880642006705": "8806420006705",   # 씨스코이알서방정10밀리그램(니솔디핀), 0 하나 빠짐
}
ABBR = re.compile(r"(\d+)-(\d+(?:,\d+)*)")


def _expand_abbr(mt):
    head, tails = mt.group(1), mt.group(2).split(",")
    if all(len(head) + len(t) == 13 for t in tails):
        return ",".join(head + t for t in tails)
    return mt.group(0)


def edi_codes(edi):
    """보고서 EDI 칸 -> 9~13자리 코드 목록 (줄임 펴기, 오타 수정 반영)"""
    text = ABBR.sub(_expand_abbr, edi or "")
    return [EDI_FIX.get(k, k) for k in re.findall(r"\d{9,13}", text)]
_P8 = None


def prod8_c4():
    """월별 급여목록(2018~2025, products_month.parquet) 제품코드 앞 8자리 -> 성분4자리 목록"""
    global _P8
    if _P8 is None:
        f = ROOT / "data/processed/stage3/products_month.parquet"
        if f.exists():
            pm = pd.read_parquet(f, columns=["prod", "c4"])
        else:
            import stage3_data
            pm = stage3_data.products_month()[["prod", "c4"]]
        pm = pm.drop_duplicates().astype(str)
        _P8 = pm.assign(p8=pm["prod"].str[:8]).groupby("p8")["c4"].apply(lambda s: sorted(set(s)))
    return _P8


PAREN = re.compile(r"\(([^()]*(?:\([^()]*\))?[^()]*)\)\s*$")


def link(item, edi, name=""):
    c = g_item.get(item, [])
    if c:
        return c, "품목기준코드→일반명코드"
    codes = edi_codes(edi)
    c = sorted({x for k in codes if len(k) == 9 for x in g_prod.get(k, [])})
    if c:
        return c, "EDI 보험코드→급여목록"
    c = sorted({x for k in codes if len(k) == 13 for x in g_std.get(k, [])})
    if c:
        return c, "EDI 표준코드→일반명코드"
    c = sorted({x for k in g_item_prod.get(item, []) for x in g_prod.get(k, [])})
    if c:
        return c, "품목기준코드→보험코드→급여목록"
    c = ing_c4.get(item_ing.get(item, ""), [])
    if len(c) == 1:
        return c, "주성분 문자열→같은 주성분 품목"
    mt = PAREN.search(name or "")
    c = ing_c4.get(mt.group(1), []) if mt else []
    if len(c) == 1:
        return c, "제품명 괄호 성분명→같은 주성분 품목"
    p8 = prod8_c4()
    c = sorted({x for k in codes if len(k) == 13 and k.startswith("880") for x in p8.get(k[3:11], [])})
    if len(c) == 1:
        return c, "표준코드 앞 8자리→월별 급여목록"
    if item in MANUAL_C4:
        return [MANUAL_C4[item]], "수동 지정"
    return [None], "연결 안 됨"


date = lambda s: pd.to_datetime(s, format="%Y%m%d", errors="coerce")
clean = lambda s: s.astype(str).str.replace(r"\s+", " ", regex=True).str.strip()
c4_benefit = set(b["c4"])

# 원천별 열 대응: (보고 번호 열, 이름 바꿀 열, 날짜 열, 긴 글 열)
SOURCES = {
    "lack": dict(seq="SHORT_SUPPLY_REPORT_SEQ",
                 rename={"LAST_SUPPLY_FLAG": "supply_flag", "SHORT_SUPPLY_REASON": "reason",
                         "TREATMENT_INFU": "treatment_info", "SUPPLY_PLAN": "supply_plan"},
                 dates={"expt_date": "SHORT_SUPPLY_EXPT_DATE", "last_supply_date": "LAST_SUPPLY_DATE",
                        "supply_plan_date": "SUPPLY_PLAN_DATE"},
                 text=["reason", "treatment_info", "supply_plan"]),
    "stop": dict(seq="SUSPEND_REPORT_SEQ",
                 rename={"SUSPEND_REPORT_FLAG": "suspend_type", "SUSPEND_FLAG": "suspend_flag_code",
                         "SUPPLY_YN": "supply_yn", "LAST_REPORT_FLAG": "last_report_flag", "INV_QTY": "inv_qty",
                         "SUSPEND_REASON": "reason", "SUPPLY_LACK_PACI": "lack_concern", "SUPPLY_PLAN": "supply_plan"},
                 dates={"suspend_date": "SUSPEND_DATE", "last_supply_date": "LAST_SUPPLY_DATE",
                        "inv_date": "INV_DATE"},
                 text=["reason", "lack_concern", "supply_plan"]),
}


def build(key):
    cfg = SOURCES[key]
    d = pd.read_parquet(ROOT / f"data/shortage/supply_{key}.parquet")
    n_dup = int(d.duplicated().sum())
    d = d.drop_duplicates().reset_index(drop=True)          # 완전히 같은 행은 하나로
    d["report_date"] = date(d["REPORT_DATE"])
    d["report_month"] = d["report_date"].dt.to_period("M").dt.to_timestamp()
    lk = [link(i, e, n) for i, e, n in zip(d["ITEM_SEQ"], d["EDI_CODE"], d["ITEM_NAME"])]
    d["c4"] = [x[0] for x in lk]
    d["link_how"] = [x[1] for x in lk]
    d["n_c4"] = [len([c for c in x[0] if c]) for x in lk]
    d["valid"] = ~d["REPORT_PGS_CODE"].isin(DROP_STATUS) & d["report_date"].notna()
    x = d.explode("c4").reset_index(drop=True)

    # 새 사건: 전체 이력(2012.12~)으로 판단한 뒤 2018.01 이후만 남긴다
    x["in_benefit"] = x["c4"].isin(c4_benefit)
    v = x[x["valid"] & x["c4"].notna()].sort_values(["c4", "report_date", cfg["seq"]])
    first = v.drop_duplicates(["c4", "report_month"])
    prev = first.groupby("c4")["report_month"].shift()
    gap = (first["report_month"].dt.year - prev.dt.year) * 12 + (first["report_month"].dt.month - prev.dt.month)
    x["new_event"] = x.index.isin(first.index[prev.isna() | (gap > NEW_GAP_MONTHS)])
    x["months_since_prev"] = pd.Series(gap.values, index=first.index).reindex(x.index)

    out = x[x["report_month"] >= START].rename(columns={
        cfg["seq"]: "report_seq", "REPORT_PGS_CODE": "status", "ENTP_NAME": "entp_name", "ITEM_SEQ": "item_seq",
        "ITEM_NAME": "item_name", "EDI_CODE": "edi_code", **cfg["rename"]})
    for c, src in cfg["dates"].items():
        out[c] = date(x.loc[out.index, src])
    for c in cfg["text"]:
        out[c] = clean(out[c])
    cols = ["report_seq", "report_date", "report_month", "status", "valid", "c4", "n_c4", "link_how", "in_benefit",
            "new_event", "months_since_prev", "item_seq", "item_name", "edi_code", "entp_name"] \
        + [c for c in cfg["rename"].values() if c not in cfg["text"]] + list(cfg["dates"]) + cfg["text"]
    out = out[cols].sort_values(["report_date", "report_seq", "c4"])
    for c in ["report_date", "report_month"] + list(cfg["dates"]):
        out[c] = out[c].dt.strftime("%Y-%m-%d")
    f = ROOT / f"data/shortage/supply_{key}_c4_2018.csv"
    out.to_csv(f, index=False, encoding="utf-8-sig")

    print(f"[{key}] 저장:", f, f"({len(out)}행, 보고 {out['report_seq'].nunique()}건, 원본 완전 중복 {n_dup}행 제거)")
    print("  기간:", out["report_month"].min(), "~", out["report_month"].max())
    print("  연결:", out.drop_duplicates("report_seq")["link_how"].value_counts().to_dict())
    print("  valid 행", int(out["valid"].sum()), "| 급여목록 성분", int((out["valid"] & out["in_benefit"]).sum()),
          "| new_event", int(out["new_event"].sum()))
    print("  연도별 new_event (급여목록 성분):",
          out[out["new_event"] & out["in_benefit"]].groupby(out["report_month"].str[:4]).size().to_dict())
    return out


if __name__ == "__main__":
    for k in SOURCES:
        build(k)
