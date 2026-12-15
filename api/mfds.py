"""식약처(공공데이터포털 1471000) 의약품 목록 API 수집기.

모두 날짜 조건 없이 '전체 목록'을 페이지로 나눠 주는 API라서, 1쪽에서 totalCount를 받은 뒤
나머지 쪽을 병렬로 받아 한 표로 합친다. (api/mfds_shortage.py를 일반화한 것)

    이름       API                                            쪽당 최대  날짜 열
    stop      의약품 생산·수입·공급 중단 보고                    500    REPORT_DATE
    lack      의약품 공급부족 보고                              500    REPORT_DATE
    admin     의약품 행정처분                                   500    LAST_SETTLE_DATE
    essential 필수의약품 내역                                   500    APPOINT_DATE
    rare      희귀의약품 성분                                   500    DSGN_YMD

인증키: 환경변수 DATA_GO_KR_KEY 또는 HIRA_SERVICE_KEY, 없으면 api/.servicekey.

파이썬에서:
    from api.mfds import fetch_all, save
    df = fetch_all("admin")                                  # 전체
    df = fetch_all("admin", filters={"entp_name": "한미약품"})  # API가 받는 검색 조건 그대로
    save(df, "admin", "data/raw/mfds")                       # csv + parquet

명령행에서:
    python api/mfds.py --test stop admin          # 1쪽 2건만 받아 구조 확인
    python api/mfds.py stop lack admin essential rare --out data/raw/mfds
    python api/mfds.py admin --param entp_name=한미약품 --out data/raw/mfds
"""
from __future__ import annotations

import argparse
import json
import os
import time
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

BASE = "https://apis.data.go.kr/1471000"
MAX_ROWS = 500  # 서버가 알려준 numOfRows 최대값


@dataclass(frozen=True)
class Service:
    path: str                       # BASE 뒤 '서비스/오퍼레이션'
    desc: str
    date_col: str | None = None     # 연도별 점검에 쓸 날짜 열(YYYYMMDD)
    key_cols: tuple[str, ...] = ()  # 중복 판단 열(없으면 전체 열)
    params: tuple[str, ...] = field(default_factory=tuple)  # API가 받는 검색 조건


SERVICES: dict[str, Service] = {
    "stop": Service("MdcinPrdctnIncmeSuplyService2/getMdcinPrdctnIncmeSuplyList",
                    "의약품 생산·수입·공급 중단 보고", "REPORT_DATE",
                    ("SUSPEND_REPORT_SEQ", "ITEM_SEQ"), ("entpName", "itemName")),
    "lack": Service("MdcinSuplyLackService03/getMdcinSuplyLackList01",
                    "의약품 공급부족 보고", "REPORT_DATE",
                    ("SHORT_SUPPLY_REPORT_SEQ", "ITEM_SEQ"), ("entpName", "itemName")),
    "admin": Service("MdcinExaathrService04/getMdcinExaathrList04",
                     "의약품 행정처분", "LAST_SETTLE_DATE",
                     ("ADM_DISPS_SEQ",), ("entp_name", "item_name", "item_seq", "order")),
    "essential": Service("MdcEssntlItemInfoService03/getMdcEssntlItemList03",
                         "필수의약품 내역", "APPOINT_DATE", (), ("essntl_item_name",)),
    "rare": Service("RareDrugCpntService01/getRareDrugCpntInq01",
                    "희귀의약품 성분", "DSGN_YMD",
                    ("RARE_DRUG_NO", "DSGN_YMD", "MDCT_NM", "CPNT_SEQ"), ("RARE_DRUG_NO", "PRDT_NM", "DRUG_CPNT_KOR_NM")),
}


class MfdsApiError(RuntimeError):
    pass


def load_service_key() -> str:
    for env in ("DATA_GO_KR_KEY", "HIRA_SERVICE_KEY"):
        if os.environ.get(env):
            return os.environ[env].strip()
    path = Path(__file__).with_name(".servicekey")
    if path.exists():
        return path.read_text().strip()
    raise MfdsApiError("인증키가 없습니다: DATA_GO_KR_KEY 환경변수나 api/.servicekey 파일을 두세요.")


def unpack(js: dict) -> tuple[list[dict], int]:
    """응답에서 (행 목록, totalCount). items가 [...], {"item": [...]}, [{"item": {...}}] 어느 형태든 받는다."""
    if "OpenAPI_ServiceResponse" in js:  # 게이트웨이 오류(키·서비스 이름 등)
        h = js["OpenAPI_ServiceResponse"].get("cmmMsgHeader", {})
        raise MfdsApiError(f"게이트웨이 오류 {h.get('returnReasonCode')}: {h.get('returnAuthMsg')}")
    root = js.get("response", js)
    head = root.get("header", {})
    code = str(head.get("resultCode", "00"))
    if code not in ("00", "0", "000"):
        raise MfdsApiError(f"API 오류 {code}: {head.get('resultMsg')}")
    body = root.get("body", {}) or {}
    items = body.get("items", []) or []
    if isinstance(items, dict):
        items = items.get("item", [])
    if isinstance(items, dict):
        items = [items]
    items = [it.get("item", it) if isinstance(it, dict) else it for it in items]
    return items, int(body.get("totalCount", 0) or 0)


def fetch_page(name: str, page: int, *, num_rows: int = MAX_ROWS, filters: dict | None = None,
               key: str | None = None, retries: int = 6, backoff: float = 1.5,
               timeout: float = 60) -> tuple[list[dict], int, dict]:
    """한 쪽 요청 -> (행, totalCount, 원본 JSON). 일시 오류는 재시도한다."""
    svc = SERVICES[name]
    q = {"serviceKey": key or load_service_key(), "pageNo": page, "numOfRows": num_rows,
         "type": "json", **(filters or {})}
    url = f"{BASE}/{svc.path}?{urllib.parse.urlencode(q)}"
    last = ""
    for i in range(retries):
        try:
            with urllib.request.urlopen(url, timeout=timeout) as r:
                text = r.read().decode("utf-8")
            js = json.loads(text, strict=False)  # 값 안에 날 줄바꿈이 들어 있음
            items, total = unpack(js)
            return items, total, js
        except MfdsApiError as e:
            last = str(e)
            if "API 오류 99" not in last and "API 오류 22" not in last:  # 99 서버 자원, 22 호출 한도
                break
        except urllib.error.HTTPError as e:
            last = f"HTTP {e.code}"
        except (urllib.error.URLError, TimeoutError, ConnectionError, ValueError) as e:
            last = repr(e)[:200]
        time.sleep(backoff * (i + 1))
    raise MfdsApiError(f"{name} {page}쪽: {last}")


def fetch_all(name: str, *, filters: dict | None = None, num_rows: int = MAX_ROWS,
              workers: int = 4, raw_dir: str | Path | None = None,
              verbose: bool = True) -> pd.DataFrame:
    """전체 목록을 DataFrame(모든 열 문자열)으로. attrs에 total_count, n_pages를 남긴다.

    raw_dir를 주면 쪽별 원본 JSON을 저장한다(다시 파싱할 때 재요청 불필요).
    """
    key = load_service_key()
    raw = Path(raw_dir) if raw_dir else None
    if raw:
        raw.mkdir(parents=True, exist_ok=True)

    def get(p: int) -> list[dict]:
        items, _, js = fetch_page(name, p, num_rows=num_rows, filters=filters, key=key)
        if raw:
            (raw / f"page_{p:04d}.json").write_text(json.dumps(js, ensure_ascii=False), encoding="utf-8")
        return items

    items, total, js = fetch_page(name, 1, num_rows=num_rows, filters=filters, key=key)
    if raw:
        (raw / "page_0001.json").write_text(json.dumps(js, ensure_ascii=False), encoding="utf-8")
    n_pages = max(1, -(-total // num_rows))
    rows = list(items)
    if n_pages > 1:
        with ThreadPoolExecutor(max_workers=workers) as ex:
            for part in ex.map(get, range(2, n_pages + 1)):  # 쪽 순서 유지
                rows += part
    df = pd.DataFrame(rows)
    df = df.map(lambda v: None if v is None else str(v))  # 원본 값 그대로 문자열로
    df.attrs.update(total_count=total, n_pages=n_pages)
    if verbose:
        print(f"{name}: {len(df)}행 / totalCount {total} ({n_pages}쪽)")
    return df


def save(df: pd.DataFrame, name: str, out_dir: str | Path) -> Path:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / f"{name}.csv", index=False, encoding="utf-8-sig")
    df.to_parquet(out / f"{name}.parquet", index=False)
    return out / f"{name}.parquet"


def _parse_params(pairs: list[str]) -> dict:
    out = {}
    for p in pairs:
        k, _, v = p.partition("=")
        out[k] = v
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="식약처 의약품 목록 API 수집")
    ap.add_argument("names", nargs="+", choices=list(SERVICES))
    ap.add_argument("--out", help="저장 폴더(csv+parquet). 없으면 저장하지 않음")
    ap.add_argument("--raw", action="store_true", help="쪽별 원본 JSON도 {out}/raw_{이름}/에 저장")
    ap.add_argument("--param", action="append", default=[], help="검색 조건 key=value (여러 번 가능)")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--test", action="store_true", help="1쪽 2건만 받아 구조 출력")
    a = ap.parse_args()
    filters = _parse_params(a.param)
    for name in a.names:
        if a.test:
            items, total, _ = fetch_page(name, 1, num_rows=2, filters=filters)
            print(f"== {name} ({SERVICES[name].desc}) totalCount={total}")
            print(json.dumps(items, ensure_ascii=False, indent=1)[:1500])
            continue
        raw = Path(a.out) / f"raw_{name}" if (a.out and a.raw) else None
        df = fetch_all(name, filters=filters, workers=a.workers, raw_dir=raw)
        if a.out:
            print("저장:", save(df, name, a.out))


if __name__ == "__main__":
    main()
