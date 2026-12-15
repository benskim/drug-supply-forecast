"""공공데이터포털 식약처 의약품 공급부족·공급중단 API로 전체 목록을 받는다.

API (--api로 고름)
  lack (기본): 의약품 공급부족 정보조회
       https://apis.data.go.kr/1471000/MdcinSuplyLackService03/getMdcinSuplyLackList01
  stop: 의약품 생산·수입·공급 중단 보고 정보조회
       https://apis.data.go.kr/1471000/MdcinPrdctnIncmeSuplyService2/getMdcinPrdctnIncmeSuplyList
인증키는 파일에 적지 않는다. 환경 변수 DATA_GO_KR_KEY(일반 인증키, Decoding 키)로 넘긴다.

사용 (저장소 루트에서):
  DATA_GO_KR_KEY=... .venv/bin/python api/mfds_shortage.py --test   # 1쪽 3건만 받아 구조 확인
  DATA_GO_KR_KEY=... .venv/bin/python api/mfds_shortage.py          # 공급부족 전체
  DATA_GO_KR_KEY=... .venv/bin/python api/mfds_shortage.py --api stop   # 공급중단 전체

산출 (data/shortage/):
  raw_api/ (공급부족), raw_api_stop/ (공급중단): 쪽별 원본 응답 (다시 파싱할 때 재요청 불필요)
  supply_lack.csv/.parquet, supply_stop.csv/.parquet: 전체 목록 (원본 열 그대로, 문자열)
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import urllib.error
import urllib.parse
import urllib.request

import pandas as pd

APIS = {
    "lack": ("https://apis.data.go.kr/1471000/MdcinSuplyLackService03/getMdcinSuplyLackList01", "raw_api", "supply_lack"),
    "stop": ("https://apis.data.go.kr/1471000/MdcinPrdctnIncmeSuplyService2/getMdcinPrdctnIncmeSuplyList",
             "raw_api_stop", "supply_stop"),
}
HERE = Path(__file__).resolve().parents[1] / "data/shortage"   # 저장 위치
URL, RAW, NAME = None, None, None


def get_page(key: str, page: int, rows: int, retries: int = 3) -> dict:
    params = urllib.parse.urlencode({"serviceKey": key, "pageNo": page, "numOfRows": rows, "type": "json"})
    last = None
    for i in range(retries):
        try:
            with urllib.request.urlopen(f"{URL}?{params}", timeout=30) as r:
                text = r.read().decode("utf-8")
            try:
                return json.loads(text)
            except ValueError:   # 키 오류 등은 JSON 대신 XML로 올 때가 있다
                last = f"JSON 아님: {text[:300]}"
        except urllib.error.HTTPError as e:
            last = f"HTTP {e.code}: {e.read()[:300]!r}"
        except (urllib.error.URLError, TimeoutError) as e:
            last = str(e)
        time.sleep(2 * (i + 1))
    raise RuntimeError(f"{page}쪽 요청 실패: {last}")


def unpack(js: dict) -> tuple[list[dict], int]:
    """data.go.kr 응답에서 행 목록과 totalCount를 꺼낸다. 두 가지 형태를 모두 받는다."""
    root = js.get("response", js)
    head = root.get("header", {})
    code = str(head.get("resultCode", "00"))
    if code not in ("00", "0", "000"):
        raise RuntimeError(f"API 오류 {code}: {head.get('resultMsg')}")
    body = root.get("body", {})
    items = body.get("items", [])
    if isinstance(items, dict):            # {"item": [...]} 또는 {"item": {...}}
        items = items.get("item", [])
    if isinstance(items, dict):
        items = [items]
    items = [it.get("item", it) if isinstance(it, dict) else it for it in items]   # [{"item": {...}}] 형태
    return items, int(body.get("totalCount", 0))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--api", choices=list(APIS), default="lack", help="lack: 공급부족, stop: 공급중단")
    ap.add_argument("--test", action="store_true", help="1쪽 3건만 받아 구조를 출력")
    ap.add_argument("--rows", type=int, default=100, help="쪽당 행 수")
    ap.add_argument("--delay", type=float, default=0.5, help="요청 사이 대기(초)")
    args = ap.parse_args()
    global URL, RAW, NAME
    url, raw, NAME = APIS[args.api]
    URL, RAW = url, HERE / raw
    key = os.environ.get("DATA_GO_KR_KEY")
    if not key:
        sys.exit("환경 변수 DATA_GO_KR_KEY에 인증키를 넣어 주세요.")

    if args.test:
        items, total = unpack(get_page(key, 1, 3))
        print("totalCount:", total)
        print("열:", list(items[0].keys()) if items else "행 없음")
        print(json.dumps(items, ensure_ascii=False, indent=1))
        return

    RAW.mkdir(exist_ok=True)
    rows, page, total = [], 1, None
    while True:
        js = get_page(key, page, args.rows)
        (RAW / f"page_{page:04d}.json").write_text(json.dumps(js, ensure_ascii=False), encoding="utf-8")
        items, t = unpack(js)
        total = t if total is None else total
        rows += items
        print(f"{page}쪽: {len(items)}건 (누적 {len(rows)} / {total})", flush=True)
        if not items or len(rows) >= total:
            break
        page += 1
        time.sleep(args.delay)

    df = pd.DataFrame(rows).astype(str)
    df.to_csv(HERE / f"{NAME}.csv", index=False, encoding="utf-8-sig")
    df.to_parquet(HERE / f"{NAME}.parquet", index=False)
    print(f"\n저장: {NAME}.csv / .parquet ({len(df)}행, totalCount {total})")
    print("열:", list(df.columns))
    print("완전 중복 행:", int(df.duplicated().sum()))
    if len(df) != total:
        print(f"[경고] 받은 행 수({len(df)})가 totalCount({total})와 다르다.")


if __name__ == "__main__":
    main()
