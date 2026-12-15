"""건강보험심사평가원 '사용정보 통계'(msupUserInfoService1.2) 수집기.

지원 오퍼레이션 (모두 '...별 상병별 사용량 목록조회'):
    cmpn  : getCmpnSickList1.2      성분(gnlNmCd)
    meft  : getMeftDivSickList1.2   약효분류군(meftDivNo)
    atc3  : getAtcStp3SickList1.2   ATC 3단계(atcStep3Cd)
    atc4  : getAtcStp4SickList1.2   ATC 4단계(atcStep4Cd)

인증키: 환경변수 HIRA_SERVICE_KEY, 없으면 api/.servicekey 파일(한 줄).

파이썬에서:
    from api.hira_msup import fetch_month, collect
    df = fetch_month("meft", "117", "202001")                 # 한 달 전체(페이지 자동 순회)
    collect("atc4", ["A02AA", "A02BC"], "201801", "202412",   # 여러 코드×여러 달, 월별 파일 저장
            out_dir="data/raw/msup/atc4", workers=4)
    collect("atc4", out_dir="data/raw/msup/atc4", retry_failed=True)  # failures.csv에 남은 것만

명령행에서:
    python api/hira_msup.py meft 117 118 --start 201801 --end 202412 --out data/raw/msup/meft --workers 4
    python api/hira_msup.py meft --out data/raw/msup/meft --retry-failed

수집 흐름 (collect):
    1차: (코드, 달) 작업을 workers개 스레드로 동시에 받는다. 동시 요청 수는 Throttle이 조절해서
         서버 오류 99가 이어지면 줄이고, 성공이 이어지면 workers까지 다시 늘린다.
    재수집: 실패한 작업만 모아 retry_wait초 쉰 뒤 동시 요청 수를 절반으로 줄여 다시 받는다(retry_rounds번).
    마무리: 끝까지 실패한 작업만 failures.csv에 남긴다(없으면 파일 삭제).
         받은 행 수가 totalCount와 다른 달은 '*.mismatch.parquet'로 저장해 다음 실행에서 다시 받는다.
"""
from __future__ import annotations

import argparse
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

BASE_URL = "https://apis.data.go.kr/B551182/msupUserInfoService1.2"

# 이름 -> (오퍼레이션 경로, 코드 파라미터 이름)
ENDPOINTS: dict[str, tuple[str, str]] = {
    "cmpn": ("getCmpnSickList1.2", "gnlNmCd"),
    "meft": ("getMeftDivSickList1.2", "meftDivNo"),
    "atc3": ("getAtcStp3SickList1.2", "atcStep3Cd"),
    "atc4": ("getAtcStp4SickList1.2", "atcStep4Cd"),
}

INSUP_TP = {"0": "전체", "4": "건강보험", "5": "의료급여", "7": "보훈"}
CPMD_PRSC_TP = {"01": "조제기준", "02": "처방기준"}

MAX_ROWS = 5000  # 확인한 페이지당 최대 건수


class HiraApiError(RuntimeError):
    pass


@dataclass
class Page:
    result_code: str
    result_msg: str
    total_count: int
    items: list[dict]


class Throttle:
    """동시 요청 수 조절기. 요청마다 acquire/release, 결과를 report로 알린다.

    서버 오류 99가 down_after번 이어지면 한도를 1 줄이고(최소 1),
    성공이 up_after번 이어지면 1 늘린다(최대 max_workers).
    """

    def __init__(self, max_workers: int, down_after: int = 3, up_after: int = 20, verbose: bool = True):
        self.max = max(1, max_workers)
        self.limit = self.max
        self.active = 0
        self.down_after, self.up_after = down_after, up_after
        self.err_streak = self.ok_streak = 0
        self.verbose = verbose
        self.cv = threading.Condition()

    def acquire(self) -> None:
        with self.cv:
            while self.active >= self.limit:
                self.cv.wait()
            self.active += 1

    def release(self) -> None:
        with self.cv:
            self.active -= 1
            self.cv.notify_all()

    def report(self, ok: bool) -> None:
        with self.cv:
            if ok:
                self.ok_streak += 1
                self.err_streak = 0
                if self.ok_streak >= self.up_after and self.limit < self.max:
                    self.limit += 1
                    self.ok_streak = 0
                    self._log()
                    self.cv.notify_all()
            else:
                self.err_streak += 1
                self.ok_streak = 0
                if self.err_streak >= self.down_after and self.limit > 1:
                    self.limit -= 1
                    self.err_streak = 0
                    self._log()

    def _log(self) -> None:
        if self.verbose:
            print(f"  [동시 요청 한도 -> {self.limit}]", flush=True)


def load_service_key() -> str:
    key = os.environ.get("HIRA_SERVICE_KEY")
    if key:
        return key.strip()
    path = Path(__file__).with_name(".servicekey")
    if path.exists():
        return path.read_text().strip()
    raise HiraApiError("인증키가 없습니다: HIRA_SERVICE_KEY 환경변수나 api/.servicekey 파일을 두세요.")


def _parse(xml_bytes: bytes) -> Page:
    root = ET.fromstring(xml_bytes)
    # 게이트웨이 오류는 <OpenAPI_ServiceResponse> 형식으로 온다
    code = root.findtext(".//resultCode") or root.findtext(".//returnReasonCode") or ""
    msg = root.findtext(".//resultMsg") or root.findtext(".//returnAuthMsg") or ""
    total = int(root.findtext(".//totalCount") or 0)
    items = [{c.tag: (c.text or "") for c in it} for it in root.iter("item")]
    return Page(code, msg, total, items)


def fetch_page(
    endpoint: str,
    code: str,
    diag_ym: str,
    *,
    page_no: int = 1,
    num_rows: int = MAX_ROWS,
    insup_tp: str = "0",
    cpmd_prsc_tp: str = "01",
    service_key: str | None = None,
    retries: int = 8,
    backoff: float = 1.5,
    timeout: float = 60,
    raw_sink: list | None = None,
    throttle: Throttle | None = None,
) -> Page:
    """한 페이지 요청. 서버 일시 오류(resultCode 99, HTTP/네트워크 오류)는 재시도한다."""
    op, code_param = ENDPOINTS[endpoint]
    params = {
        "serviceKey": service_key or load_service_key(),
        "numOfRows": num_rows,
        "pageNo": page_no,
        "diagYm": diag_ym,
        code_param: code,
        "insupTp": insup_tp,
        "cpmdPrscTp": cpmd_prsc_tp,
    }
    url = f"{BASE_URL}/{op}?{urllib.parse.urlencode(params)}"
    last = ""
    for attempt in range(retries):
        if throttle:
            throttle.acquire()
        ok = False
        try:
            with urllib.request.urlopen(url, timeout=timeout) as r:
                body = r.read()
            page = _parse(body)
            ok = page.result_code == "00"
            if ok:
                if raw_sink is not None:
                    raw_sink.append(body)
                return page
            last = f"resultCode={page.result_code} {page.result_msg[:120]}"
            if page.result_code != "99":  # 99(서버 자원 부족) 외에는 재시도해도 같은 결과
                break
        except (urllib.error.URLError, TimeoutError, ET.ParseError, ConnectionError, OSError) as e:
            last = repr(e)
        finally:
            if throttle:
                throttle.release()
                throttle.report(ok)
        time.sleep(backoff * (attempt + 1))
    raise HiraApiError(f"{endpoint} {code} {diag_ym} p{page_no}: {last}")


def fetch_month(
    endpoint: str,
    code: str,
    diag_ym: str,
    *,
    insup_tp: str = "0",
    cpmd_prsc_tp: str = "01",
    num_rows: int = MAX_ROWS,
    service_key: str | None = None,
    raw_sink: list | None = None,
    throttle: Throttle | None = None,
) -> pd.DataFrame:
    """한 코드·한 달의 전체 행(모든 페이지)을 DataFrame으로 돌려준다.

    반환 DataFrame의 attrs['total_count']에 서버가 알려준 전체 건수가 들어간다.
    """
    kw = dict(insup_tp=insup_tp, cpmd_prsc_tp=cpmd_prsc_tp, num_rows=num_rows,
              service_key=service_key, raw_sink=raw_sink, throttle=throttle)
    first = fetch_page(endpoint, code, diag_ym, page_no=1, **kw)
    items = list(first.items)
    n_pages = -(-first.total_count // num_rows) if first.total_count else 1
    for p in range(2, n_pages + 1):
        items += fetch_page(endpoint, code, diag_ym, page_no=p, **kw).items
    df = pd.DataFrame(items)
    for col in ("msupUseAmt", "totUseQty"):
        if col in df:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    if not df.empty:
        df["cpmdPrscTp"] = cpmd_prsc_tp
        df["reqInsupTp"] = insup_tp
    df.attrs["total_count"] = first.total_count
    return df


def month_range(start: str, end: str) -> list[str]:
    """'201801', '201803' -> ['201801', '201802', '201803']"""
    return [p.strftime("%Y%m") for p in pd.period_range(pd.Period(start, "M"), pd.Period(end, "M"), freq="M")]


FAILURES = "failures.csv"


def _file(out: Path, endpoint: str, code: str, ym: str, insup_tp: str, cpmd_prsc_tp: str) -> Path:
    return out / f"{endpoint}_{code}_{ym}_{insup_tp}_{cpmd_prsc_tp}.parquet"


def _mismatch(fp: Path) -> Path:
    return fp.with_name(fp.stem + ".mismatch.parquet")


def read_failures(out_dir: str | Path, endpoint: str | None = None) -> list[tuple[str, str]]:
    """failures.csv의 (코드, 년월) 목록."""
    fp = Path(out_dir) / FAILURES
    if not fp.exists():
        return []
    f = pd.read_csv(fp, dtype=str)
    if endpoint:
        f = f[f["endpoint"] == endpoint]
    return list(dict.fromkeys(zip(f["code"], f["diagYm"])))


def _run_pass(endpoint, tasks, *, out, key, insup_tp, cpmd_prsc_tp, workers, verbose):
    """작업 목록을 병렬로 한 번 받는다 -> (성공 DataFrame dict, 실패 dict)."""
    throttle = Throttle(workers, verbose=verbose)
    done: dict[tuple[str, str], pd.DataFrame] = {}
    failed: dict[tuple[str, str], str] = {}
    n = len(tasks)

    def job(code, ym):
        return fetch_month(endpoint, code, ym, insup_tp=insup_tp, cpmd_prsc_tp=cpmd_prsc_tp,
                           service_key=key, throttle=throttle)

    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(job, c, ym): (c, ym) for c, ym in tasks}
        for k, fut in enumerate(as_completed(futs), 1):
            code, ym = futs[fut]
            try:
                df = fut.result()
            except Exception as e:  # HiraApiError 및 예상 못 한 오류 모두 재수집 대상으로
                failed[(code, ym)] = str(e)[:300]
                if verbose:
                    print(f"[{k}/{n}] 실패 {code} {ym}: {str(e)[:120]}", flush=True)
                continue
            total = df.attrs["total_count"]
            if out:
                fp = _file(out, endpoint, code, ym, insup_tp, cpmd_prsc_tp)
                if len(df) == total:
                    df.to_parquet(fp, index=False)
                    _mismatch(fp).unlink(missing_ok=True)
                else:
                    df.to_parquet(_mismatch(fp), index=False)  # 정상 파일 이름이 아니므로 다음에 다시 받음
            if len(df) != total:
                failed[(code, ym)] = f"건수 불일치 {len(df)} != {total}"
            else:
                done[(code, ym)] = df
            if verbose:
                mark = "" if len(df) == total else f"  (건수 불일치: totalCount {total})"
                print(f"[{k}/{n}] {endpoint} {code} {ym}: {len(df)}행{mark}", flush=True)
    return done, failed


def collect(
    endpoint: str,
    codes: list[str] | None = None,
    start: str | None = None,
    end: str | None = None,
    *,
    out_dir: str | Path | None = None,
    tasks: list[tuple[str, str]] | None = None,
    retry_failed: bool = False,
    insup_tp: str = "0",
    cpmd_prsc_tp: str = "01",
    skip_existing: bool = True,
    workers: int = 4,
    retry_rounds: int = 2,
    retry_wait: float = 60,
    verbose: bool = True,
) -> pd.DataFrame | None:
    """여러 (코드, 달)을 병렬 수집하고 실패분은 따로 모아 다시 받는다.

    받을 대상(셋 중 하나):
      codes + start + end  : 코드 × 달 전체
      tasks                : [(코드, 'YYYYMM'), ...] 직접 지정
      retry_failed=True    : out_dir/failures.csv에 남은 것만

    out_dir를 주면 '{endpoint}_{code}_{yyyymm}_{insup}_{cpmd}.parquet'로 한 달씩 저장하고, 이미 있는
    파일은 건너뛴다(skip_existing). 끝까지 실패한 작업은 failures.csv(endpoint, code, diagYm, insupTp,
    cpmdPrscTp, error)로 남기고, 실패가 없으면 그 파일을 지운다.
    out_dir가 없으면 받은 것을 합친 DataFrame을 돌려준다(실패 목록은 attrs['failures']).
    """
    out = Path(out_dir) if out_dir else None
    if out:
        out.mkdir(parents=True, exist_ok=True)
    if retry_failed:
        if not out:
            raise ValueError("retry_failed에는 out_dir가 필요합니다.")
        tasks = read_failures(out, endpoint)
    elif tasks is None:
        if not (codes and start and end):
            raise ValueError("codes·start·end, tasks, retry_failed 중 하나를 주세요.")
        tasks = [(c, ym) for c in codes for ym in month_range(start, end)]
    if out and skip_existing:
        tasks = [t for t in tasks if not _file(out, endpoint, *t, insup_tp, cpmd_prsc_tp).exists()]

    key = load_service_key()
    kw = dict(out=out, key=key, insup_tp=insup_tp, cpmd_prsc_tp=cpmd_prsc_tp, verbose=verbose)
    if verbose:
        print(f"{endpoint}: 받을 작업 {len(tasks)}개 (동시 {workers})", flush=True)
    done, failed = _run_pass(endpoint, tasks, workers=workers, **kw) if tasks else ({}, {})

    w = workers
    for r in range(1, retry_rounds + 1):
        if not failed:
            break
        w = max(1, w // 2)
        if verbose:
            print(f"재수집 {r}회차: {len(failed)}개, {retry_wait:.0f}초 뒤 동시 {w}", flush=True)
        time.sleep(retry_wait)
        d2, failed = _run_pass(endpoint, list(failed), workers=w, **kw)
        done.update(d2)

    fail_df = pd.DataFrame(
        [{"endpoint": endpoint, "code": c, "diagYm": ym, "insupTp": insup_tp,
          "cpmdPrscTp": cpmd_prsc_tp, "error": e} for (c, ym), e in sorted(failed.items())],
        columns=["endpoint", "code", "diagYm", "insupTp", "cpmdPrscTp", "error"])
    if out:
        fp = out / FAILURES
        # 다른 오퍼레이션·조건의 실패 기록은 그대로 둔다
        keep = pd.read_csv(fp, dtype=str) if fp.exists() else fail_df.iloc[0:0]
        if len(keep):
            same = (keep["endpoint"] == endpoint) & (keep.get("insupTp", insup_tp) == insup_tp) \
                   & (keep.get("cpmdPrscTp", cpmd_prsc_tp) == cpmd_prsc_tp)
            keep = keep[~same]
        allf = pd.concat([keep, fail_df], ignore_index=True)
        if len(allf):
            allf.to_csv(fp, index=False, encoding="utf-8-sig")
        else:
            fp.unlink(missing_ok=True)
    if verbose:
        print(f"끝: 성공 {len(done)}개, 최종 실패 {len(failed)}개", flush=True)
    if out:
        return None
    res = pd.concat(done.values(), ignore_index=True) if done else pd.DataFrame()
    res.attrs["failures"] = fail_df
    return res


def main() -> None:
    ap = argparse.ArgumentParser(description="심평원 사용정보 통계(상병별 사용량) 수집")
    ap.add_argument("endpoint", choices=list(ENDPOINTS))
    ap.add_argument("codes", nargs="*", help="성분코드/약효분류군/ATC 코드(여러 개 가능)")
    ap.add_argument("--codes-file", help="코드 목록 파일(한 줄에 하나)")
    ap.add_argument("--start", default="201801")
    ap.add_argument("--end", help="마지막 진료년월 YYYYMM")
    ap.add_argument("--out", required=True, help="월별 parquet 저장 폴더")
    ap.add_argument("--insup", default="0", choices=list(INSUP_TP))
    ap.add_argument("--cpmd", default="01", choices=list(CPMD_PRSC_TP))
    ap.add_argument("--workers", type=int, default=4, help="최대 동시 요청 수")
    ap.add_argument("--retry-rounds", type=int, default=2, help="실패분 재수집 횟수")
    ap.add_argument("--retry-wait", type=float, default=60, help="재수집 전 대기(초)")
    ap.add_argument("--retry-failed", action="store_true", help="failures.csv에 남은 것만 다시 받기")
    ap.add_argument("--no-skip", action="store_true", help="이미 있는 파일도 다시 받기")
    a = ap.parse_args()
    codes = list(a.codes)
    if a.codes_file:
        codes += [l.strip() for l in Path(a.codes_file).read_text().splitlines() if l.strip()]
    if not a.retry_failed and not (codes and a.end):
        ap.error("코드와 --end를 주거나 --retry-failed를 쓰세요.")
    collect(a.endpoint, codes, a.start, a.end, out_dir=a.out, retry_failed=a.retry_failed,
            insup_tp=a.insup, cpmd_prsc_tp=a.cpmd, skip_existing=not a.no_skip,
            workers=a.workers, retry_rounds=a.retry_rounds, retry_wait=a.retry_wait)


if __name__ == "__main__":
    main()
