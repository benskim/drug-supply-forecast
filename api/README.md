# api/ 수집 코드 정리

공공데이터포털 API 두 계열을 받는 코드입니다. 모두 표준 라이브러리(urllib)와 pandas만 씁니다.

| 파일 | 하는 일 |
|---|---|
| `hira_msup.py` | 심평원 사용정보 통계: 성분·약효분류군·ATC 3/4단계별 **상병별 사용량** (월별) |
| `check_years.py` | 위 코드 점검: 2018~올해 매년 1월 + 올해 최근 달 |
| `mfds.py` | 식약처 목록 API: 공급중단, 공급부족, 행정처분, 필수의약품, 희귀의약품 성분 |
| `check_mfds.py` | 위 코드 점검: 전체 건수, 중복, 연도별 건수 |
| `mfds_shortage.py` | 3단계 라벨 원자료: 공급부족·공급중단 전체 목록 → `data/shortage/supply_{lack,stop}.parquet` |
| `.servicekey` | 인증키 한 줄 (git 제외, 권한 600) |
| `../data/api_sample/` | 점검 때 받은 표본과 점검 요약 (저장소에 넣지 않음) |

인증키는 환경변수(`HIRA_SERVICE_KEY` 또는 `DATA_GO_KR_KEY`)가 있으면 그것을, 없으면 `api/.servicekey`를 읽습니다. 두 계열 모두 같은 키로 됩니다.

---

## 1. hira_msup.py — 상병별 사용량

### 오퍼레이션

| 이름 | 오퍼레이션 | 코드 파라미터 | 예 |
|---|---|---|---|
| `cmpn` | getCmpnSickList1.2 | gnlNmCd | 100701ACH |
| `meft` | getMeftDivSickList1.2 | meftDivNo | 117 |
| `atc3` | getAtcStp3SickList1.2 | atcStep3Cd | A07B |
| `atc4` | getAtcStp4SickList1.2 | atcStep4Cd | A02AA |

공통 조건: 진료년월 `diagYm`(YYYYMM), 보험자 `insupTp`(0 전체, 4 건강보험, 5 의료급여, 7 보훈), 조제·처방 기준 `cpmdPrscTp`(01 조제, 02 처방).

응답 열: diagYm, insupTpCd, (코드, 코드명), st3SickSym·st3SickSymNm(상병 3단 코드·이름), totUseQty(사용량), msupUseAmt(금액). 코드에서 cpmdPrscTp·reqInsupTp(요청 조건)를 덧붙입니다.

### 함수 구성 (아래로 갈수록 큰 단위)

| 함수 | 단위 | 설명 |
|---|---|---|
| `fetch_page()` | 한 페이지 | 요청 1번. 서버 오류 99·네트워크 오류는 최대 8번 다시 요청(대기 1.5초, 3초, 4.5초, ...). 99 외의 오류 코드는 다시 요청해도 같으므로 바로 실패 |
| `fetch_month()` | 코드 1개 × 1달 | 페이지를 모두 돌아 한 표로. 페이지당 5000건이라 대개 1페이지. `attrs['total_count']`에 서버의 전체 건수 |
| `collect()` | 코드 여러 개 × 여러 달 | 병렬 수집, 실패분 재수집, 파일 저장 (아래) |
| `Throttle` | — | 동시 요청 수 조절기 |
| `read_failures()` | — | failures.csv의 (코드, 년월) 목록 |

### collect() 흐름

```
대상 정하기     codes × start~end  |  tasks=[(코드, 년월), ...]  |  retry_failed=True (failures.csv)
   ↓            이미 받은 파일은 빼기 (skip_existing)
1차 수집        workers개 스레드로 동시에. Throttle이 동시 요청 수를 조절
   ↓            · 오류 99가 3번 이어지면 한도 −1 (최소 1)
   ↓            · 성공이 20번 이어지면 한도 +1 (최대 workers)
재수집          실패한 작업만 모아 retry_wait초(기본 60) 쉰 뒤 동시 요청 수를 절반으로 (retry_rounds번, 기본 2)
   ↓
마무리          끝까지 실패한 작업만 failures.csv에 기록. 실패가 없으면 파일 삭제
```

- **실패로 치는 것:** 재시도 8번 끝에도 받지 못한 요청, 그리고 받은 행 수 ≠ totalCount.
- **저장 파일:** `{out}/{오퍼레이션}_{코드}_{년월}_{보험자}_{기준}.parquet` 한 달에 한 파일.
- **건수 불일치:** `*.mismatch.parquet`로 저장합니다. 정상 파일 이름이 아니라서 다음 실행에서 다시 받고, 받는 데 성공하면 지웁니다.
- **failures.csv 열:** endpoint, code, diagYm, insupTp, cpmdPrscTp, error. 다른 오퍼레이션·조건의 실패 기록은 지우지 않습니다.
- **중간에 끊겼을 때:** 같은 명령을 다시 돌리면 받은 달은 건너뜁니다.
- **out_dir를 주지 않으면:** 받은 것을 합친 DataFrame을 돌려줍니다. 실패 목록은 `attrs['failures']`에 있습니다.

### 쓰는 법

```bash
# 코드 × 기간 (동시 4)
python api/hira_msup.py meft 117 119 --start 201801 --end 202607 --out data/raw/msup/meft --workers 4
# 코드가 많으면 파일로 (한 줄에 하나)
python api/hira_msup.py atc4 --codes-file codes_atc4.txt --end 202607 --out data/raw/msup/atc4
# failures.csv에 남은 것만 다시
python api/hira_msup.py meft --out data/raw/msup/meft --retry-failed
# 처방 기준, 건강보험만
python api/hira_msup.py cmpn 100701ACH --end 202607 --out data/raw/msup/cmpn --cpmd 02 --insup 4
```

```python
from api.hira_msup import fetch_month, collect
df = fetch_month("meft", "117", "202001")      # 한 달 바로 보기
collect("atc4", ["A02AA"], "201801", "202607", out_dir="data/raw/msup/atc4", workers=4)
collect("atc4", out_dir="data/raw/msup/atc4", retry_failed=True)
```

옵션: `--workers`(최대 동시 요청, 기본 4), `--retry-rounds`(기본 2), `--retry-wait`(초, 기본 60), `--no-skip`(받은 파일도 다시).

### 주의

- **보험자 0(전체)에는 합계 행이 없습니다.** 건강보험(4)·의료급여(5)·보훈(7) 행이 따로 오므로 전체는 더해야 합니다.
- **서버 오류 99가 잦습니다.** 혼자 받으면 한 작업에 30초~1분이 걸립니다. 동시 요청을 늘리면 빨라지지만 99도 늘 수 있어서, 한도를 Throttle이 자동으로 줄입니다.
- **행이 0인 달도 성공으로 저장됩니다.** 코드가 없거나 그 달 자료가 없는 경우로, 서버가 정상 응답(00)과 전체 건수 0을 준 경우입니다. 예: 약효분류군 118.
- **자료 범위:** 2018.01~2026.07 진료분까지 확인했습니다(2026-12-07 기준).

### 점검 (check_years.py)

```bash
python api/check_years.py                 # 기본: 2018~올해 1월, 오퍼레이션별 표본 코드 1개
python api/check_years.py --month 06
```

각 오퍼레이션 × 연도의 한 달을 받아 정상 응답, 행 1건 이상, 받은 행 수 = 전체 건수를 확인하고, 올해 가장 최근 달도 찾아 점검합니다. 결과는 `sample/{오퍼레이션}_{년월}.csv`·`_p1.xml`(첫 페이지 원문)·`check_summary.csv`에 저장됩니다.

2026-12-07 점검: 네 오퍼레이션 × 2018~2026년 1월 + 2026년 7월, 40건 모두 통과.

---

## 2. mfds.py — 식약처 목록 API

### API

| 이름 | 내용 | 오퍼레이션 | 날짜 열 | 중복 판단 열 |
|---|---|---|---|---|
| `stop` | 생산·수입·공급 중단 보고 | MdcinPrdctnIncmeSuplyService2/getMdcinPrdctnIncmeSuplyList | REPORT_DATE | SUSPEND_REPORT_SEQ, ITEM_SEQ |
| `lack` | 공급부족 보고 | MdcinSuplyLackService03/getMdcinSuplyLackList01 | REPORT_DATE | SHORT_SUPPLY_REPORT_SEQ, ITEM_SEQ |
| `admin` | 행정처분 | MdcinExaathrService04/getMdcinExaathrList04 | LAST_SETTLE_DATE | ADM_DISPS_SEQ |
| `essential` | 필수의약품 | MdcEssntlItemInfoService03/getMdcEssntlItemList03 | APPOINT_DATE | (전체 열) |
| `rare` | 희귀의약품 성분 | RareDrugCpntService01/getRareDrugCpntInq01 | DSGN_YMD | RARE_DRUG_NO, DSGN_YMD, MDCT_NM, CPNT_SEQ |

새 API는 `SERVICES`에 한 줄(경로, 설명, 날짜 열, 중복 판단 열, 검색 조건)을 추가하면 됩니다.

### 방식

- 다섯 API 모두 날짜 조건 없이 **전체 목록**을 페이지로 나눠 줍니다. 첫 페이지에서 전체 건수를 받고, 나머지 페이지를 동시에 요청합니다(기본 4개).
- 페이지당 최대 500건입니다. 넘기면 오류 11을 줍니다. 다섯 개를 다 받는 데 몇 초면 됩니다.
- 응답을 `type=json`으로 받고, 값 안의 날 줄바꿈을 허용하도록 읽습니다(`strict=False`).
- 응답 형태가 `items: [...]`, `{"item": [...]}`, `[{"item": {...}}]`로 API마다 달라서 `unpack()`이 모두 풉니다.
- 서버 오류 99와 호출 한도 오류 22는 다시 요청합니다(6번). 게이트웨이 오류(키, 서비스 이름)는 바로 실패합니다.
- 값은 모두 원본 그대로 문자열로 둡니다.
- [api/mfds_shortage.py](../api/mfds_shortage.py)를 일반화한 것이며, 원래 파일은 고치지 않았습니다.

### 쓰는 법

```bash
python api/mfds.py --test stop admin                         # 1쪽 2건으로 구조 보기
python api/mfds.py stop lack admin essential rare --out data/raw/mfds          # csv + parquet
python api/mfds.py stop --out data/raw/mfds --raw            # 쪽별 원본 JSON도 저장
python api/mfds.py admin --param entp_name=한미약품 --out data/raw/mfds          # 검색 조건
```

```python
from api.mfds import fetch_all, save
df = fetch_all("admin")
save(df, "admin", "data/raw/mfds")
```

### 점검 (check_mfds.py)

```bash
python api/check_mfds.py            # 전부
python api/check_mfds.py admin rare
```

결과: `sample/mfds_{이름}.csv`, `mfds_check_summary.csv`, `mfds_check_by_year.csv`.

2026-12-07 점검: 다섯 API 모두 받은 행 수 = 전체 건수.

| API | 행 | 날짜 범위 |
|---|---|---|
| stop | 1361 | 2013.02~2026.11 |
| lack | 780 | 2012.12~2026.11 |
| admin | 533 | 2022.12~2026.12 |
| essential | 575 | 2017.06~2026.10 |
| rare | 524 | 2014.06~2026.11 |

### 주의

- **행정처분(admin)은 지금 공개 중인 처분만 줍니다.** 공개 종료일이 모두 2026-12-08 이후라서, 2018년부터의 이력은 이 API로 얻을 수 없습니다.
- **필수의약품·희귀의약품의 2023년 몰림:** 날짜가 2023년에 몰려 있습니다(453건, 383건). 일괄 재지정으로 보이므로, 이 날짜를 처음 지정된 날로 쓰면 안 됩니다.
- **희귀의약품 지정번호는 다시 쓰입니다.** 번호만으로는 행을 구분하지 못합니다.
- **공급중단 중복:** 2025000073번 보고가 서버 원본에 두 번 들어 있습니다. 수집 단계에서는 지우지 않았습니다.
- **공급부족 빈 날짜:** 보고일이 빈 행이 8건 있습니다.
