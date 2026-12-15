# 공개 데이터로 의약품 수급 예측하기

블로그 연재 「공개 데이터로 의약품 수급 예측하기」(1~9부)의 수집·정제·분석·검증·시각화 코드다.
공개 자료(건보공단 의약품 사용통계, 심평원 급여목록·약가마스터, 식약처 공급부족·공급중단 보고)로
약효군·성분 단위 처방량을 예측하고, 성분 단위 공급부족을 미리 경보할 수 있는지 시험했다.

## 처음 읽는 순서

파일을 모두 읽을 필요는 없다. 아래 순서로 보면 된다.

1. **[notebooks/reproduce.ipynb](notebooks/reproduce.ipynb)**: 연재 순서대로 그림과 표가 실행 결과째 저장되어 있다. 코드를 열지 않아도 결과를 따라갈 수 있다.
2. **아래 "재현"의 단계 표**: 연재의 각 부가 어떤 스크립트에서 나오는지 보여 준다.
3. **궁금한 단계의 `src/` 파일**: 파일 이름이 `단계_하는일.py`라 표에서 바로 찾는다. 단계 공통 함수는 `stage1_common.py`, `stage2_common.py`에 있다.

`api/`(자료 수집)와 `src/data_quality*.py`(자료 점검)는 원자료를 새로 받을 때만 본다.

## 설치

Python 3.11.

```sh
python3.11 -m venv .venv
.venv/bin/python -m pip install --upgrade pip   # 오래된 pip는 일부 패키지를 소스로 빌드하려다 실패한다
.venv/bin/pip install -r requirements.txt
```

## 재현

[notebooks/reproduce.ipynb](notebooks/reproduce.ipynb)가 연재 순서대로 그림과 주요 표를 `data/processed/`의 결과에서 다시 만든다. 실행 결과가 저장되어 있어 열기만 해도 볼 수 있다.

처음부터 다시 계산하려면 노트북의 `RUN_STAGES`에 단계 이름을 넣는다. 단계별 실행 순서는 아래와 같다(`python src/<이름>.py`, 저장소 폴더에서). 1·2단계 예측은 몇 시간 걸린다.

| 단계 | 연재 | 실행 순서 |
|---|---|---|
| 0단계 자료 정리·코드 매핑 | 2부 | stage0_build_benefit → stage0_usage → stage0_mapping → stage0_diagnostics → stage0_report_tables |
| 1단계 약효군 수요 예측 | 3-1·3-2·4부 | stage1_2018 → stage1_2018_cells → stage1_2018_aux_metrics |
| 2단계 성분 예측과 계층 정합 | 5부 | stage2_data → stage2_base → stage2_lgbm → stage2_reconcile → stage2_report_tables → stage2_recon_extra |
| 3단계 공급부족 경보 | 6-1·6-2·7부 | stage3_labels → stage3_data → stage3_arimax → stage3_features → stage3_models → stage3_figures → stage3_recall_tiers |
| 정정·재시도 | 9부 | rev_r2_arimax_fill → rev_r2_demand → rev_r4_tune → rev_r4_compare → rev_r5_rescore |
| 3-2단계 9자리 코드 경보 | 8부 | stage3_2_precheck → stage3_2_features → stage3_2_models |

블로그 그림은 `src/blog_figures.py`가 그린다. 저장 폴더는 환경변수 `BLOG_IMG_DIR`로 정한다(노트북은 `notebooks/figures/`).

## 자료

원자료와 결과(`data/`, 약 2.7GB)는 저장소에 넣지 않는다.

- 출처와 받는 방법: [docs/data_catalog.md](docs/data_catalog.md)
- 열 정의: [docs/data_dictionary.md](docs/data_dictionary.md)
- 품질 점검 결과: [docs/data_quality.md](docs/data_quality.md) (`python src/data_quality.py`)
- API 수집 코드: [api/](api/README.md). 인증키는 `api/.servicekey` 또는 환경변수 `DATA_GO_KR_KEY`로 넘긴다.

## 폴더

```
src/              단계별 코드(stage*_*.py, rev_*.py), 블로그 그림(blog_figures.py), 자료 점검(data_quality*.py)
api/              공공 API 수집·점검 코드
docs/             자료 설명
notebooks/        재현 노트북
reports/figures/  3단계 그림(stage3_figures.py가 그리고 6부 그림으로 복사)
data/             원자료와 결과 (저장소에 넣지 않음)
```
