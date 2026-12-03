<div align="center">

# 딥슬립 · 호흡음 분석 API

**10초 수면 호흡음을 분류하고 사용자별 일일 리포트에 누적하는 FastAPI 서버**

![Python](https://img.shields.io/badge/Python-3776AB?style=flat-square&logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-009688?style=flat-square&logo=fastapi&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow-YAMNet-FF6F00?style=flat-square&logo=tensorflow&logoColor=white)
![MySQL](https://img.shields.io/badge/MySQL-4479A1?style=flat-square&logo=mysql&logoColor=white)

[추론 파이프라인](#추론-파이프라인) · [모델 실험](#모델-실험) · [주요 API](#주요-api) · [로컬 실행](#로컬-실행) · [프론트엔드 저장소 ↗](https://github.com/jykang712/PSG_audio_front)

</div>

---

## 프로젝트 소개

딥슬립은 **디지털스마트부산 7기 슬립세이프랩**이 개발한 수면 호흡음 분석 프로젝트입니다. 이 저장소의 서버는 브라우저에서 수집한 WAV를 분류하고 MySQL에 사용자별·날짜별 분석 결과를 누적합니다. React 앱은 이 집계를 조회해 호흡 유형 차트와 AHI 추정치의 주간 추세를 표시합니다.

## 추론 파이프라인

```mermaid
flowchart TD
    A["10초 WAV 업로드"]
    B["모노 변환 및 16 kHz 리샘플링"]
    C["YAMNet log-Mel 스펙트로그램"]
    D["시간축 평균과 입력 형태 변환"]
    E["Keras 4클래스 분류"]
    F["날짜별 호흡 유형 건수 누적"]
    G["최신 분류 결과 반환"]
    A --> B --> C --> D --> E
    E --> F
    E --> G
```

1. `POST /upload-audio`에서 사용자 ID와 WAV 파일을 받습니다.
2. TensorFlow로 WAV를 단일 채널로 읽고, 필요한 경우 NumPy의 선형 보간으로 16 kHz에 맞춥니다.
3. YAMNet 스펙트로그램의 시간축을 평균해 64개 특징으로 요약한 뒤 `(1, 64, 1)`로 변환해 [`best_model.keras`](./backend/models/best_model.keras)에 전달합니다. YAMNet은 첫 요청에서 불러와 재사용합니다.
4. 분류 결과를 `sleep_report`에 누적하고 최신 라벨과 모델 출력값을 프론트엔드에 반환합니다.

| 라벨 | 분류 유형 |
| --- | --- |
| 0 | 정상 호흡 |
| 1 | 저호흡 |
| 2 | 혼합성 무호흡 |
| 3 | 폐쇄성 무호흡 |

## 모델 실험

보고서에 따르면 Kaggle의 **PSG-Audio Apnea Audio Dataset**에서 정제한 EDF 오디오와 RML 주석을 활용했습니다. 16 kHz로 리샘플링한 뒤 10초 단위로 데이터를 구성하고, Mel 스펙트로그램 이미지, YAMNet 임베딩, YAMNet 스펙트로그램, 노이즈 제거 파형 이미지를 비교했습니다. 중추성 무호흡은 표본 제약을 고려해 현재 서버의 모델 클래스에서 제외했습니다.

| 보고서의 실험 | 테스트 정확도 | 테스트 손실 |
| --- | ---: | ---: |
| YAMNet 스펙트로그램 Stage 3 | 63.25% | 0.8838 |
| Keras Tuner 적용 후 최종 실험 | **66.43%** | **0.8579** |

Keras Tuner로 Conv1D 필터와 커널 크기, 잔차 블록 수, 드롭아웃 등을 탐색했습니다. 정확도는 이전 Stage 3 결과보다 **3.18%p** 높았습니다. 표의 수치는 보고서의 분류 실험 결과이며, 앱이 표시하는 AHI 추정치의 정확도를 측정한 값은 아닙니다.

## 주요 API

| 메서드 | 경로 | 역할 |
| --- | --- | --- |
| GET | `/health` | 서버 상태 확인 |
| POST | `/api/signup` · `/api/login` | 회원가입 및 로그인 |
| GET · PUT | `/api/users/{user_id}/profile` | 프로필 조회·수정 |
| POST | `/api/user-setting` | 첫 로그인 이후 수면 설정 저장 |
| GET · PUT | `/api/users/{user_id}/settings` | 사용자 설정 조회·수정 |
| PUT | `/api/users/{user_id}/sleep-schedule` | 취침·기상 시각 수정 |
| POST | `/upload-audio?user_id=...` | multipart WAV 업로드, 추론 및 일별 집계 갱신 |
| GET | `/predict?user_id=...&date=YYYY-MM-DD` | 날짜별 집계 조회. 날짜를 생략하면 오늘 기록 조회 |

`/predict`는 저장된 분석 시간과 분류 유형별 건수를 반환합니다. AHI 추정치는 이 값을 이용해 프론트엔드에서 계산합니다.

## 데이터 저장

| 테이블 | 역할 |
| --- | --- |
| `user` | 계정 프로필, bcrypt 비밀번호 해시, 초기 설정 완료 상태 |
| `user_setting` | 사용자별 취침·기상 시각 및 알림 설정 |
| `sleep_report` | 날짜별 분석 시작·종료 시각, 분석 시간, 호흡 유형별 청크 건수 |

`sleep_report`는 `(user_id, report_date)`를 기준으로 하루에 한 행을 유지합니다. 같은 날 추가 청크가 들어오면 해당 유형의 건수와 분석 시간을 갱신합니다. 서버는 WAV를 `recordings/`에 저장하며, 정상 호흡으로 분류된 파일은 처리 후 삭제합니다. 그 외 유형의 파일은 로컬에 남으므로 개발·시연에는 테스트용 오디오를 사용하세요.

## 로컬 실행

Python 3.11과 MySQL을 준비합니다. 아래는 Windows PowerShell 기준입니다.

```powershell
git clone https://github.com/jykang712/PSG_audio_back.git
cd PSG_audio_back/backend
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install fastapi uvicorn python-multipart email-validator "passlib[bcrypt]" "bcrypt<4.1" numpy tensorflow tensorflow-hub pymysql
```

1. MySQL에 데이터베이스와 위 세 테이블을 준비합니다. 현재 저장소에는 DB 초기화 SQL이 없으므로 보고서의 스키마와 [`main.py`](./backend/main.py)의 쿼리를 기준으로 구성합니다. 날짜 집계는 MySQL의 `CURDATE()`를 사용하며 코드에서는 서버 시간대를 KST로 가정합니다.
2. [`main.py`](./backend/main.py)의 `get_db_connection()`을 로컬 DB에 맞게 설정합니다. `TFHUB_CACHE_DIR`의 기본 경로는 Windows용이므로 현재 환경에서 쓸 수 있는 경로인지 확인합니다.
3. 모델 상대 경로가 해석되도록 `PSG_audio_back/backend`에서 실행합니다. 첫 오디오 분석 시 YAMNet이 캐시에 없다면 TensorFlow Hub에 연결해야 합니다.

```powershell
.\.venv\Scripts\python.exe -m uvicorn main:app --host 127.0.0.1 --port 8000
```

[Swagger UI](http://127.0.0.1:8000/docs)에서 API를 확인하고, [프론트엔드](https://github.com/jykang712/PSG_audio_front)를 연결합니다.

## 프로젝트 기여

팀에서 **오디오 전처리·모델링, FastAPI 백엔드 구축, 프론트엔드와 백엔드 연동**을 맡았습니다. 학습 모델에 맞는 입력 형태로 오디오를 변환하고, WAV 업로드에서 추론과 일별 리포트 갱신까지 연결했습니다.

