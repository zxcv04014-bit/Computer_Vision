# 한국·일본 거리 판별

거리 사진 한 장을 입력하면 한국 거리와 일본 거리의 예측 점수를 표시하는 로컬 이미지 분류 프로그램입니다. 사진은 컴퓨터에서 처리됩니다.

## 실행

- macOS에서 Python 3과 Tkinter를 사용할 수 있는 환경이라면 `사진 테스트.command`를 더블클릭합니다.
- 터미널에서 실행할 수도 있습니다. Tkinter는 OS의 Python 설치 옵션 또는 패키지 관리자로 설치할 수 있습니다.

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python test_photos.py
```

창에서 **사진 열기**를 눌러 거리 사진을 선택합니다. JPG와 PNG를 사용할 수 있습니다.

## 모델과 평가

ImageNet 사전학습 ResNet-18의 특징 추출층을 고정하고, 위키미디어 공용의 실제 거리 사진 120장(한국 60장, 일본 60장)으로 마지막 분류층을 학습했습니다.

| 학습에 쓰지 않은 도시 | 맞힌 장수 |
| --- | ---: |
| 대구 | 11/12 |
| 교토 | 10/12 |
| 전체 | 21/24 (87.5%) |

이 수치는 공개 사진 24장에 대한 결과입니다. 현장에서 새로 찍은 사진으로는 따로 평가하지 않았습니다.

[학습 데이터와 사진별 출처·라이선스](street_pilot/sources_v2.json) 및 [사진별 평가 결과](street_pilot/metrics_v2.json)를 확인할 수 있습니다. 사진 파일은 저장소에 포함하지 않습니다.

## 학습 코드

`street_pilot/collect.py`에서 위키미디어 공용의 후보를 수집합니다. 학습하려면 `sources_v2.json`의 각 사진을 출처 페이지에서 구해 `street_pilot/candidates/` 아래의 `file` 경로에 배치한 뒤 아래 명령을 실행합니다. 학습에는 ImageNet 가중치 다운로드를 위한 인터넷 연결이 필요합니다.

```bash
.venv/bin/python street_pilot/train.py --sources street_pilot/sources_v2.json --checkpoint street_pilot/resnet18_street_retrained.pt --metrics street_pilot/metrics_retrained.json
```
