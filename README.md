# Q90 이력 관계 추천 모델

MIND-small 뉴스 클릭과 KuaiRec 2.0 영상 시청 선호를 대상으로 하는 독립 추천 모델입니다. 아이템 인코더, 사용자 이력 가중치, 기본 추천 경로와 Q90 관계 게이트를 하나의 순위 손실로 공동 학습합니다. MIND에서는 제목·요약·카테고리·하위 카테고리를 사용하고, KuaiRec에서는 관측된 영상 ID와 카테고리를 사용합니다.

Q90은 이전 FIT 참조 독자의 후보 매칭 분포에서 계산합니다. 이력쌍의 표현을 같은 참조 평균으로 중심화하고, 다른 실제 이력과의 관계로 각 이력의 양의 초과량을 조절합니다. 학습 중에는 16스텝마다 현재 인코더로 참조 표현을 다시 계산합니다. 평가 단계에서는 선택된 체크포인트의 참조 표현을 사용합니다.

## 실행

CUDA를 지원하는 PyTorch 환경과 Python 3.10 이상이 필요합니다.

```powershell
python -m pip install -r requirements.txt

# 공식 MIND-small train/dev ZIP을 각 디렉터리에 풀고 아래 경로를 지정합니다.
$env:MIND_TRAIN_DIR = 'C:/datasets/MINDsmall_train'
$env:MIND_DEV_DIR = 'C:/datasets/MINDsmall_dev'

# 공식 KuaiRec 2.0에서 학습용 열만 준비합니다.
python acquire_kuairec.py

# 각 데이터셋에서 후보 모델을 먼저, 비교 모델과 요소 제거 실험을 이어서 실행합니다.
python run_q90_e2e_queue.py
```

공식 데이터는 [MIND](https://msnews.github.io/)와 [KuaiRec 2.0](https://kuairec.com/)에서 받을 수 있습니다. 공식 KuaiRec ZIP이 이미 있다면 `KuaiRec.zip`으로 프로젝트 루트에 두고 다운로드 단계를 건너뜁니다.

## 평가 조건

- **주 실험**은 중심화 게이트, Q90 단독, 기본 추천기입니다. 세 모델은 각각 처음부터 학습합니다.
- **전체 학습 비교군**은 MIND의 NAML과 NRMS, KuaiRec의 DIN과 NeuMF입니다. 동일한 분할·FIT 순위쌍·학습 예산으로 비교하는 프로토콜 적용 구현입니다.
- **Ablation**은 중심화 없는 관계 게이트와 단일 이력 게이트입니다.
- **NAML 구조 대조**에서는 MIND의 NAML 인코더와 사용자 집계를 공유하는 Q90 단독과 중심화 Q90을 비교합니다. 두 모델은 초기 가중치부터 독립적으로 공동학습합니다.
- **동일 구조 요소 제거**는 MIND에서 NAML + 비중심화 관계와 NAML + 중심화 단일 이력을 학습하고, KuaiRec에서 DIN 구조의 Q90과 중심화 Q90을 처음부터 학습해 비교합니다.
- **KuaiRec**은 big matrix를 시간순으로 FIT/VALID로 나누고, VALID 이후 small matrix에서 평가합니다. `watch_ratio > 2`를 양성으로 고정합니다. 시점을 확인할 수 없는 행은 점수 계산과 라벨 읽기 양쪽에서 같은 기준으로 제외합니다.
- 모든 모델은 기본 5에폭을 학습합니다. 내부 VALID NDCG@10 최고 에폭을 선택하고 해당 모델의 TEST 예측을 동결한 뒤 TEST 정답을 로드합니다. 에폭당 기본 최대 60,000개의 FIT 순위쌍을 사용합니다.

실행 로그, 선택 에폭, 예측 해시와 TEST 결과는 `q90_e2e_results/`에 저장됩니다. 데이터, 가중치와 실험 결과는 배포에 포함되지 않습니다. Recommenders의 NAML/NRMS 실행 코드에 대한 라이선스는 `licenses/recommenders_LICENSE.txt`에 있습니다.

같은 NAML 중심화 체크포인트에서 게이트만 켜고 끈 점수와 활성 이력 분포를 확인할 수 있습니다.

```powershell
python diagnose_q90_e2e.py mind --naml --seed 20261208
python diagnose_q90_e2e.py kuairec --din --seed 20261208
```

학습에서만 관계 게이트를 사용하는 버전은 아래 명령으로 비교합니다. 중심화 모델을 한 번 학습하면서 게이트 켬과 끔의 VALID 최고 에폭을 각각 선택합니다. 동일 시드의 Q90 단독 학습과 기존 비교 모델도 평가합니다.

```powershell
python run_q90_e2e_queue.py --dual-selection --additional-seed 20261209 --additional-seed 20261210
```
