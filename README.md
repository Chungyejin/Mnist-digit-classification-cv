# 🔢 AI 기반 숫자 인식 모델 성능 비교 및 데이터 증강 효과 연구

> **LeNet-5 vs SVM Benchmarking with Data Augmentation Pipeline for Water Meter Digit Recognition**

PUCPR PIBIC / CNPq 연구 프로젝트 (연구 보조로 참여)

## 요약

- **목표**: 수도계량기 숫자 인식 시스템의 정확도를 높이기 위한 모델 비교 (LeNet-5 vs SVM, 베이스라인 J48)
- **데이터**: MNIST 손글씨 숫자 (70,000장, 28×28 흑백)
- **결과**: LeNet-5 98.78% → 98.87%(증강 후), SVM 97.92% → 98.17%(증강 후). LeNet-5가 두 조건 모두 가장 높았습니다.
- **오분류**: 모양이 비슷한 **3, 5, 8** 사이에서 주로 발생했습니다.
- **해석 주의**: 모델 간·증강 전후 차이는 1%p 안팎으로 작습니다. 반복 실행과 통계 검정 없이는 우열을 단정하기 어렵습니다.

## 🙋역할

연구 보조로 참여했고, 아래를 맡았습니다.

- 기존 코드를 실행하고 모델 성능을 재현
- LeNet-5, SVM, J48과 데이터 증강 개념 학습
- **데이터 증강 파이프라인을 직접 적용** (Rotation, Zoom, Shear, Elastic Distortion)

## 📌 개요

본 연구는 AI 기반 수도계량기 숫자 인식 시스템의 정확도를 높이기 위해 수행되었습니다. 기존 J48(결정트리) 방식은 픽셀 간 2D 공간 구조를 활용하기 어렵다는 한계가 있어, 2D 공간 특징 추출에 강한 CNN 아키텍처 **LeNet-5**와 고차원 경계 분류에 강한 **SVM**(Support Vector Machine)을 비교했습니다.

또한 실환경의 노이즈와 다양한 필기 변형에 대응하기 위해 **데이터 증강(Data Augmentation)** 파이프라인을 구축하고, 모델별 일반화 성능과 오분류 패턴을 분석했습니다.

> 실험은 공개 벤치마크인 MNIST에서 수행했습니다. 실제 수도계량기 이미지에서의 성능은 이 저장소에 포함되어 있지 않습니다. ([  ]: MNIST를 쓴 이유와 실제 계량기 데이터와의 관계를 한 줄 추가)

## 🛠 기술스택

- **Language**: Python
- **Frameworks**: TensorFlow / Keras, Scikit-Learn
- **Visualization**: Matplotlib, Seaborn (Confusion Matrix)
- **Data Exploration**: Weka (J48 베이스라인 탐색)

## 🔬 3. 연구방법

### 3.1. 데이터 셋 /과정

- **Dataset**: MNIST Handwritten Digit Dataset (70,000 samples, 28×28 grayscale)
- **Preprocessing**
  - 픽셀 정규화: `[0, 255] → [0.0, 1.0]`
  - 라벨 One-hot Encoding
- **Data Augmentation**
  - 학습 데이터의 20%에 변형 적용
  - Random Rotation (±10°), Zoom (0.9~1.1), Shear, Elastic Distortion

### 3.2. 사용한 모델

| Model | 역할 | 특징 |
|---|---|---|
| Decision Tree (J48) | 베이스라인 | 이미지의 2D 공간 특징을 표현하기 어려운 한계 확인용 |
| SVM (RBF Kernel) | 전통적 ML 분류기 | 고차원 경계 분류에 강함 |
| LeNet-5 (CNN) | 딥러닝 모델 | 합성곱으로 2D 공간 특징을 직접 학습 |

## 📊 4. 결과

| Model | Original | Augmented | Δ (증강 효과) |
|---|:---:|:---:|:---:|
| **LeNet-5 (CNN)** | **98.78%** | **98.87%** | +0.09%p |
| SVM (RBF Kernel) | 97.92% | 98.17% | +0.25%p |

- LeNet-5는 증강 전후 모두 SVM보다 높았습니다(각각 +0.86%p, +0.70%p).
- 증강 후 두 모델 모두 정확도가 소폭 올랐고, 상승 폭은 SVM이 더 컸습니다.
- 위 차이는 모두 1%p 안팎의 작은 값입니다. ([  ]: 실행 횟수, 테스트셋 구성(예: MNIST 표준 60,000/10,000), SVM 하이퍼파라미터를 여기에 추가)

### 4.2. 오류

- **주요 오분류**: 형태가 비슷한 **'3', '5', '8'** 사이의 상호 오분류
- **추정 원인**: 곡선 필기 패턴이 비슷하고 특징이 모호함
- 증강이 이 숫자들의 변형 패턴 학습에 도움이 되었다고 보았습니다. ([  ]: 증강 전후 3/5/8 오분류 건수 비교를 넣으면 근거가 됩니다)

## ⚠️ 한계

- 모델 간 차이가 1%p 안팎이어서, 반복 실행과 통계 검정 없이는 우열을 단정하기 어렵습니다.
- MNIST는 깨끗한 손글씨 데이터라서, 수도계량기 이미지에서 생기는 조명·오염·각도 변화는 반영하지 못합니다.
- J48 베이스라인의 정량 결과는 이 README에 포함되어 있지 않습니다.

## 🚀 5. 실행방법

```bash
# 1. Repository Clone
git clone https://github.com/<your-username>/digit-recognition-lenet-vs-svm.git
cd digit-recognition-lenet-vs-svm

# 2. Virtual Environment & Dependencies
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt

# 3. Run Training & Evaluation
python src/evaluate.py
```

## 📜 6. 출처

- Project: PIBIC / CNPq Project, PUCPR (Pontifícia Universidade Católica do Paraná)
- Advisor: Prof. Dr. Edson Emilio Scalabrin
- Author: Yejin Chung
