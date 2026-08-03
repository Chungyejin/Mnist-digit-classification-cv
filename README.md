# 🔢 AI 기반 숫자 인식 모델 성능 비교 및 데이터 증강 효과 연구
> **LeNet-5 vs SVM Benchmarking with Data Augmentation Pipeline for Water Meter Digit Recognition**

[![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)](https://www.python.org/)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-2.x-orange.svg)](https://www.tensorflow.org/)
[![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-1.0+-green.svg)](https://scikit-learn.org/)

---

## 📌 1. Project Overview (연구 및 프로젝트 개요)

본 연구는 **AI 기반 수도계량기 숫자 인식 시스템**의 정확도를 극대화하기 위해 수행되었습니다. 
기존의 전통적인 의사결정나무(J48) 방식이 지닌 2D 공간 특징 포착 한계를 극복하고자, 2D 공간 피처 추출에 특화된 CNN 아키텍처인 **LeNet-5**와 고차원 경계 분류에 강한 **SVM(Support Vector Machine)**을 비교 대상으로 선정하여 성능을 검증했습니다.

또한, 실환경에서 발생할 수 있는 노이즈 및 다양한 필기체 변형에 대응하기 위해 **데이터 증강(Data Augmentation)** 파이프라인을 구축하고, 모델별 일반화 성능 및 오분류 패턴을 정량적으로 분석했습니다.

---

## 🛠 2. Tech Stack & Tools (기술 스택)

- **Language**: Python 3.x
- **Deep Learning / ML Frameworks**: TensorFlow / Keras, Scikit-Learn
- **Data Preprocessing & Augmentation**: OpenCV, NumPy, ImageDataGenerator
- **Visualization**: Matplotlib, Seaborn (Confusion Matrix Plotting)
- **Data Exploration Tool**: Weka (초기 Decision Tree / J48 분석)

---

## 🔬 3. Methodology (연구 방법론)

### 3.1. Datasets & Preprocessing
- **Dataset**: MNIST Handwritten Digit Dataset (70,000 samples / 28x28 grayscale)
- **Preprocessing**: 
  - 픽셀 값 정규화 (Pixel Normalization: `[0, 255] → [0.0, 1.0]`)
  - Label One-hot Encoding
- **Data Augmentation**:
  - 학습 데이터의 20%에 대해 변형 적용
  - 적용 기법: Random Rotation (±10°), Zoom Range (0.9~1.1), Shear Transformation (전단), Elastic Distortion

### 3.2. Model Architecture & Selection Logic
1. **Decision Tree (J48)**: Baseline 탐색 용도 (이미지의 고차원 공간 특징 표현 한계 확인)
2. **SVM (Support Vector Machine)**: RBF 커널 기반의 전통적 고성능 머신러닝 분류기
3. **LeNet-5 (CNN)**: 2D Spatial Feature 추출에 최적화된 딥러닝 畳込 neural network

---

## 📊 4. Quantitative Results & Evaluation (정량적 성과)

### 4.1. Accuracy Performance Comparison

| Model | Original Data Accuracy | Augmented Data Accuracy | Performance Gain |
| :--- | :---: | :---: | :---: |
| **LeNet-5 (CNN)** | **98.78%** | **98.87%** | **+0.09%p (최고 성능)** |
| **SVM (RBF Kernel)** | 97.92% | 98.17% | +0.25%p |

- **주요 인사이트**: 
  1. Data Augmentation 적용 시 두 모델 모두 일반화 능력이 향상되어 테스트 정확도가 상승했습니다.
  2. LeNet-5는 2D spatial feature map을 직접 학습하여 SVM 대비 뛰어난 특징 추출 능력을 입증했습니다.

### 4.2. Error Analysis (Confusion Matrix Analysis)
- **주요 오분류 패턴**: 시각적/구조적 유사성이 높은 **'3', '5', '8'** 숫자 간 상호 오분류 발생.
- **분석 원인**: 
  - 곡선 필기 패턴의 유사성 및 ambiguous(모호한) 특징
  - 데이터 증강을 통해 해당 숫자들의 변형 패턴 학습을 강화함으로써 오분류율을 효과적으로 감소시킴.

---

## 📂 5. Directory Structure (프로젝트 구조)

```text
├── data/                  # Data directory (MNIST / Preprocessed)
├── notebooks/             # Jupyter Notebooks for EDA & Analysis
│   ├── 01_eda_and_j48_weka.ipynb
│   ├── 02_svm_baseline_and_aug.ipynb
│   └── 03_lenet5_architecture_and_eval.ipynb
├── src/                   # Source code
│   ├── preprocess.py      # Data loader & Augmentation pipeline
│   ├── models.py          # LeNet-5 architecture & SVM model builder
│   └── evaluate.py        # Metrics & Confusion Matrix generator
├── reports/               # Final Research Reports & Slides
├── README.md
└── requirements.txt

```
## 🚀 6. Quick Start (실행 방법)
# 1. Repository Clone
git clone [https://github.com/](https://github.com/)<your-username>/digit-recognition-lenet-vs-svm.git
cd digit-recognition-lenet-vs-svm

# 2. Virtual Environment Setup & Dependencies Installation
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
pip install -r requirements.txt

# 3. Run Training & Evaluation Script
python src/evaluate.py

## 📜 7. Citation & Acknowledgement
Project: PIBIC / CNPq Project - PUCPR (Pontifícia Universidade Católica do Paraná)

Advisor: Prof. Dr. Edson Emilio Scalabrin

Author: Yejin Chung
