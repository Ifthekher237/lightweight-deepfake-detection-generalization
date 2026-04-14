# Lightweight Deepfake Detection Under Cross-Dataset Distribution Shift

This project presents an independent research study on **lightweight deepfake detection** using **MobileNetV3-Small**, with a strong focus on **cross-dataset generalization under domain shift**.

The work investigates how a compact vision model performs when trained on **FaceForensics++ (FF++)** and evaluated on **Celeb-DF v2**, highlighting the challenge of **real-world robustness** beyond in-distribution validation.

The project includes:

- full data preprocessing pipeline
- baseline model training
- stronger augmentation-based training
- temporal modeling experiments
- cross-dataset evaluation
- inference benchmarking
- live demo / saved video inference
- manuscript, plots, metrics, and checkpoints

This repository is intended as a **research portfolio project** demonstrating independent experimental design, implementation, and analysis.

---

## Research Objective

The main objective of this work is to investigate:

> **How well does a lightweight deepfake detector generalize across datasets?**

While many models report strong validation performance within the same dataset, real-world deployment often involves **distribution shift**.

This study specifically evaluates:

- **in-distribution performance**
- **cross-dataset failure**
- **robustness improvement through augmentation**
- **temporal modeling effectiveness**

---

## Dataset

### Training Dataset
- **FaceForensics++ (FF++)**
- 50 real videos
- 150 fake videos
- extracted frames:
  - 1499 real
  - 4496 fake

### Cross-Dataset Evaluation
- **Celeb-DF v2**
- total frames: **15225**
  - 5262 real
  - 9963 fake

---

## Models Evaluated

### 1) MobileNetV3-Small Baseline
Lightweight CNN baseline trained on FF++.

### 2) Augmented Baseline
Stronger robustness-oriented augmentation pipeline including:
- horizontal flip
- color jitter
- blur
- brightness and contrast perturbation

### 3) Temporal Models
Two temporal experiments were conducted:
- MobileNetV3 + LSTM
- temporal average feature model

---

## Final Results

| Model | Validation Accuracy | Validation F1 | Cross-Dataset Accuracy | Cross-Dataset F1 |
|---|---:|---:|---:|---:|
| Baseline | 0.9558 | 0.9707 | 0.3712 | 0.2511 |
| Augmented Baseline | 0.9458 | 0.9639 | **0.4762** | **0.5080** |
| Temporal LSTM | 0.3305 | 0.4969 | - | - |
| Temporal Avg | 0.3180 | 0.4825 | - | - |

---

## Key Findings

### Strong in-distribution performance
The baseline model achieved:

- **95.58% validation accuracy**
- **0.9707 F1**

on FF++.

---

### Severe cross-dataset degradation
When evaluated on Celeb-DF v2:

- accuracy dropped to **37.12%**
- F1 dropped to **0.2511**

This demonstrates the challenge of **dataset-specific overfitting**.

---

### Augmentation significantly improved robustness
The stronger augmentation pipeline improved cross-dataset results to:

- **47.62% accuracy**
- **0.5080 F1**

This is the strongest result of the study.

---

### Temporal models did not outperform augmentation
Under the current experimental setup, temporal methods did not improve performance over the stronger augmented baseline.

This highlights the importance of robust spatial generalization.

---

## Inference Benchmark

The best augmented baseline model was benchmarked on CPU.

### Performance
- Model size: **5.92 MB**
- Parameters: **1,518,881**
- Average latency: **10.839 ms**
- Throughput: **92.26 FPS**

This demonstrates practical feasibility for **real-time lightweight deployment**.

---

## Project Structure

```text
DeepFake Project/
│
├── scripts/
├── models/
├── results/
│   ├── metrics/
│   └── plots/
├── notes/
├── demo/
├── sample_data/
├── paper.pdf
├── README.md
└── requirements.txt