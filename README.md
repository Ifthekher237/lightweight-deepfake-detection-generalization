# Lightweight Deepfake Detection Under Cross-Dataset Distribution Shift

This repository presents an independent research study on **lightweight deepfake detection** using **MobileNetV3-Small**, with a strong focus on **cross-dataset robustness and real-world generalization under domain shift**.

The project investigates how a compact vision model behaves when trained on **FaceForensics++ (FF++)** and evaluated on **Celeb-DF v2**, highlighting the challenge of **distribution shift in practical deployment scenarios**.

This work includes:

- full preprocessing pipeline
- baseline and augmented training
- temporal modeling experiments
- cross-dataset evaluation
- inference benchmarking
- live / saved video demo
- complete conference-style manuscript
- plots, metrics, and trained checkpoints

This repository is designed as a **research portfolio project** demonstrating independent experimental design, implementation, evaluation, and scientific reporting.

---

## Research Objective

The primary objective of this work is to answer:

> **How well can a lightweight deepfake detector generalize across datasets?**

Many deepfake detection models achieve high validation performance within the same dataset but fail under real-world distribution shift.

This study focuses on:

- **in-distribution validation**
- **cross-dataset failure analysis**
- **robustness improvement through augmentation**
- **temporal modeling comparison**
- **deployment feasibility**

---

## Dataset

### Training Dataset
**FaceForensics++ (FF++)**
- 50 real videos
- 150 fake videos

Extracted frames:
- 1499 real
- 4496 fake

---

### Cross-Dataset Evaluation
**Celeb-DF v2**
- total frames: **15225**
- real: **5262**
- fake: **9963**

---

## Models Evaluated

### 1. MobileNetV3-Small Baseline
Lightweight CNN baseline trained on FF++.

---

### 2. Augmented Baseline
Robustness-oriented augmentation pipeline including:

- horizontal flip
- color jitter
- blur
- brightness / contrast perturbation

---

### 3. Temporal Models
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

This demonstrates strong dataset-specific overfitting.

---

### Augmentation significantly improved robustness
The stronger augmentation pipeline improved cross-dataset performance to:

- **47.62% accuracy**
- **0.5080 F1**

This is the strongest result of the study.

---

### Temporal models did not outperform augmentation
Under the current setup, temporal models did not outperform the augmented spatial baseline.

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

## Conference Paper

The complete conference-style manuscript is included in the `paper/` folder.

**Paper Title:**  
*Lightweight Deepfake Detection under Cross-Dataset Distribution Shift: An Empirical Study of Robustness, Generalization, and Edge Deployment*

**Location:**  
`paper/deepfake_detection_research_paper.pdf`

The paper includes:

- methodology
- experiments
- cross-dataset robustness analysis
- augmentation study
- temporal comparison
- deployment benchmarking

---

## Project Structure

```text
lightweight-deepfake-detection-generalization/
│
├── scripts/
├── models/
├── results/
│   ├── metrics/
│   └── plots/
├── notes/
├── demo/
├── sample_data/
├── paper/
│   └── deepfake_detection_research_paper.pdf
├── README.md
├── requirements.txt
└── .gitignore