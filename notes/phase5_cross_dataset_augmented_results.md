# Phase 5 — Cross-Dataset Evaluation of Augmented Baseline (FF++ → Celeb-DF)

## Test Dataset
- Dataset: Celeb-DF v2
- Total frames: 15225
- Real frames: 5262
- Fake frames: 9963

## Results

- Test Loss: 1.4488
- Test Accuracy: 0.4762
- Precision: 0.6591
- Recall: 0.4132
- F1-Score: 0.5080

## Classification Report

Real:
- Precision: 0.35
- Recall: 0.60
- F1: 0.44

Fake:
- Precision: 0.66
- Recall: 0.41
- F1: 0.51

## Interpretation
The augmented MobileNetV3 baseline achieved substantially better cross-dataset performance on Celeb-DF compared with the original baseline. This suggests that stronger robustness-oriented augmentation helps reduce domain shift between FaceForensics++ and Celeb-DF.

## Comparison with Original Baseline
Original cross-dataset baseline:
- Accuracy: 0.3712
- F1: 0.2511

Augmented cross-dataset baseline:
- Accuracy: 0.4762
- F1: 0.5080

## Key Finding
Although cross-dataset performance remains much lower than in-dataset validation performance, augmentation significantly improved generalization to unseen deepfake data.

## Research Meaning
This result suggests that simple robustness-focused augmentation is more effective than lightweight temporal extensions in improving generalization under the current project setup.