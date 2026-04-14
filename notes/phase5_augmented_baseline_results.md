# Phase 5 — Augmented MobileNetV3 Baseline Results

## Objective
Train the same MobileNetV3-Small baseline architecture with stronger augmentation to test whether robustness-oriented training improves cross-dataset generalization.

## Training Setup
- Model: MobileNetV3-Small
- Same architecture as original baseline
- Same train/validation CSVs
- Stronger train-time augmentation
- BCEWithLogitsLoss with class weighting

## Training Distribution
- Fake: 3597
- Real: 1199

## Epoch Results

### Epoch 1
- Train Loss: 0.3486
- Train Accuracy: 0.5288
- Validation Loss: 0.3478
- Validation Accuracy: 0.5104
- Validation Precision: 0.7557
- Validation Recall: 0.5128
- Validation F1: 0.6110

### Epoch 2
- Train Loss: 0.3352
- Train Accuracy: 0.5565
- Validation Loss: 0.3119
- Validation Accuracy: 0.5847
- Validation Precision: 0.8639
- Validation Recall: 0.5295
- Validation F1: 0.6566

### Epoch 3
- Train Loss: 0.2928
- Train Accuracy: 0.6810
- Validation Loss: 0.2414
- Validation Accuracy: 0.7715
- Validation Precision: 0.8991
- Validation Recall: 0.7831
- Validation F1: 0.8371

### Epoch 4
- Train Loss: 0.2333
- Train Accuracy: 0.7404
- Validation Loss: 0.1892
- Validation Accuracy: 0.8190
- Validation Precision: 0.9241
- Validation Recall: 0.8265
- Validation F1: 0.8726

### Epoch 5
- Train Loss: 0.1868
- Train Accuracy: 0.8034
- Validation Loss: 0.1361
- Validation Accuracy: 0.8941
- Validation Precision: 0.9367
- Validation Recall: 0.9210
- Validation F1: 0.9288

### Epoch 6
- Train Loss: 0.1525
- Train Accuracy: 0.8528
- Validation Loss: 0.0962
- Validation Accuracy: 0.9324
- Validation Precision: 0.9524
- Validation Recall: 0.9577
- Validation F1: 0.9551

### Epoch 7
- Train Loss: 0.1299
- Train Accuracy: 0.8766
- Validation Loss: 0.0901
- Validation Accuracy: 0.9208
- Validation Precision: 0.9653
- Validation Recall: 0.9277
- Validation F1: 0.9461

### Epoch 8
- Train Loss: 0.1143
- Train Accuracy: 0.8864
- Validation Loss: 0.0878
- Validation Accuracy: 0.9458
- Validation Precision: 0.9613
- Validation Recall: 0.9666
- Validation F1: 0.9639

## Best Result
- Best Validation Accuracy: 0.9458
- Best Validation F1: 0.9639

## Interpretation
The augmented baseline remained strong on the FF++ validation set, with only a small drop compared with the original baseline. This suggests that the stronger augmentation did not significantly damage in-dataset performance and may still improve robustness on cross-dataset evaluation.