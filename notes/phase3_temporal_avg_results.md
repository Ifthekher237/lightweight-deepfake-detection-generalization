# Phase 3 — Temporal Average Feature Model Results

## Training Distribution
Original training sequence distribution:
- Fake: 717
- Real: 239

Balanced training distribution:
- Fake: 239
- Real: 239

## Model
- Pretrained MobileNetV3-Small as frame-level feature extractor
- Frame features averaged across sequence
- Small MLP classification head
- No LSTM

## Epoch Results

### Epoch 1
- Train Loss: 0.6920
- Train Accuracy: 0.5397
- Validation Loss: 0.7079
- Validation Accuracy: 0.1464
- Validation Precision: 0.3239
- Validation Recall: 0.1285
- Validation F1: 0.1840

### Epoch 2
- Train Loss: 0.6882
- Train Accuracy: 0.5607
- Validation Loss: 0.7302
- Validation Accuracy: 0.1590
- Validation Precision: 0.3382
- Validation Recall: 0.1285
- Validation F1: 0.1862

### Epoch 3
- Train Loss: 0.6872
- Train Accuracy: 0.5460
- Validation Loss: 0.7270
- Validation Accuracy: 0.2762
- Validation Precision: 0.5238
- Validation Recall: 0.3687
- Validation F1: 0.4328

### Epoch 4
- Train Loss: 0.6844
- Train Accuracy: 0.5460
- Validation Loss: 0.7486
- Validation Accuracy: 0.1757
- Validation Precision: 0.4100
- Validation Recall: 0.2291
- Validation F1: 0.2939

### Epoch 5
- Train Loss: 0.6787
- Train Accuracy: 0.5732
- Validation Loss: 0.7446
- Validation Accuracy: 0.3180
- Validation Precision: 0.5588
- Validation Recall: 0.4246
- Validation F1: 0.4825

### Epoch 6
- Train Loss: 0.6753
- Train Accuracy: 0.5753
- Validation Loss: 0.8420
- Validation Accuracy: 0.1506
- Validation Precision: 0.3333
- Validation Recall: 0.1341
- Validation F1: 0.1912

### Epoch 7
- Train Loss: 0.6679
- Train Accuracy: 0.5795
- Validation Loss: 0.8390
- Validation Accuracy: 0.1715
- Validation Precision: 0.4059
- Validation Recall: 0.2291
- Validation F1: 0.2929

### Epoch 8
- Train Loss: 0.6659
- Train Accuracy: 0.6276
- Validation Loss: 0.8851
- Validation Accuracy: 0.1674
- Validation Precision: 0.3913
- Validation Recall: 0.2011
- Validation F1: 0.2657

### Epoch 9
- Train Loss: 0.6523
- Train Accuracy: 0.6192
- Validation Loss: 0.9485
- Validation Accuracy: 0.1799
- Validation Precision: 0.4045
- Validation Recall: 0.2011
- Validation F1: 0.2687

### Epoch 10
- Train Loss: 0.6492
- Train Accuracy: 0.6172
- Validation Loss: 1.0196
- Validation Accuracy: 0.1548
- Validation Precision: 0.3506
- Validation Recall: 0.1508
- Validation F1: 0.2109

## Best Result
- Best Validation Accuracy: 0.3180
- Best Validation F1: 0.4825

## Interpretation
The sequence-level feature averaging model improved over some earlier temporal attempts, but it still remained substantially weaker than the frame-level MobileNetV3 baseline.

## Research Meaning
Since both LSTM-based and simple feature-averaging temporal models failed to outperform the spatial baseline, the current evidence suggests that frame-level artifacts dominate detection performance in this FF++ subset and setup.