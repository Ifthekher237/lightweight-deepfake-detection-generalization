# Phase 3 — Claude Temporal Model Results

## Training Distribution
Original training sequence distribution:
- Fake: 717
- Real: 239

Balanced training distribution:
- Fake: 239
- Real: 239

## Temporal Model Result
The Claude-generated balanced temporal training script produced the best temporal result so far, but still performed substantially worse than the spatial-only baseline.

## Epoch Results

### Epoch 1
- Train Loss: 0.6957
- Train Accuracy: 0.5063
- Validation Loss: 0.7058
- Validation Accuracy: 0.3305
- Validation Precision: 0.5683
- Validation Recall: 0.4413
- Validation F1: 0.4969

### Epoch 2
- Train Loss: 0.6883
- Train Accuracy: 0.5481
- Validation Loss: 0.7509
- Validation Accuracy: 0.1506
- Validation Precision: 0.3750
- Validation Recall: 0.2011
- Validation F1: 0.2618

### Epoch 3
- Train Loss: 0.6699
- Train Accuracy: 0.5983
- Validation Loss: 0.9357
- Validation Accuracy: 0.1464
- Validation Precision: 0.3529
- Validation Recall: 0.1676
- Validation F1: 0.2273

### Epoch 4
- Train Loss: 0.6437
- Train Accuracy: 0.6297
- Validation Loss: 1.1552
- Validation Accuracy: 0.1715
- Validation Precision: 0.4059
- Validation Recall: 0.2291
- Validation F1: 0.2929

### Epoch 5
- Train Loss: 0.6482
- Train Accuracy: 0.6025
- Validation Loss: 1.0278
- Validation Accuracy: 0.2259
- Validation Precision: 0.4737
- Validation Recall: 0.3017
- Validation F1: 0.3686

### Epoch 6
- Train Loss: 0.6011
- Train Accuracy: 0.6862
- Validation Loss: 1.3679
- Validation Accuracy: 0.1715
- Validation Precision: 0.4059
- Validation Recall: 0.2291
- Validation F1: 0.2929

### Epoch 7
- Train Loss: 0.5885
- Train Accuracy: 0.6736
- Validation Loss: 1.3289
- Validation Accuracy: 0.2218
- Validation Precision: 0.4690
- Validation Recall: 0.2961
- Validation F1: 0.3630

### Epoch 8
- Train Loss: 0.5560
- Train Accuracy: 0.6904
- Validation Loss: 1.5792
- Validation Accuracy: 0.1715
- Validation Precision: 0.4059
- Validation Recall: 0.2291
- Validation F1: 0.2929

### Epoch 9
- Train Loss: 0.5218
- Train Accuracy: 0.7134
- Validation Loss: 1.8914
- Validation Accuracy: 0.2050
- Validation Precision: 0.4495
- Validation Recall: 0.2737
- Validation F1: 0.3403

### Epoch 10
- Train Loss: 0.4779
- Train Accuracy: 0.7259
- Validation Loss: 1.8751
- Validation Accuracy: 0.2259
- Validation Precision: 0.4737
- Validation Recall: 0.3017
- Validation F1: 0.3686

## Best Temporal Result
- Best Validation Accuracy: 0.3305
- Best Validation F1: 0.4969

## Interpretation
Balanced downsampling improved temporal model training compared with earlier temporal attempts, but the spatial-temporal approach still remained significantly weaker than the MobileNetV3 spatial baseline.

## Research Meaning
This suggests that under the current dataset size, sequence construction, and architecture, lightweight temporal modeling with LSTM does not provide sufficient benefit over a strong frame-level baseline.