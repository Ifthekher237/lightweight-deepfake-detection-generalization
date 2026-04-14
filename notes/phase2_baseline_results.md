# Phase 2 — MobileNetV3 Baseline Results

## Model
- MobileNetV3-Small
- Pretrained on ImageNet
- Binary classifier for real vs fake frames

## Dataset
- FaceForensics++ subset
- Training samples: 4796
- Validation samples: 1199

## Training Results
### Epoch 1
- Train Loss: 0.3497
- Train Accuracy: 0.5290
- Validation Loss: 0.3438
- Validation Accuracy: 0.7306
- Validation Precision: 0.7657
- Validation Recall: 0.9232
- Validation F1: 0.8371

### Epoch 2
- Train Loss: 0.3177
- Train Accuracy: 0.6299
- Validation Loss: 0.2774
- Validation Accuracy: 0.7123
- Validation Precision: 0.8957
- Validation Recall: 0.6974
- Validation F1: 0.7842

### Epoch 3
- Train Loss: 0.2250
- Train Accuracy: 0.7665
- Validation Loss: 0.1680
- Validation Accuracy: 0.9016
- Validation Precision: 0.9141
- Validation Recall: 0.9588
- Validation F1: 0.9359

### Epoch 4
- Train Loss: 0.1285
- Train Accuracy: 0.8812
- Validation Loss: 0.1412
- Validation Accuracy: 0.9124
- Validation Precision: 0.9297
- Validation Recall: 0.9555
- Validation F1: 0.9424

### Epoch 5
- Train Loss: 0.0926
- Train Accuracy: 0.9128
- Validation Loss: 0.0703
- Validation Accuracy: 0.9558
- Validation Precision: 0.9648
- Validation Recall: 0.9766
- Validation F1: 0.9707

## Best Baseline Result
- Best Validation F1: 0.9707
- Best Validation Accuracy: 0.9558

## Interpretation
The MobileNetV3 baseline performed strongly on the FaceForensics++ validation split. Performance improved consistently across epochs, with the best validation result achieved at epoch 5. This baseline establishes a strong spatial-only reference point for later comparison with the spatial-temporal model.

## Important Limitation
These results are based on validation within the same dataset distribution. They do not yet measure cross-dataset generalization.