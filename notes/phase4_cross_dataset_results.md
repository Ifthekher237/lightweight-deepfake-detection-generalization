# Phase 4 — Cross-Dataset Evaluation (FF++ → Celeb-DF)

## Test Dataset
- Dataset: Celeb-DF v2
- Total frames: 15225
- Real frames: 5262
- Fake frames: 9963

## Results

- Test Loss: 1.9994
- Test Accuracy: 0.3712
- Precision: 0.5691
- Recall: 0.1611
- F1-Score: 0.2511

## Classification Report

Real:
- Precision: 0.33
- Recall: 0.77
- F1: 0.46

Fake:
- Precision: 0.57
- Recall: 0.16
- F1: 0.25

## Key Observations

1. The model shows a strong bias toward predicting real videos.
2. Fake detection performance drops significantly on Celeb-DF.
3. Overall performance is substantially lower than on the FF++ validation set.

## Interpretation

The model trained on FaceForensics++ does not generalize well to Celeb-DF. This suggests that the model has learned dataset-specific artifacts rather than robust, generalizable deepfake features.

## Research Insight

This result highlights the domain shift problem in deepfake detection. Models trained on curated datasets such as FF++ may fail when evaluated on higher-quality or differently generated deepfakes.

## Conclusion

Cross-dataset evaluation reveals that strong performance on a single dataset does not guarantee real-world effectiveness. Generalization remains a key challenge in deepfake detection systems.