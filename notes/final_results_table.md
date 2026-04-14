# Final Results Summary

| Experiment | Dataset / Setting | Accuracy | F1 Score | Main Insight |
|---|---|---:|---:|---|
| MobileNetV3 baseline | FF++ validation | 0.9558 | 0.9707 | Strong spatial baseline |
| MobileNetV3 + LSTM | FF++ sequence validation | 0.3305 | 0.4969 | Temporal modeling did not help |
| Temporal average model | FF++ sequence validation | 0.3180 | 0.4825 | Simple sequence aggregation also did not help |
| Original baseline cross-dataset | FF++ → Celeb-DF | 0.3712 | 0.2511 | Strong domain shift, poor generalization |
| Augmented baseline cross-dataset | FF++ → Celeb-DF | 0.4762 | 0.5080 | Augmentation significantly improved generalization |