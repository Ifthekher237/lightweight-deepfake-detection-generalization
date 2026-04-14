# Phase 1 — Dataset Pipeline Results

## Dataset Used
FaceForensics++ subset

## Downloaded Video Counts
- Real videos: 50
- Fake videos: 150

## Extracted Frame Counts
- Real frames: 1499
- Fake frames: 4496

## Frame Extraction Settings
- Frame sampling: every 10 frames
- Maximum frames per video: 30
- Resize: 224 x 224

## Train / Validation Split
### Training Set
- Fake: 3597
- Real: 1199

### Validation Set
- Fake: 899
- Real: 300

## Notes
The dataset was prepared by extracting frames from FaceForensics++ videos and organizing them into real and fake classes. Metadata CSV files were generated for reproducibility, and stratified train-validation splitting was applied to preserve label proportions.