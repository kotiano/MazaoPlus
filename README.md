# MazaoPlus: crop pest and disease detection

Two computer-vision models for smallholder crops ("mazao" is Swahili for crops):

- **Pest classifier:** EfficientNetB0 transfer learning (ImageNet weights, top 20 layers
  fine-tuned) that sorts crop photos into 8 pest classes.
- **Maize leaf disease detector:** YOLOv8n object detection for four maize leaf conditions:
  common rust, grey leaf spot, northern leaf blight and healthy.

Each model is split into ingestion, preparation, training and evaluation stages. All eight stages
are declared in `model/dvc.yaml` with their inputs, outputs and metrics, so DVC re-runs only what
changed.

> **Status: work in progress.** The stages are written, but the single entry point (`main.py`)
> is not fully wired up yet. Data and trained weights are not committed.

## How each model is built

| Stage | Pest classifier | Disease detector |
|---|---|---|
| Ingest | Reads `train/` and `test/` image folders (one folder per class) into file and label tables | Reads bounding boxes from `Train.csv`, keeps the four maize classes and splits 75/25 **by image**, stratified by class, so boxes from one photo never land in both training and validation |
| Prepare | 224 × 224 images, EfficientNet preprocessing, augmentation (flips, rotation, zoom, brightness), 20% held out for validation | Converts the boxes to YOLO format in parallel and writes the dataset's `data.yaml` |
| Train | EfficientNetB0 plus two dense blocks (batch norm, dropout 0.3); label smoothing 0.1; early stopping, learning-rate reduction and best-model checkpointing; parameters and metrics logged to MLflow | YOLOv8n from pretrained weights, 1024 px images, up to 30 epochs with early-stopping patience 5 |
| Evaluate | Test accuracy, per-class classification report and confusion matrix | mAP@0.5, mAP@0.5:0.95, precision and recall, plus annotated prediction previews |

## Layout

```
main.py                     Entry point: --pipeline pest | disease | all, --device <GPU index> | cpu
model/dvc.yaml              The eight stages, with dependencies, outputs and metrics
model/pest_detection/       Pest classifier: data_preparation/ and model_training/
model/disease_detection/    Disease detector: data_preparation/ and model_training/
```
