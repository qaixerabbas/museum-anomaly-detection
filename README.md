# Multimodal Video Anomaly Detection in Museum Surveillance

Code and data for our paper entitled "Multimodal Video Anomaly Detection in Museum Surveillance: A Benchmark Dataset and Cross-Modal Fusion Framework"

This project evaluates video classification using aligned video/text pairs and their precomputed embeddings. The training scripts use 5-fold cross-validation and fit feature scaling and classifiers independently inside each fold.

## Data layout

The default dataset directory is `video_features/PRL/`:

```text
video_features/PRL/
├── dataset_features.csv
├── text/
│   ├── 1.npy
│   └── ...
├── videomae/
├── videomae_v2/
├── timesformer/
├── vivit/
└── uniformer/
```

`dataset_features.csv` must contain `video_id` and binary `label` columns. Each embedding directory contains one NumPy `.npy` feature vector per video, named `<video_id>.npy`. Keep the video and text embeddings aligned by `video_id`. Text embeddings are inputs to the training scripts; the video feature extractor below does not create them.

## Project scripts

1. `1_feature_extraction.py` — extract video embeddings.
2. `2_model_training.py` — train and evaluate the multimodal model.
3. `3_ablations.py` — evaluate CMIF component and modality ablations.

## Video feature extraction

From this directory, run:

```bash
python 1_feature_extraction.py
```

The script samples frames from videos in `videos/` and extracts features using VideoMAE, VideoMAE v2, UniFormer, TimeSformer, and ViViT. Its default ID range is 1–90 and it looks for `.mp4` or `.MOV` files; the current experiment uses 90 aligned video/text pairs. It writes `.npy` vectors to `video_features/<model>/`.

The training scripts instead default to `video_features/PRL/`. To use the extracted features with that default dataset, set `OUTPUT_DIR` in `1_feature_extraction.py` to `Path("./video_features/PRL")`, or arrange the features under the dataset directory you pass with `--dataset-dir`. That directory must also contain `dataset_features.csv` and the `text/` embeddings.

## Model training and evaluation

Run the standard multimodal evaluation from this directory:

```bash
python "2_model_training.py"
```

It evaluates text and video embeddings using the configured video models (default: all five above). Add `--ablations` to include text-only and video-only baselines. For example, to evaluate only UniFormer and VideoMAE:

```bash
python "2_model_training.py" --models uniformer videomae
```

The script writes results to `video_features/PRL/linear_probe_results/` by default. Use `--dataset-dir` and `--output-dir` to change the input and output locations. Use `--groups-csv` with a CSV containing `video_id,group_id` to split folds by source/event; otherwise, it uses stratified per-video folds.

## CMIF ablations

Run the CMIF component and modality ablations with:

```bash
python 3_ablations.py
```

This evaluates full CMIF, no-difference, no-product, and simple-concatenation variants with UniFormer and VideoMAE, plus text-only and video-only CMIF controls. Results go to `video_features/PRL/CMIF_ABLATIONS_WITH_MODALITY/` by default. The script accepts the shared dataset and training options, including `--dataset-dir`, `--output-dir`, and `--groups-csv`.

Training outputs include fold and summary metrics, out-of-fold predictions, confusion matrices, curve data, plots, and an experiment configuration file.
