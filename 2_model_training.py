import argparse
import csv
import json
import logging
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from torch import nn


SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_DATASET_DIR = SCRIPT_DIR / "video_features" / "PRL"
DEFAULT_MODELS = (
    "videomae",
    "videomae_v2",
    "timesformer",
    "vivit",
    "uniformer",
)
METRICS = (
    "accuracy",
    "precision",
    "recall",
    "specificity",
    "f1",
    "balanced_accuracy",
    "roc_auc",
    "average_precision",
)

#TODO: was not integratl part early

def build_class_text_prototypes(text_features, labels, leave_one_out=False):
    class_ids = np.array([0, 1])
    class_counts = np.bincount(labels, minlength=len(class_ids))

    if np.any(class_counts == 0):
        raise ValueError(
            "Text prototypes require training samples from both classes."
        )

    if leave_one_out and np.any(class_counts < 2):
        raise ValueError(
            "Leave-one-out text prototypes require at least two samples per class."
        )

    class_sums = np.stack([
        text_features[labels == class_id].sum(axis=0)
        for class_id in class_ids
    ])

    class_means = class_sums / class_counts[:, None]

    if not leave_one_out:
        return class_means

    prototypes = np.broadcast_to(
        class_means,
        (len(labels), *class_means.shape),
    ).copy()

    for index, label in enumerate(labels):
        prototypes[index, label] = (
            class_sums[label] - text_features[index]
        ) / (class_counts[label] - 1)

    return prototypes
# TODO: remove these after ablations

def parse_args():
    parser = argparse.ArgumentParser(
        description="Evaluate concatenated text/video embeddings with CV."
    )
    parser.add_argument(
        "--dataset-dir",
        type=Path,
        default=DEFAULT_DATASET_DIR,
        help="Directory containing dataset_features.csv and embedding folders.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_DATASET_DIR / "linear_probe_results",
        help="Directory where metrics, predictions, and plots are written.",
    )
    parser.add_argument(
        "--models",
        nargs="+",
        choices=DEFAULT_MODELS,
        default=list(DEFAULT_MODELS),
        help="Video embedding models to evaluate alongside text.",
    )
    parser.add_argument(
        "--groups-csv",
        type=Path,
        help="Optional CSV with video_id,group_id for group-held-out CV.",
    )
    parser.add_argument(
        "--ablations",
        action="store_true",
        help="Also evaluate text-only and video-only baselines.",
    )
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument(
        "--projection-dim",
        type=int,
        default= 16, # 32, #64, # was 128
        help="Learned projection width for each modality.",
    )
    parser.add_argument(
        "--hidden-dim",
        type=int,
        default=8, #16, # was 32
        help="Width of the classifier hidden layer after concatenation.",
    )
    parser.add_argument("--dropout", type=float, default=0.8)
    parser.add_argument(
        "--l1",
        type=float,
        default=1e-3,
        help="L1 penalty coefficient applied to network weights.",
    )
    parser.add_argument(
        "--weight-decay",
        type=float,
        default=1e-3,
        help="AdamW L2 weight-decay coefficient.",
    )
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def read_metadata(csv_path):
    if not csv_path.is_file():
        raise FileNotFoundError(f"Dataset CSV not found: {csv_path}")

    with csv_path.open(newline="", encoding="utf-8-sig") as file:
        reader = csv.DictReader(file)
        required = {"video_id", "label"}
        missing_columns = required - set(reader.fieldnames or ())
        if missing_columns:
            raise ValueError(
                f"{csv_path} is missing columns: "
                f"{', '.join(sorted(missing_columns))}"
            )

        rows = []
        seen_ids = set()
        for row_number, row in enumerate(reader, start=2):
            try:
                video_id = str(int(row["video_id"]))
                label = int(row["label"])
            except (TypeError, ValueError) as error:
                raise ValueError(
                    f"Invalid video_id or label on CSV row {row_number}."
                ) from error

            if video_id in seen_ids:
                raise ValueError(f"Duplicate video_id in {csv_path}: {video_id}")
            if label not in (0, 1):
                raise ValueError(
                    f"Expected binary labels 0/1; row {row_number} has {label}."
                )

            seen_ids.add(video_id)
            rows.append({"video_id": video_id, "label": label})

    if not rows:
        raise ValueError(f"No labeled videos found in {csv_path}")
    return rows


def read_group_mapping(csv_path):
    if not csv_path.is_file():
        raise FileNotFoundError(f"Group mapping CSV not found: {csv_path}")

    with csv_path.open(newline="", encoding="utf-8-sig") as file:
        reader = csv.DictReader(file)
        required = {"video_id", "group_id"}
        missing_columns = required - set(reader.fieldnames or ())
        if missing_columns:
            raise ValueError(
                f"{csv_path} is missing columns: "
                f"{', '.join(sorted(missing_columns))}"
            )

        groups = {}
        for row_number, row in enumerate(reader, start=2):
            try:
                video_id = str(int(row["video_id"]))
            except (TypeError, ValueError) as error:
                raise ValueError(
                    f"Invalid video_id on group CSV row {row_number}."
                ) from error
            group_id = (row["group_id"] or "").strip()
            if not group_id:
                raise ValueError(
                    f"Missing group_id on group CSV row {row_number}."
                )
            if video_id in groups:
                raise ValueError(
                    f"Duplicate video_id in group mapping CSV: {video_id}"
                )
            groups[video_id] = group_id

    if not groups:
        raise ValueError(f"No group assignments found in {csv_path}")
    return groups


def align_complete_rows(rows, dataset_dir, model_names):
    complete_rows = []
    excluded_rows = []
    for row in rows:
        video_id = row["video_id"]
        required_paths = [
            dataset_dir / "text" / f"{video_id}.npy",
            *(
                dataset_dir / model_name / f"{video_id}.npy"
                for model_name in model_names
            ),
        ]
        missing_paths = [str(path) for path in required_paths if not path.is_file()]
        if missing_paths:
            excluded_rows.append(
                {
                    "video_id": video_id,
                    "label": row["label"],
                    "reason": "missing_embedding",
                    "missing_paths": ";".join(missing_paths),
                }
            )
        else:
            complete_rows.append(row)

    if excluded_rows:
        logging.warning(
            "Excluding %d/%d rows with missing embeddings; see excluded_videos.csv.",
            len(excluded_rows),
            len(rows),
        )
    if not complete_rows:
        raise ValueError(
            f"No rows have all required embeddings under {dataset_dir}"
        )
    return complete_rows, excluded_rows


def load_embedding_matrix(dataset_dir, folder_name, rows):
    vectors = []
    expected_shape = None
    for row in rows:
        path = dataset_dir / folder_name / f"{row['video_id']}.npy"
        vector = np.asarray(np.load(path, allow_pickle=False), dtype=np.float32)
        vector = vector.reshape(-1)
        if vector.size == 0 or not np.isfinite(vector).all():
            raise ValueError(f"Invalid embedding values in {path}")
        if expected_shape is None:
            expected_shape = vector.shape
        elif vector.shape != expected_shape:
            raise ValueError(
                f"Inconsistent embedding dimensions in {folder_name}: "
                f"{path} has {vector.shape}, expected {expected_shape}."
            )
        vectors.append(vector)
    return np.stack(vectors)


class ProjectionClassifier(nn.Module):
    """Project each input modality, concatenate, and classify."""

    def __init__(self, feature_dims, projection_dim, hidden_dim, dropout):
        super().__init__()
        self.projections = nn.ModuleList(
            nn.Linear(feature_dim, projection_dim)
            for feature_dim in feature_dims
        )
        self.projection_dropout = nn.Dropout(dropout)
        self.classifier = nn.Sequential(
            nn.Linear(projection_dim * len(feature_dims), hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, *modalities):
        projected = [
            self.projection_dropout(torch.relu(layer(features)))
            for layer, features in zip(self.projections, modalities)
        ]
        return self.classifier(torch.cat(projected, dim=1)).squeeze(1)


def scale_modalities(train_matrices, test_matrices):
    train_scaled = []
    test_scaled = []
    for train_features, test_features in zip(train_matrices, test_matrices):
        scaler = StandardScaler()
        train_scaled.append(scaler.fit_transform(train_features))
        test_scaled.append(scaler.transform(test_features))
    return train_scaled, test_scaled


def train_fold(
    train_matrices,
    test_matrices,
    train_labels,
    args,
    fold,
):
    train_scaled, test_scaled = scale_modalities(train_matrices, test_matrices)
    train_tensors = [
        torch.from_numpy(features.astype(np.float32, copy=False))
        for features in train_scaled
    ]
    test_tensors = [
        torch.from_numpy(features.astype(np.float32, copy=False))
        for features in test_scaled
    ]
    targets = torch.from_numpy(train_labels.astype(np.float32, copy=False))

    torch.manual_seed(args.seed + fold)
    model = ProjectionClassifier(
        [features.shape[1] for features in train_tensors],
        args.projection_dim,
        args.hidden_dim,
        args.dropout,
    )
    positive_count = int(train_labels.sum())
    negative_count = len(train_labels) - positive_count
    criterion = nn.BCEWithLogitsLoss(
        pos_weight=torch.tensor(negative_count / positive_count)
    )
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.learning_rate,
        weight_decay=args.weight_decay,
    )

    model.train()
    for _ in range(args.epochs):
        permutation = torch.randperm(len(targets))
        for start in range(0, len(permutation), args.batch_size):
            batch_indices = permutation[start:start + args.batch_size]
            batch_modalities = [
                features[batch_indices] for features in train_tensors
            ]
            optimizer.zero_grad(set_to_none=True)
            logits = model(*batch_modalities)
            loss = criterion(logits, targets[batch_indices])
            if args.l1:
                l1_penalty = sum(
                    parameter.abs().sum()
                    for name, parameter in model.named_parameters()
                    if name.endswith("weight")
                )
                loss = loss + args.l1 * l1_penalty
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()

    model.eval()
    with torch.inference_mode():
        logits = model(*test_tensors)
        probabilities = torch.sigmoid(logits).numpy()
    return probabilities


def calculate_metrics(y_true, probabilities):
    predictions = (probabilities >= 0.5).astype(np.int64)
    tn, fp, fn, tp = confusion_matrix(
        y_true,
        predictions,
        labels=[0, 1],
    ).ravel()
    metrics = {
        "accuracy": accuracy_score(y_true, predictions),
        "precision": precision_score(y_true, predictions, zero_division=0),
        "recall": recall_score(y_true, predictions, zero_division=0),
        "specificity": tn / (tn + fp) if tn + fp else 0.0,
        "f1": f1_score(y_true, predictions, zero_division=0),
        "balanced_accuracy": balanced_accuracy_score(y_true, predictions),
        "roc_auc": roc_auc_score(y_true, probabilities),
        "average_precision": average_precision_score(y_true, probabilities),
    }
    return metrics, predictions


def make_cv_splits(features, labels, groups, args, model_name):
    if groups is None:
        class_counts = np.bincount(labels, minlength=2)
        if class_counts.min() < args.folds:
            raise ValueError(
                f"{model_name} cannot use {args.folds}-fold stratified CV: "
                f"class counts are {class_counts.tolist()}."
            )
        splitter = StratifiedKFold(
            n_splits=args.folds,
            shuffle=True,
            random_state=args.seed,
        )
        return list(splitter.split(features, labels))

    group_count = len(np.unique(groups))
    if group_count < args.folds:
        raise ValueError(
            f"{model_name} needs at least {args.folds} distinct groups, "
            f"but the mapping contains {group_count}."
        )
    splitter = StratifiedGroupKFold(
        n_splits=args.folds,
        shuffle=True,
        random_state=args.seed,
    )
    splits = list(splitter.split(features, labels, groups))
    for fold, (train_indices, test_indices) in enumerate(splits, start=1):
        if set(groups[train_indices]) & set(groups[test_indices]):
            raise RuntimeError(f"Group leakage detected in fold {fold}.")
        if np.unique(labels[train_indices]).size != 2:
            raise ValueError(
                f"Group split fold {fold} has only one class in training data."
            )
        if np.unique(labels[test_indices]).size != 2:
            raise ValueError(
                f"Group split fold {fold} has only one class in test data; "
                "adjust group assignments or the number of folds."
            )
    return splits


def evaluate_model(
    model_name,
    feature_matrices,
    labels,
    video_ids,
    args,
    groups=None,
):
    splits = make_cv_splits(
        feature_matrices[0],
        labels,
        groups,
        args,
        model_name,
    )
    fold_metrics = []
    predictions = []
    confusion_rows = []
    roc_rows = []
    pr_rows = []

    for fold, (train_indices, test_indices) in enumerate(
        splits,
        start=1,
    ):
        probabilities = train_fold(
            [features[train_indices] for features in feature_matrices],
            [features[test_indices] for features in feature_matrices],
            labels[train_indices],
            args,
            fold,
        )

        y_true = labels[test_indices]
        metrics, y_pred = calculate_metrics(y_true, probabilities)
        tn, fp, fn, tp = confusion_matrix(
            y_true,
            y_pred,
            labels=[0, 1],
        ).ravel()
        fold_metrics.append(
            {
                "model": model_name,
                "fold": fold,
                "n_train": len(train_indices),
                "n_test": len(test_indices),
                **metrics,
            }
        )
        confusion_rows.append(
            {
                "model": model_name,
                "fold": fold,
                "tn": int(tn),
                "fp": int(fp),
                "fn": int(fn),
                "tp": int(tp),
            }
        )
        for index, truth, probability, prediction in zip(
            test_indices,
            y_true,
            probabilities,
            y_pred,
        ):
            predictions.append(
                {
                    "model": model_name,
                    "video_id": video_ids[index],
                    "fold": fold,
                    "label": int(truth),
                    "probability": float(probability),
                    "prediction": int(prediction),
                }
            )

        fpr, tpr, roc_thresholds = roc_curve(y_true, probabilities)
        for fpr_value, tpr_value, threshold in zip(
            fpr,
            tpr,
            roc_thresholds,
        ):
            roc_rows.append(
                {
                    "model": model_name,
                    "fold": fold,
                    "fpr": float(fpr_value),
                    "tpr": float(tpr_value),
                    "threshold": float(threshold),
                }
            )

        precision, recall, pr_thresholds = precision_recall_curve(
            y_true,
            probabilities,
        )
        for index, (precision_value, recall_value) in enumerate(
            zip(precision, recall)
        ):
            threshold = (
                float(pr_thresholds[index])
                if index < len(pr_thresholds)
                else ""
            )
            pr_rows.append(
                {
                    "model": model_name,
                    "fold": fold,
                    "precision": float(precision_value),
                    "recall": float(recall_value),
                    "threshold": threshold,
                }
            )

        logging.info(
            "%s fold %d/%d: accuracy=%.3f ROC-AUC=%.3f AP=%.3f",
            model_name,
            fold,
            args.folds,
            metrics["accuracy"],
            metrics["roc_auc"],
            metrics["average_precision"],
        )

    return fold_metrics, predictions, confusion_rows, roc_rows, pr_rows


def write_csv(path, fieldnames, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def summarize_metrics(fold_metrics):
    summaries = []
    for model_name in dict.fromkeys(row["model"] for row in fold_metrics):
        model_rows = [row for row in fold_metrics if row["model"] == model_name]
        summary = {"model": model_name}
        for metric in METRICS:
            values = np.asarray([row[metric] for row in model_rows])
            summary[f"{metric}_mean"] = float(values.mean())
            summary[f"{metric}_std"] = float(values.std(ddof=1))
        summaries.append(summary)
    return summaries


def plot_results(output_dir, fold_metrics, predictions, confusion_rows, roc_rows, pr_rows):
    figures_dir = output_dir / "figures"
    model_names = list(dict.fromkeys(row["model"] for row in predictions))
    for model_name in model_names:
        model_dir = figures_dir / model_name
        model_dir.mkdir(parents=True, exist_ok=True)
        model_predictions = [
            row for row in predictions if row["model"] == model_name
        ]
        model_folds = [
            row for row in fold_metrics if row["model"] == model_name
        ]

        matrices = []
        for row in confusion_rows:
            if row["model"] == model_name:
                matrices.append(
                    (
                        f"Fold {row['fold']}",
                        np.asarray([[row["tn"], row["fp"]], [row["fn"], row["tp"]]]),
                    )
                )
        pooled = confusion_matrix(
            [row["label"] for row in model_predictions],
            [row["prediction"] for row in model_predictions],
            labels=[0, 1],
        )
        matrices.append(("Pooled OOF", pooled))
        fig, axes = plt.subplots(
            int(np.ceil(len(matrices) / 3)),
            3,
            figsize=(11, 7),
            squeeze=False,
        )
        axes_flat = axes.ravel()
        for axis, (title, matrix) in zip(axes_flat, matrices):
            image = axis.imshow(matrix, cmap="Blues", vmin=0)
            axis.set(
                xticks=[0, 1],
                yticks=[0, 1],
                xticklabels=["0", "1"],
                yticklabels=["0", "1"],
                xlabel="Predicted",
                ylabel="True",
                title=title,
            )
            for (row_index, col_index), value in np.ndenumerate(matrix):
                axis.text(col_index, row_index, str(value), ha="center", va="center")
        for axis in axes_flat[len(matrices):]:
            axis.axis("off")
        fig.colorbar(image, ax=axes_flat.tolist(), shrink=0.8)
        fig.suptitle(f"{model_name}: confusion matrices")
        fig.subplots_adjust(right=0.88, top=0.88, wspace=0.4, hspace=0.5)
        fig.savefig(model_dir / "confusion_matrices_cv.png", dpi=180)
        plt.close(fig)

        fig, axis = plt.subplots(figsize=(6, 5))
        mean_fpr = np.linspace(0, 1, 101)
        fold_tprs = []
        for fold in range(1, len(model_folds) + 1):
            points = [
                row for row in roc_rows
                if row["model"] == model_name and row["fold"] == fold
            ]
            fpr = np.asarray([row["fpr"] for row in points])
            tpr = np.asarray([row["tpr"] for row in points])
            fold_tprs.append(np.interp(mean_fpr, fpr, tpr))
            auc = model_folds[fold - 1]["roc_auc"]
            axis.plot(fpr, tpr, alpha=0.35, label=f"Fold {fold} (AUC={auc:.3f})")
        mean_tpr = np.mean(fold_tprs, axis=0)
        std_tpr = np.std(fold_tprs, axis=0, ddof=1)
        axis.plot(mean_fpr, mean_tpr, color="black", linewidth=2, label="Mean ROC")
        axis.fill_between(
            mean_fpr,
            np.maximum(mean_tpr - std_tpr, 0),
            np.minimum(mean_tpr + std_tpr, 1),
            color="gray",
            alpha=0.2,
            label="±1 fold SD",
        )
        axis.plot([0, 1], [0, 1], "--", color="gray")
        axis.set(
            xlabel="False positive rate",
            ylabel="True positive rate",
            title=f"{model_name}: {len(model_folds)}-fold ROC",
            xlim=(0, 1),
            ylim=(0, 1.02),
        )
        axis.legend(loc="lower right", fontsize="small")
        fig.tight_layout()
        fig.savefig(model_dir / "roc_cv.png", dpi=180)
        plt.close(fig)

        fig, axis = plt.subplots(figsize=(6, 5))
        recall_grid = np.linspace(0, 1, 101)
        fold_precisions = []
        for fold in range(1, len(model_folds) + 1):
            points = [
                row for row in pr_rows
                if row["model"] == model_name and row["fold"] == fold
            ]
            recall = np.asarray([row["recall"] for row in points])
            precision = np.asarray([row["precision"] for row in points])
            axis.plot(
                recall,
                precision,
                alpha=0.35,
                label=f"Fold {fold} (AP={model_folds[fold - 1]['average_precision']:.3f})",
            )
            fold_precisions.append(
                np.interp(recall_grid, recall[::-1], precision[::-1])
            )
        mean_precision = np.mean(fold_precisions, axis=0)
        std_precision = np.std(fold_precisions, axis=0, ddof=1)
        axis.plot(
            recall_grid,
            mean_precision,
            color="black",
            linewidth=2,
            label="Mean precision",
        )
        axis.fill_between(
            recall_grid,
            np.maximum(mean_precision - std_precision, 0),
            np.minimum(mean_precision + std_precision, 1),
            color="gray",
            alpha=0.2,
            label="±1 fold SD",
        )
        axis.set(
            xlabel="Recall",
            ylabel="Precision",
            title=f"{model_name}: {len(model_folds)}-fold precision-recall",
            xlim=(0, 1),
            ylim=(0, 1.02),
        )
        axis.legend(loc="lower left", fontsize="small")
        fig.tight_layout()
        fig.savefig(model_dir / "pr_cv.png", dpi=180)
        plt.close(fig)


def main():
    args = parse_args()
    if args.folds < 2:
        raise ValueError("--folds must be at least 2.")
    if args.projection_dim < 1:
        raise ValueError("--projection-dim must be at least 1.")
    if args.hidden_dim < 1:
        raise ValueError("--hidden-dim must be at least 1.")
    if not 0 <= args.dropout < 1:
        raise ValueError("--dropout must be in the range [0, 1).")
    if args.l1 < 0 or args.weight_decay < 0:
        raise ValueError("--l1 and --weight-decay must be non-negative.")
    if args.learning_rate <= 0:
        raise ValueError("--learning-rate must be greater than 0.")
    if args.epochs < 1 or args.batch_size < 1:
        raise ValueError("--epochs and --batch-size must be at least 1.")

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
    )
    rows = read_metadata(args.dataset_dir / "dataset_features.csv")
    rows, excluded_rows = align_complete_rows(
        rows,
        args.dataset_dir,
        args.models,
    )
    groups = None
    if args.groups_csv:
        group_mapping = read_group_mapping(args.groups_csv)
        missing_groups = [
            row["video_id"]
            for row in rows
            if row["video_id"] not in group_mapping
        ]
        if missing_groups:
            raise ValueError(
                f"Group mapping is missing {len(missing_groups)} included videos: "
                f"{', '.join(missing_groups[:10])}"
            )
        groups = np.asarray(
            [group_mapping[row["video_id"]] for row in rows],
            dtype=str,
        )
        logging.info("Using %d source/event groups.", len(np.unique(groups)))
    else:
        logging.warning(
            "No group mapping supplied: using per-video stratified CV, "
            "not source/event-held-out validation."
        )

    labels = np.asarray([row["label"] for row in rows], dtype=np.int64)
    video_ids = [row["video_id"] for row in rows]
    text_features = load_embedding_matrix(args.dataset_dir, "text", rows)
    logging.info(
        "Aligned %d videos; labels=%s; text dimensions=%d",
        len(rows),
        np.bincount(labels, minlength=2).tolist(),
        text_features.shape[1],
    )

    all_fold_metrics = []
    all_predictions = []
    all_confusion_rows = []
    all_roc_rows = []
    all_pr_rows = []

    def add_evaluation(model_name, feature_matrices):
        results = evaluate_model(
            model_name,
            feature_matrices,
            labels,
            video_ids,
            args,
            groups,
        )
        fold_metrics, predictions, confusions, roc_points, pr_points = results
        all_fold_metrics.extend(fold_metrics)
        all_predictions.extend(predictions)
        all_confusion_rows.extend(confusions)
        all_roc_rows.extend(roc_points)
        all_pr_rows.extend(pr_points)

    if args.ablations:
        logging.info("Evaluating text-only baseline")
        add_evaluation("text_only", [text_features])

    for model_name in args.models:
        video_features = load_embedding_matrix(
            args.dataset_dir,
            model_name,
            rows,
        )
        logging.info(
            "Evaluating text + %s (%d video dimensions)",
            model_name,
            video_features.shape[1],
        )
        if args.ablations:
            logging.info("Evaluating %s-only baseline", model_name)
            add_evaluation(f"{model_name}_only", [video_features])
        add_evaluation(model_name, [text_features, video_features])

    args.output_dir.mkdir(parents=True, exist_ok=True)
    with (args.output_dir / "experiment_config.json").open(
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            {
                "models": args.models,
                "folds": args.folds,
                "projection_dim_per_modality": args.projection_dim,
                "hidden_dim": args.hidden_dim,
                "dropout": args.dropout,
                "l1": args.l1,
                "weight_decay": args.weight_decay,
                "learning_rate": args.learning_rate,
                "epochs": args.epochs,
                "batch_size": args.batch_size,
                "seed": args.seed,
                "groups_csv": (
                    str(args.groups_csv) if args.groups_csv else None
                ),
                "ablations": args.ablations,
            },
            file,
            indent=2,
        )
    write_csv(
        args.output_dir / "excluded_videos.csv",
        ["video_id", "label", "reason", "missing_paths"],
        excluded_rows,
    )
    write_csv(
        args.output_dir / "fold_metrics.csv",
        ["model", "fold", "n_train", "n_test", *METRICS],
        all_fold_metrics,
    )
    write_csv(
        args.output_dir / "summary_metrics.csv",
        [
            "model",
            *(
                field
                for metric in METRICS
                for field in (f"{metric}_mean", f"{metric}_std")
            ),
        ],
        summarize_metrics(all_fold_metrics),
    )
    write_csv(
        args.output_dir / "out_of_fold_predictions.csv",
        ["model", "video_id", "fold", "label", "probability", "prediction"],
        all_predictions,
    )
    write_csv(
        args.output_dir / "confusion_matrices.csv",
        ["model", "fold", "tn", "fp", "fn", "tp"],
        all_confusion_rows,
    )
    write_csv(
        args.output_dir / "roc_curve_points.csv",
        ["model", "fold", "fpr", "tpr", "threshold"],
        all_roc_rows,
    )
    write_csv(
        args.output_dir / "pr_curve_points.csv",
        ["model", "fold", "precision", "recall", "threshold"],
        all_pr_rows,
    )
    plot_results(
        args.output_dir,
        all_fold_metrics,
        all_predictions,
        all_confusion_rows,
        all_roc_rows,
        all_pr_rows,
    )

    for row in summarize_metrics(all_fold_metrics):
        logging.info(
            "%s: accuracy=%.3f±%.3f ROC-AUC=%.3f±%.3f AP=%.3f±%.3f",
            row["model"],
            row["accuracy_mean"],
            row["accuracy_std"],
            row["roc_auc_mean"],
            row["roc_auc_std"],
            row["average_precision_mean"],
            row["average_precision_std"],
        )
    logging.info("All outputs saved under %s", args.output_dir)


if __name__ == "__main__":
    main()
