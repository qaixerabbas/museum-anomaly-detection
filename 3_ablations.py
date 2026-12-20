
"""Evaluate CMIF component ablations with fold-safe 5-fold CV.

Configurations:
    Full CMIF
    No-Difference
    No-Product
    Simple Concat
    Text-Only CMIF
    Video-Only CMIF

Video encoders:
    UniFormer
    VideoMAE

All preprocessing, projections, prototypes, and classifiers are
fitted independently within each training fold.
The single-modality controls use the same modality for both the sample and
class-prototype branches, retaining CMIF's class-wise scoring architecture.

"""

import json
import logging
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

# Reuse the original experiment pipeline without modifying it.
import train_prl_multimodal_classifier as base


ACTIVE_VARIANT = "full"
ACTIVE_MODALITY = "multimodal"

VARIANTS = {
    "full": "Full_CMIF",
    "no_difference": "No_Difference",
    "no_product": "No_Product",
    "simple_concat": "Simple_Concat",
}

VIDEO_MODELS = ["uniformer", "videomae"]


class AblationCMIFClassifier(nn.Module):
    """CMIF with independently removable interaction components."""

    def __init__(
        self,
        video_dim,
        text_dim,
        projection_dim,
        hidden_dim,
        dropout,
        variant,
    ):
        super().__init__()

        self.variant = variant

        self.video_projection = nn.Linear(video_dim, projection_dim)
        self.text_projection = nn.Linear(text_dim, projection_dim)

        # Number of retained fusion components.
        if variant == "full":
            components = 4
        elif variant in ("no_difference", "no_product"):
            components = 3
        elif variant == "simple_concat":
            components = 2
        else:
            raise ValueError(f"Unknown ablation: {variant}")

        self.layer_norm = nn.LayerNorm(components * projection_dim)
        self.fc1 = nn.Linear(components * projection_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.dropout = nn.Dropout(dropout)
        self.score = nn.Linear(hidden_dim, 1)

    def forward(self, video_features, text_prototypes):

        visual = F.normalize(
            self.video_projection(video_features), dim=-1
        )
        text = F.normalize(
            self.text_projection(text_prototypes), dim=-1
        )

        visual = visual.unsqueeze(1).expand(
            -1, text.shape[1], -1
        )

        components = [visual, text]

        if self.variant != "simple_concat":
            if self.variant != "no_difference":
                components.append(visual - text)

            if self.variant != "no_product":
                components.append(visual * text)

        fused = torch.cat(components, dim=-1)

        hidden = F.gelu(self.fc1(self.layer_norm(fused)))
        hidden = F.gelu(self.fc2(self.dropout(hidden)))

        return self.score(self.dropout(hidden)).squeeze(-1)


def ablation_train_fold(
    train_matrices,
    test_matrices,
    train_labels,
    args,
    fold,
):
    """Same fold-specific training procedure as the original CMIF."""

    train_scaled, test_scaled = base.scale_modalities(
        train_matrices, test_matrices
    )

    train_tensors = [
        torch.from_numpy(x.astype(np.float32, copy=False))
        for x in train_scaled
    ]

    test_tensors = [
        torch.from_numpy(x.astype(np.float32, copy=False))
        for x in test_scaled
    ]

    targets = torch.from_numpy(
        train_labels.astype(np.float32, copy=False)
    )

    torch.manual_seed(args.seed + fold)

    if ACTIVE_MODALITY == "multimodal":
        if len(train_scaled) != 2:
            raise ValueError(
                "Multimodal CMIF requires text and video feature matrices."
            )
        sample_train = train_tensors[1]
        sample_test = test_tensors[1]
        prototype_features = train_scaled[0]
    elif ACTIVE_MODALITY in ("text_only", "video_only"):
        if len(train_scaled) != 1:
            raise ValueError(
                f"{ACTIVE_MODALITY} CMIF requires exactly one feature matrix."
            )
        sample_train = train_tensors[0]
        sample_test = test_tensors[0]
        prototype_features = train_scaled[0]
    else:
        raise ValueError(f"Unknown modality ablation: {ACTIVE_MODALITY}")

    # Build class prototypes from training data only; training samples use LOO.
    train_class_prototypes = torch.from_numpy(
        base.build_class_text_prototypes(
            prototype_features,
            train_labels,
            leave_one_out=True,
        ).astype(np.float32, copy=False)
    )

    test_class_prototypes = base.build_class_text_prototypes(
        prototype_features,
        train_labels,
    )

    test_prototypes = torch.from_numpy(
        np.broadcast_to(
            test_class_prototypes,
            (len(sample_test), *test_class_prototypes.shape),
        ).copy().astype(np.float32, copy=False)
    )

    model = AblationCMIFClassifier(
        video_dim=sample_train.shape[1],
        text_dim=prototype_features.shape[1],
        projection_dim=args.projection_dim,
        hidden_dim=args.hidden_dim,
        dropout=args.dropout,
        variant=ACTIVE_VARIANT,
    )

    class_counts = np.bincount(train_labels, minlength=2)

    criterion = nn.CrossEntropyLoss(
        weight=torch.from_numpy(
            (len(train_labels) / (2 * class_counts)).astype(np.float32)
        )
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

            batch_indices = permutation[
                start:start + args.batch_size
            ]

            sample_batch = sample_train[batch_indices]
            prototype_batch = train_class_prototypes[batch_indices]
            target_batch = targets[batch_indices].long()

            optimizer.zero_grad(set_to_none=True)

            logits = model(sample_batch, prototype_batch)

            loss = criterion(logits, target_batch)

            if args.l1:
                l1_penalty = sum(
                    parameter.abs().sum()
                    for name, parameter in model.named_parameters()
                    if name.endswith("weight")
                )
                loss = loss + args.l1 * l1_penalty

            loss.backward()

            torch.nn.utils.clip_grad_norm_(
                model.parameters(), max_norm=5.0
            )

            optimizer.step()

    model.eval()

    with torch.inference_mode():

        logits = model(
            sample_test,
            test_prototypes,
        )

        probabilities = torch.softmax(logits, dim=1)[:, 1].numpy()

    return probabilities


def main():

    global ACTIVE_VARIANT
    global ACTIVE_MODALITY

    args = base.parse_args()

    # Restrict this experiment to the two requested encoders.
    args.models = VIDEO_MODELS

    # Keep both the original CMIF and earlier ablation results untouched.
    if "--output-dir" not in sys.argv:
        args.output_dir = args.dataset_dir / "CMIF_ABLATIONS_WITH_MODALITY"

    if args.folds < 2:
        raise ValueError("--folds must be at least 2.")

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
    )

    rows = base.read_metadata(
        args.dataset_dir / "dataset_features.csv"
    )

    rows, excluded_rows = base.align_complete_rows(
        rows,
        args.dataset_dir,
        args.models,
    )

    groups = None

    if args.groups_csv:
        group_mapping = base.read_group_mapping(args.groups_csv)

        missing_groups = [
            row["video_id"]
            for row in rows
            if row["video_id"] not in group_mapping
        ]

        if missing_groups:
            raise ValueError(
                f"Group mapping missing videos: {missing_groups[:10]}"
            )

        groups = np.asarray(
            [group_mapping[row["video_id"]] for row in rows],
            dtype=str,
        )

        logging.info(
            "Using %d source/event groups.",
            len(np.unique(groups)),
        )

    else:
        logging.warning(
            "No group mapping supplied: using per-video stratified CV."
        )

    labels = np.asarray(
        [row["label"] for row in rows],
        dtype=np.int64,
    )

    video_ids = [row["video_id"] for row in rows]

    text_features = base.load_embedding_matrix(
        args.dataset_dir,
        "text",
        rows,
    )

    all_fold_metrics = []
    all_predictions = []
    all_confusion_rows = []
    all_roc_rows = []
    all_pr_rows = []

    # Text-only CMIF uses text as both the sample and prototype modality.
    ACTIVE_VARIANT = "full"
    ACTIVE_MODALITY = "text_only"
    text_only_name = "Text_Only_CMIF"
    logging.info("\n========== %s ==========", text_only_name)
    text_only_results = base.evaluate_model(
        text_only_name,
        [text_features],
        labels,
        video_ids,
        args,
        groups,
    )
    (
        fold_metrics,
        predictions,
        confusions,
        roc_points,
        pr_points,
    ) = text_only_results
    all_fold_metrics.extend(fold_metrics)
    all_predictions.extend(predictions)
    all_confusion_rows.extend(confusions)
    all_roc_rows.extend(roc_points)
    all_pr_rows.extend(pr_points)

    base.train_fold = ablation_train_fold

    for video_model in VIDEO_MODELS:

        video_features = base.load_embedding_matrix(
            args.dataset_dir,
            video_model,
            rows,
        )

        logging.info(
            "Loaded %s: %d videos, %d dimensions",
            video_model,
            len(video_features),
            video_features.shape[1],
        )

        for variant, display_name in VARIANTS.items():

            ACTIVE_VARIANT = variant
            ACTIVE_MODALITY = "multimodal"

            experiment_name = f"{video_model}_{display_name}"

            logging.info(
                "\n========== %s ==========",
                experiment_name,
            )

            results = base.evaluate_model(
                experiment_name,
                [text_features, video_features],
                labels,
                video_ids,
                args,
                groups,
            )

            (
                fold_metrics,
                predictions,
                confusions,
                roc_points,
                pr_points,
            ) = results

            all_fold_metrics.extend(fold_metrics)
            all_predictions.extend(predictions)
            all_confusion_rows.extend(confusions)
            all_roc_rows.extend(roc_points)
            all_pr_rows.extend(pr_points)

        # Video-only CMIF uses video as both the sample and prototype modality.
        ACTIVE_VARIANT = "full"
        ACTIVE_MODALITY = "video_only"
        experiment_name = f"{video_model}_Video_Only_CMIF"
        logging.info(
            "\n========== %s ==========",
            experiment_name,
        )
        results = base.evaluate_model(
            experiment_name,
            [video_features],
            labels,
            video_ids,
            args,
            groups,
        )
        (
            fold_metrics,
            predictions,
            confusions,
            roc_points,
            pr_points,
        ) = results
        all_fold_metrics.extend(fold_metrics)
        all_predictions.extend(predictions)
        all_confusion_rows.extend(confusions)
        all_roc_rows.extend(roc_points)
        all_pr_rows.extend(pr_points)

    # Save experiment configuration.
    args.output_dir.mkdir(parents=True, exist_ok=True)

    config = {
        "models": VIDEO_MODELS,
        "ablations": list(VARIANTS.keys()),
        "modality_ablations": {
            "text_only": "Text_Only_CMIF",
            "video_only": "per video encoder",
            "prototype_source": "same modality, training fold only",
        },
        "folds": args.folds,
        "projection_dim": args.projection_dim,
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
    }

    with (args.output_dir / "experiment_config.json").open(
        "w", encoding="utf-8"
    ) as file:
        json.dump(config, file, indent=2)

    base.write_csv(
        args.output_dir / "excluded_videos.csv",
        ["video_id", "label", "reason", "missing_paths"],
        excluded_rows,
    )

    base.write_csv(
        args.output_dir / "fold_metrics.csv",
        ["model", "fold", "n_train", "n_test", *base.METRICS],
        all_fold_metrics,
    )

    summaries = base.summarize_metrics(all_fold_metrics)

    base.write_csv(
        args.output_dir / "summary_metrics.csv",
        [
            "model",
            *(
                field
                for metric in base.METRICS
                for field in (
                    f"{metric}_mean",
                    f"{metric}_std",
                )
            ),
        ],
        summaries,
    )

    base.write_csv(
        args.output_dir / "out_of_fold_predictions.csv",
        [
            "model", "video_id", "fold",
            "label", "probability", "prediction",
        ],
        all_predictions,
    )

    base.write_csv(
        args.output_dir / "confusion_matrices.csv",
        ["model", "fold", "tn", "fp", "fn", "tp"],
        all_confusion_rows,
    )

    base.write_csv(
        args.output_dir / "roc_curve_points.csv",
        ["model", "fold", "fpr", "tpr", "threshold"],
        all_roc_rows,
    )

    base.write_csv(
        args.output_dir / "pr_curve_points.csv",
        ["model", "fold", "precision", "recall", "threshold"],
        all_pr_rows,
    )

    # Reuse the original plotting implementation.
    base.plot_results(
        args.output_dir,
        all_fold_metrics,
        all_predictions,
        all_confusion_rows,
        all_roc_rows,
        all_pr_rows,
    )

    logging.info("\n========== FINAL ABLATION RESULTS ==========")

    for row in summaries:

        logging.info(
            "%s | Acc: %.3f ± %.3f | "
            "Precision: %.3f ± %.3f | "
            "Recall: %.3f ± %.3f | "
            "F1: %.3f ± %.3f | "
            "AUC: %.3f ± %.3f",
            row["model"],
            row["accuracy_mean"],
            row["accuracy_std"],
            row["precision_mean"],
            row["precision_std"],
            row["recall_mean"],
            row["recall_std"],
            row["f1_mean"],
            row["f1_std"],
            row["roc_auc_mean"],
            row["roc_auc_std"],
        )

    logging.info(
        "All ablation results saved under %s",
        args.output_dir,
    )


if __name__ == "__main__":
    main()
