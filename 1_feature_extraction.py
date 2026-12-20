
import os
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import gc
import sys
import json
import subprocess
import urllib.request
from pathlib import Path

import cv2
import gdown
import numpy as np
import torch

from PIL import Image
from transformers import (
    AutoImageProcessor,
    AutoModel,
    AutoConfig,
    VivitImageProcessor,
)


# ============================================================
# CONFIGURATION
# ============================================================

VIDEO_DIR = Path("./videos")
OUTPUT_DIR = Path("./video_features")
VIDEO_EXTENSIONS = (".mp4", ".MOV")

VIDEO_IDS = range(1, 111)

# Official model checkpoints
MODELS = {
    "videomae": {
        "id": "MCG-NJU/videomae-base",
        "frames": 16,
    },
    "videomae_v2": {
        "id": "OpenGVLab/VideoMAEv2-Base",
        "frames": 16,
    },
    "timesformer": {
        "id": "facebook/timesformer-base-finetuned-k400",
        "frames": 8,
    },
    "vivit": {
        "id": "google/vivit-b-16x2-kinetics400",
        "frames": 32,
    },
}

UNIFORMER_REPO = Path("./UniFormer")
UNIFORMER_CHECKPOINT = (
    UNIFORMER_REPO / "video_classification" /
    "checkpoints" / "uniformer_small_k400_8x8.pth"
)

UNIFORMER_CHECKPOINT_ID = "1-kitVTkWErHXI_x-sLItvK9-sOmb53j6"

# ============================================================
# DEVICE
# ============================================================

if torch.cuda.is_available():
    DEVICE = torch.device("cuda")
elif torch.backends.mps.is_available():
    DEVICE = torch.device("mps")
else:
    DEVICE = torch.device("cpu")

print(f"\nDevice: {DEVICE}")
print(f"PyTorch: {torch.__version__}\n")


# ============================================================
# COMMON UTILITIES
# ============================================================

def clear_memory():
    gc.collect()

    if DEVICE.type == "mps":
        torch.mps.empty_cache()
    elif DEVICE.type == "cuda":
        torch.cuda.empty_cache()


def read_video(path, num_frames):
    """Uniformly sample RGB frames from a video."""

    cap = cv2.VideoCapture(str(path))

    if not cap.isOpened():
        raise RuntimeError(f"Cannot open {path}")

    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    if total <= 0:
        cap.release()
        raise RuntimeError(f"No frames found in {path}")

    indices = np.linspace(
        0, total - 1, num_frames
    ).astype(int)

    frames = []

    for index in indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(index))
        ok, frame = cap.read()

        if not ok:
            cap.release()
            raise RuntimeError(
                f"Could not read frame {index} from {path}"
            )

        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        frames.append(frame)

    cap.release()

    return frames


def find_video(video_id):
    """Find a video by ID, supporting the configured file extensions."""

    for extension in VIDEO_EXTENSIONS:
        path = VIDEO_DIR / f"{video_id}{extension}"
        if path.exists():
            return path

    return None


def save_feature(model_name, video_id, feature):
    folder = OUTPUT_DIR / model_name
    folder.mkdir(parents=True, exist_ok=True)

    path = folder / f"{video_id}.npy"

    np.save(
        path,
        np.asarray(feature, dtype=np.float32)
    )


def get_embedding(outputs):
    """Mean-pool the model's final token representations."""

    hidden = (
        outputs
        if torch.is_tensor(outputs)
        else getattr(outputs, "last_hidden_state", None)
    )

    if hidden is None:
        if isinstance(outputs, (tuple, list)):
            hidden = outputs[0]
        else:
            raise RuntimeError(
                "No last_hidden_state found in model output."
            )

    if hidden.ndim == 3:
        hidden = hidden.mean(dim=1)

    elif hidden.ndim > 3:
        hidden = hidden.flatten(2).mean(dim=-1)

    return (
        hidden.squeeze(0)
        .detach()
        .float()
        .cpu()
        .numpy()
    )


def prepare_inputs(processor, frames, model_name):
    """
    Prepare video frames using the Hugging Face processor.
    """

    pil_frames = [
        Image.fromarray(frame) for frame in frames
    ]

    inputs = processor(
        pil_frames,
        return_tensors="pt"
    )

    # Ensure batch dimension exists.
    if inputs["pixel_values"].ndim == 4:
        inputs["pixel_values"] = (
            inputs["pixel_values"].unsqueeze(0)
        )

    # VideoMAE V2 expects B,C,T,H,W.
    if model_name == "videomae_v2":
        inputs["pixel_values"] = (
            inputs["pixel_values"].permute(0, 2, 1, 3, 4)
        )

    return {
        key: value.to(DEVICE)
        if torch.is_tensor(value) else value
        for key, value in inputs.items()
    }


# ============================================================
# HUGGING FACE MODEL EXTRACTION
# ============================================================

def extract_hf_model(model_name, model_info):

    model_id = model_info["id"]
    num_frames = model_info["frames"]

    print("\n" + "=" * 65)
    print(f"Loading {model_name}: {model_id}")
    print("=" * 65)

    # VideoMAE V2 uses custom remote model code.
    if model_name == "videomae_v2":

        config = AutoConfig.from_pretrained(
            model_id,
            trust_remote_code=True
        )

        processor = AutoImageProcessor.from_pretrained(
            model_id
        )

        model = AutoModel.from_pretrained(
            model_id,
            config=config,
            trust_remote_code=True
        )

    elif model_name == "vivit":

        processor = VivitImageProcessor.from_pretrained(
            model_id
        )

        model = AutoModel.from_pretrained(
            model_id
        )

    else:

        processor = AutoImageProcessor.from_pretrained(
            model_id
        )

        model = AutoModel.from_pretrained(
            model_id
        )

    model = model.to(DEVICE).eval()

    success = 0
    failed = 0

    for video_id in VIDEO_IDS:

        output_path = (
            OUTPUT_DIR / model_name / f"{video_id}.npy"
        )

        if output_path.exists():
            print(f"[{model_name}] {video_id}: already exists")
            success += 1
            continue

        video_path = find_video(video_id)

        if video_path is None:
            extensions = " or ".join(
                str(VIDEO_DIR / f"{video_id}{extension}")
                for extension in VIDEO_EXTENSIONS
            )
            print(f"[{model_name}] Missing: {extensions}")
            failed += 1
            continue

        try:

            frames = read_video(
                video_path,
                num_frames
            )

            inputs = prepare_inputs(
                processor,
                frames,
                model_name
            )

            with torch.inference_mode():
                outputs = model(**inputs)

            feature = get_embedding(outputs)

            save_feature(
                model_name,
                video_id,
                feature
            )

            print(
                f"[{model_name}] {video_id}: "
                f"saved {feature.shape}"
            )

            success += 1

            del inputs, outputs, frames, feature

        except Exception as error:

            print(
                f"[{model_name}] Video {video_id} FAILED: "
                f"{error}"
            )

            failed += 1

            clear_memory()

    print(
        f"\n{model_name}: {success} successful, "
        f"{failed} failed/missing"
    )

    del model, processor
    clear_memory()


# ============================================================
# UNIFORMER SETUP
# ============================================================

def setup_uniformer():

    repo_url = "https://github.com/Sense-X/UniFormer.git"

    # Clone repository automatically.
    if not UNIFORMER_REPO.exists():

        print("\nCloning official UniFormer repository...")

        subprocess.run(
            [
                "git", "clone",
                "--depth", "1",
                repo_url,
                str(UNIFORMER_REPO)
            ],
            check=True
        )

    # Create checkpoint directory.
    UNIFORMER_CHECKPOINT.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    # Download official checkpoint automatically.
    if not UNIFORMER_CHECKPOINT.exists():

        print("\nDownloading official UniFormer-S checkpoint...")

        result = gdown.download(
            id=UNIFORMER_CHECKPOINT_ID,
            output=str(UNIFORMER_CHECKPOINT),
            quiet=False
        )

        if result is None:
            raise RuntimeError(
                "UniFormer checkpoint download failed."
            )

    if UNIFORMER_CHECKPOINT.stat().st_size < 1_000_000:
        raise RuntimeError(
            "Downloaded UniFormer checkpoint appears invalid."
        )

    return UNIFORMER_CHECKPOINT


# ============================================================
# UNIFORMER MODEL
# ============================================================

def extract_uniformer():

    model_name = "uniformer"

    print("\n" + "=" * 65)
    print("Preparing official UniFormer-S K400 8x8")
    print("=" * 65)

    checkpoint_path = setup_uniformer()

    video_repo = (
        UNIFORMER_REPO / "video_classification"
    )

    sys.path.insert(0, str(video_repo.resolve()))

    # Import the official SlowFast-based implementation.
    from slowfast.config.defaults import get_cfg
    from slowfast.models import build_model

    config_path = (
        video_repo /
        "exp" /
        "uniformer_s8x8_k400" /
        "config.yaml"
    )

    cfg = get_cfg()
    cfg.merge_from_file(str(config_path))

    # Single-device inference.
    cfg.NUM_GPUS = 0
    cfg.TEST.BATCH_SIZE = 1
    cfg.DATA.TEST_CROP_SIZE = 224
    cfg.DATA.TRAIN_CROP_SIZE = 224

    cfg.MODEL.USE_CHECKPOINT = False
    cfg.MODEL.CHECKPOINT_NUM = [0, 0, 0, 0]

    # Avoid loading the separate 2D initialization checkpoint.
    cfg.UNIFORMER.PRETRAIN_NAME = ""

    model = build_model(cfg)

    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=False
    )

    if "model_state" in checkpoint:
        state = checkpoint["model_state"]
    elif "model" in checkpoint:
        state = checkpoint["model"]
    elif "state_dict" in checkpoint:
        state = checkpoint["state_dict"]
    else:
        state = checkpoint

    # Remove distributed-training prefixes.
    cleaned_state = {}

    for key, value in state.items():

        new_key = key

        for prefix in ("module.", "model."):

            if new_key.startswith(prefix):
                new_key = new_key[len(prefix):]

        cleaned_state[new_key] = value

    result = model.load_state_dict(
        cleaned_state,
        strict=False
    )

    matched = (
        len(model.state_dict()) -
        len(result.missing_keys)
    )

    print(
        f"UniFormer checkpoint matched "
        f"{matched}/{len(model.state_dict())} parameters."
    )

    if matched < 0.9 * len(model.state_dict()):
        raise RuntimeError(
            "Too few UniFormer parameters matched. "
            "Check the checkpoint and model configuration."
        )

    # The model will now return its 512-dimensional representation.
    model.head = torch.nn.Identity()

    model = model.to(DEVICE).eval()

    mean = torch.tensor(
        [0.45, 0.45, 0.45],
        dtype=torch.float32
    ).view(1, 3, 1, 1, 1)

    std = torch.tensor(
        [0.225, 0.225, 0.225],
        dtype=torch.float32
    ).view(1, 3, 1, 1, 1)

    success = 0
    failed = 0

    for video_id in VIDEO_IDS:

        output_path = (
            OUTPUT_DIR / model_name / f"{video_id}.npy"
        )

        if output_path.exists():
            print(f"[uniformer] {video_id}: already exists")
            success += 1
            continue

        video_path = find_video(video_id)

        if video_path is None:
            extensions = " or ".join(
                str(VIDEO_DIR / f"{video_id}{extension}")
                for extension in VIDEO_EXTENSIONS
            )
            print(f"[uniformer] Missing {extensions}")
            failed += 1
            continue

        try:

            frames = read_video(
                video_path,
                8
            )

            processed = []

            for frame in frames:

                image = Image.fromarray(frame)

                # Resize to 256, then center crop to 224.
                image = image.resize(
                    (256, 256),
                    Image.Resampling.BILINEAR
                )

                image = image.crop(
                    (16, 16, 240, 240)
                )

                array = (
                    np.asarray(image, dtype=np.float32)
                    / 255.0
                )

                tensor = torch.from_numpy(
                    array
                ).permute(2, 0, 1)

                processed.append(tensor)

            # T,C,H,W -> B,C,T,H,W
            video = torch.stack(processed)
            video = video.permute(1, 0, 2, 3).unsqueeze(0)

            # Normalize.
            video = (
                video - mean.squeeze(0)
            ) / std.squeeze(0)

            video = video.to(DEVICE)

            with torch.inference_mode():
                feature = model([video])

            feature = (
                feature.squeeze(0)
                .detach()
                .float()
                .cpu()
                .numpy()
            )

            save_feature(
                model_name,
                video_id,
                feature
            )

            print(
                f"[uniformer] {video_id}: "
                f"saved {feature.shape}"
            )

            success += 1

            del video, feature, frames, processed

        except Exception as error:

            print(
                f"[uniformer] Video {video_id} FAILED: "
                f"{error}"
            )

            failed += 1
            clear_memory()

    print(
        f"\nUniFormer: {success} successful, "
        f"{failed} failed/missing"
    )

    del model
    clear_memory()


# ============================================================
# MAIN
# ============================================================

def main():

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    print("\nStarting five-model feature extraction.")
    print(f"Video directory: {VIDEO_DIR.resolve()}")
    print(f"Output directory: {OUTPUT_DIR.resolve()}")

    # 1. VideoMAE
    extract_hf_model(
        "videomae",
        MODELS["videomae"]
    )

    # 2. VideoMAE V2
    extract_hf_model(
        "videomae_v2",
        MODELS["videomae_v2"]
    )

    # 3. UniFormer
    try:
        extract_uniformer()
    except Exception as error:
        print(f"\nERROR in UniFormer: {error}")

    # 4. TimeSformer
    extract_hf_model(
        "timesformer",
        MODELS["timesformer"]
    )

    # 5. ViViT
    extract_hf_model(
        "vivit",
        MODELS["vivit"]
    )

    # Final report
    print("\n" + "=" * 65)
    print("FEATURE EXTRACTION SUMMARY")
    print("=" * 65)

    for name in [
        "videomae",
        "videomae_v2",
        "uniformer",
        "timesformer",
        "vivit",
    ]:

        folder = OUTPUT_DIR / name

        count = (
            len(list(folder.glob("*.npy")))
            if folder.exists()
            else 0
        )

        print(f"{name:15s}: {count}/110")

    print("\nFinished.")


if __name__ == "__main__":
    main()
