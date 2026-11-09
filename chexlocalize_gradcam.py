"""CheXlocalize ground-truth vs Grad-CAM visual comparison

Usage:
    python chexlocalize_gradcam.py --pathology "Lung Opacity" --samples 6 --seed 42
    python chexlocalize_gradcam.py --pathology "Cardiomegaly" --samples 5 --seed 42
    python chexlocalize_gradcam.py --pathology "Edema" --weights "densenet121-res224-chex" --samples 6 --out results/edema_chex
"""

import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from pycocotools import mask as coco_mask

import torch
import torchxrayvision as xrv
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget

# Mapping:
# User-selected pathology -> (CheXlocalize mask, XRV model output).
# TorchXRayVision does not provide a trained Support Device output for the chosen DenseNet121 weights.
PATHOLOGIES = {
    "Atelectasis": ("Atelectasis", "Atelectasis"),
    "Cardiomegaly": ("Cardiomegaly", "Cardiomegaly"),
    "Consolidation": ("Consolidation", "Consolidation"),
    "Edema": ("Edema", "Edema"),
    "Enlarged Cardiomediastinum": ("Enlarged Cardiomediastinum", "Enlarged Cardiomediastinum"),
    "Lung Lesion": ("Lung Lesion", "Lung Lesion"),
    "Lung Opacity": ("Airspace Opacity", "Lung Opacity"),
    "Pleural Effusion": ("Pleural Effusion", "Effusion"),
    "Pneumothorax": ("Pneumothorax", "Pneumothorax"),
}

def find_image(image_dir, image_id):
    # Reconstruct image path using its CheClocalize ID.
    # Example: patient64541_study1_view1_frontal
    parts = image_id.split("_", 2)

    if len(parts) != 3:
        return None

    patient, study, view = parts

    for ext in (".jpg", ".jpeg", ".png"):
        path = image_dir / patient / study / f"{view}{ext}"
        if path.is_file():
            return path

    return None

def encoded_rle(rle):
    # Prepare COCO run-length encoded mask for decoding.
    return {
        "size": rle["size"],
        "counts": (rle["counts"].encode("ascii") if isinstance(rle["counts"], str) else rle["counts"]),
    }

def prepare_image_and_mask(image_path, encoded_mask):
    # Apply matching spatial transforms to X-ray and GT mask.
    # CheXpert images are supplied as JPEGs.
    original = np.asarray(Image.open(image_path).convert("L"), dtype=np.uint8)

    # Decode the pathology-specific binary annotation.
    gt = coco_mask.decode(encoded_rle(encoded_mask))

    if gt.ndim == 3:
        gt = gt.any(axis=2).astype(np.uint8)

    # Prevent comparison of incorrectly paired images/masks.
    if original.shape != gt.shape:
        raise ValueError(
            f"Image/mask dimensions differ for {image_path}: "
            f"image={original.shape}, mask={gt.shape}. "
            "Check that the corresponding CheXpert images and CheXlocalize annotations were downloaded."
        )

    # Use exactly the same centre crop for image and mask.
    crop = xrv.datasets.XRayCenterCrop()

    image_norm = xrv.datasets.normalize(original.astype(np.float32), 255)

    image_crop = crop(image_norm[None, :, :])
    mask_crop = crop(gt[None, :, :].astype(np.uint8))

    # Bilinear image resize; nearest-neighbour for binary mask.
    image_resized = xrv.datasets.XRayResizer(224)(image_crop)

    mask_resized = np.asarray(Image.fromarray(mask_crop[0]).resize((224, 224), resample=Image.Resampling.NEAREST)) > 0

    # CNN input: [batch, channels, height, width].
    x = torch.from_numpy(np.ascontiguousarray(image_resized)).unsqueeze(0).float()

    # DIsplay version of the exact model input.
    display = np.clip((image_resized[0] + 1024.0) / 2048.0, 0, 1)

    assert x.shape == (1, 1, 224, 224)
    assert mask_resized.shape == display.shape == (224, 224)

    return x, display, mask_resized

def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--data-root", type=Path, default=Path("data"))

    parser.add_argument("--split", choices=["val", "test"], default="val")

    parser.add_argument("--pathology", choices=list(PATHOLOGIES), default="Lung Opacity")

    parser.add_argument("--samples", type=int, default=6)

    parser.add_argument("--seed", type=int, default=42)

    parser.add_argument("--weights", default="densenet121-res224-all")

    parser.add_argument("--out", type=Path, default=Path("results/chexlocalize"))

    args = parser.parse_args()

    if args.samples < 1:
        parser.error("--samples must be at least 1")

    image_dir = (args.data_root / "CheXpert" / args.split)

    json_path = (args.data_root / "CheXlocalize" / f"gt_segmentations_{args.split}.json")

    if not image_dir.is_dir() or not json_path.is_file():
        parser.error(f"Expected image directory {image_dir} and mask JSON {json_path}. "
                     "Check your dataset layout."
        )

    # Load CheXlocalize segmentation annotations.
    with json_path.open(encoding="utf-8") as f:
        annotations = json.load(f)

    mask_label, model_label = PATHOLOGIES[args.pathology]

    # Identify image-mask pairs containing the selected pathology.
    eligible = []

    for image_id, per_pathology in annotations.items():

        rle = per_pathology.get(mask_label)
        image_path = find_image(image_dir, image_id)

        if rle is not None and image_path is not None:

            # Use COCO's RLE area without decoding every mask.
            if int(coco_mask.area(encoded_rle(rle))) > 0:
                eligible.append((image_id, image_path, rle))

    if not eligible:
        raise RuntimeError(f"No matching images with non-empty {mask_label!r} masks were found. "
                           "Verify the folder layout and pathology name."
        )

    # Reproducible random sample, without replacement.
    rng = np.random.default_rng(args.seed)

    chosen_indices = rng.choice(len(eligible), size=min(args.samples, len(eligible)), replace=False)

    chosen = [eligible[i] for i in chosen_indices]

    print(f"Found {len(eligible)} eligible images; selected {len(chosen)} with seed {args.seed}.")

    # Load the pretrained medical classifier.
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print("Running on: ", device)

    model = xrv.models.DenseNet(weights=args.weights).to(device).eval()

    if model_label not in model.pathologies:
        raise RuntimeError(f"Model {args.weights} does not expose {model_label!r}.")

    target_index = model.pathologies.index(model_label)

    args.out.mkdir(parents=True, exist_ok=True)

    # One row per image; three columns per row.
    fig, axs = plt.subplots(len(chosen), 3, figsize=(12, 3.9 * len(chosen)), squeeze=False)

    records = []

    with GradCAM(
        model=model,
        target_layers=[model.features.denseblock4],
    ) as cam:

        for row, (image_id, image_path, rle) in enumerate(chosen):

            x, display, gt_mask = prepare_image_and_mask(image_path, rle)

            x = x.to(device)

            # Model classification score.
            with torch.no_grad():
                score = float(model(x)[0, target_index].item())

            # Gradients must be enabled for Grad-CAM.
            heatmap = cam(input_tensor=x, targets=[ClassifierOutputTarget(target_index)])[0]

            if (not np.isfinite(heatmap).all() or heatmap.shape != gt_mask.shape):
                raise RuntimeError(f"Invalid Grad-CAM heatmap for {image_id}")

            # Simple threshold-free Pointing Game check.
            # Flat heatmaps cannot provide a meaningful point.
            is_flat = bool(np.ptp(heatmap) < 1e-8)

            peak = np.unravel_index(np.argmax(heatmap), heatmap.shape)

            hit = (None if is_flat else int(gt_mask[peak]))

            # Panel 1: Original X-ray.
            axs[row, 0].imshow(
                display,
                cmap="gray",
                vmin=0,
                vmax=1,
            )

            # Panel 2: Binary radiologist ground truth.
            axs[row, 1].imshow(
                gt_mask,
                cmap="gray",
                vmin=0,
                vmax=1,
            )

            # Panel 3: Grad-CAM overlay.
            axs[row, 2].imshow(
                display,
                cmap="gray",
                vmin=0,
                vmax=1,
            )

            axs[row, 2].imshow(
                heatmap,
                cmap="jet",
                alpha=0.48,
                vmin=0,
                vmax=1,
            )

            # Green outline = ground-truth pathology region
            axs[row, 2].contour(
                gt_mask.astype(float),
                levels=[0.5],
                colors=["lime"],
                linewidths=1.5,
            )

            # White X = pixel with maximum Grad-CAM attribution
            axs[row, 2].scatter(
                peak[1],
                peak[0],
                color="white",
                marker="x",
                s=80,
                linewidths=2,
            )

            axs[row, 0].set_ylabel(f"Sample {row + 1}", fontsize=10)

            axs[row, 0].set_title("Original X-ray")

            axs[row, 1].set_title("Radiologist mask (white = finding)")

            axs[row, 2].set_title(f"Grad-CAM overlay | score={score:.3f}")

            for col in range(3):
                axs[row, col].set_xticks([])
                axs[row, col].set_yticks([])

            # Save sample metadata to allow reproducibility.
            records.append({
                "image_id": image_id,
                "image_path": str(image_path),
                "split": args.split,
                "pathology": args.pathology,
                "mask_label": mask_label,
                "model_output": model_label,
                "model_score": score,
                "mask_area_pixels_224": int(gt_mask.sum()),
                "pointing_hit": "" if hit is None else hit,
                "seed": args.seed,
                "weights": args.weights,
            })

            print(f"{row + 1}/{len(chosen)}: {image_id} score={score:.3f} pointing_hit={hit}")

    fig.suptitle(f"CheXlocalize {args.split} | {args.pathology} | {args.weights}", fontsize=13)

    fig.tight_layout(rect=(0, 0, 1, 0.98))

    figure_path = args.out / "comparison_grid.png"

    fig.savefig(figure_path, dpi=175, bbox_inches="tight")

    plt.close(fig)

    manifest_path = args.out / "sample_manifest.csv"

    with manifest_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0]))

        writer.writeheader()
        writer.writerows(records)

    print(f"Saved figure: {figure_path}")
    print(f"Saved manifest: {manifest_path}")

if __name__ == "__main__":
    main()