"""Paired positive-mask localisation evaluation for a frozen CheXpert ResNet50.
Input: official CheXlocalize RLE JSON and a directory containing only CXR images.
Outputs: per-case CSV, class/macro summaries, reproducibility config, figures.
"""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import random
import re
import sys

import numpy as np
import pandas as pd
from PIL import Image
import torch
import torch.nn.functional as F
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from analyse_training import LOCALISATION_CLASSES, rank_classes
from pycocotools import mask as coco_mask

from torchvision import transforms, __version__ as tv_version
from torchvision.models import resnet50
from pycocotools import mask as _unused  # fail before evaluation if dependency absent

import csv

METHODS = ['Grad-CAM', 'Integrated Gradients', 'SmoothGrad'] # Current tested saliency methods
PATIENT = re.compile(r'patient\d+', re.I) # Patient root
IMAGE_ID = re.compile(r'(patient\d+)[/_\\](study\d+)[/_\\](view\d+_frontal)(?=$|\.)', re.I) # Generic image ID path structure


def image_id(value):
    match = IMAGE_ID.search(str(value)) # Look for IMAGE_ID path substring within the input path string
    return '_'.join(match.groups()).lower() if match else None # Join each path segment by an '_' to form a single Image ID string, returning 'None' if the IMAGE_ID substring can't be found


def patient_id(value):
    match = PATIENT.search(str(value)) # Look for the PATIENT substring within each entry of the 'path' column
    if not match: # Error if provided path doesn't contain expected substring
        raise ValueError(f'No patient identifier in {value}')
    return match.group().lower() # Return converted to lowercase


def mask_class(name):
    return 'Lung Opacity' if name == 'Airspace Opacity' else name # Airspace Opacity is named differently within CheXlocalize


def build_index(root):
    index = {} # Dictionary containing file paths for each unique image
    for path in sorted(root.rglob('*')): # Iterate over all files, subdirectories, and files within subdirectories in the root directory
        if path.is_file() and path.suffix.lower() in {'.jpg', '.jpeg', '.png'}:
            ident = image_id(path) # Attempt to extract a unique Image identifier that follows the expected structure for CheXlocalize images

            if ident is None: # Ignore the file path if it doesn't follow the expected CheXlocalize structure
                continue
            if ident in index: # Flag error since the same image shouldn't be indexed twice
                raise ValueError(f'Duplicate image ID {ident}: {index[ident]} and {path}. Use an image-only root for one split.')
            index[ident] = path # Add the image path to the index, with the merged image_id function output as its identifier

    if not index: # Case where no file paths are found which follow the expected structure
        raise ValueError(f'No frontal image IDs found in {root}')
    
    return index


def decode_mask(rle):
    rle = dict(rle) # Create shallow copy to prevent in-place modification

    if isinstance(rle['counts'], str):
        rle['counts'] = rle['counts'].encode('ascii') # Encode counts as ascii if it is stored as a string since pycocotools expects bytes
    elif isinstance(rle['counts'], list):
        rle = coco_mask.frPyObjects(rle, *rle['size']) # Convert an uncompressed RLE list into compressed byte-string format

    out = coco_mask.decode(rle) # Convert the compressed byte-string into a 2D numpy array of 1s and 0s
    if out.ndim != 2 or tuple(out.shape) != tuple(rle['size']): # Verify that array is 2D and that the shape matches the resolution size specified in the 'size' field
        raise ValueError('Expected one 2D RLE mask')
    
    return out.astype(bool) # Convert from binary array to boolean


def normalise_map(array):
    array = np.asarray(array, dtype=np.float32)
    if not np.isfinite(array).all(): # Ensure that the upsampled array contains plausible floating point values (i.e. non-infinite)
        raise ValueError('Non-finite saliency values')
    lo, hi = float(array.min()), float(array.max()) # Extract the lowest and highest activated pixels
    if hi - lo <= 1e-12: # If difference between highest/lowest activation is incredibly small, then it is assumed that the heatmap is flat (no meaningful peak activations to use for localisation measurement)
        return np.zeros_like(array), True
    return (array - lo) / (hi - lo), False # Return the salient pixel array, normalized by the max/minimum activations


def resize_map(array, shape):
    return F.interpolate(torch.from_numpy(np.ascontiguousarray(array))[None, None], size=shape, mode='bilinear', align_corners=False)[0, 0].numpy() # Biliniarly interpolates the pixels within the array to match the shape argument


def score_map(array, gt, threshold):
    # Score on the native GT grid. Flat maps are failures, not arbitrary hits.
    array, flat = normalise_map(resize_map(array, gt.shape))

    if not gt.any():
        raise ValueError('Empty ground-truth mask passed to scoring')
    
    if flat:
        return 0, 0., None, True, 0., array # Automatic failure if salient heatmap is flat
    
    y, x = np.unravel_index(array.argmax(), array.shape) # Locate exact coordinates of peak activation within the salient heatmap
    pred = array >= threshold # Keep only salient pixels whose value lie above the normalized threshold
    hit = int(gt[y, x]) # Verify whether the peak salient coordinate corresponds with a 'True' position within the GT mask (PG hit)
    iou = float(np.count_nonzero(pred & gt) / np.count_nonzero(pred | gt)) # Calculate the IoU between the thresholded salient prediction and the GT mask
    return hit, iou, (int(y), int(x)), False, float(pred.mean()), array # Return pg success, IoU %, peak coordinate, flat?, thresholded heatmap coverage, and the resized + normalized salient heatmap itself


class Explainer:
    def __init__(self, model, layer, steps=32, samples=25, noise_std=.1, chunk=4):
        self.model = model
        self.layer = layer
        self.steps = steps
        self.samples = samples
        self.noise_std = noise_std
        self.chunk = chunk

    def grad_cam(self, x, target):
        features = []
        handle = self.layer.register_forward_hook(lambda _m, _i, out: features.append(out))
        try:
            z = x.detach().requires_grad_(True)
            score = self.model(z)[0, target]
            a = features[0]
            g, = torch.autograd.grad(score, a)
            cam = (g.mean(dim=(2, 3), keepdim=True) * a).sum(dim=1).relu()
            return cam[0].detach().cpu().numpy()
        finally:
            handle.remove()

    def integrated_gradients(self, x, target, baseline):
        # Trapezoidal rule, steps intervals and steps+1 gradient evaluations.
        delta = x - baseline
        total = torch.zeros_like(x)
        for start in range(0, self.steps + 1, self.chunk):
            idx = torch.arange(start, min(start + self.chunk, self.steps + 1), device=x.device)
            a = (idx / self.steps).view(-1, 1, 1, 1)
            z = (baseline + a * delta).detach().requires_grad_(True)
            grad, = torch.autograd.grad(self.model(z)[:, target].sum(), z)
            weights = torch.where((idx == 0) | (idx == self.steps), .5, 1.).view(-1, 1, 1, 1)
            total += (grad * weights).sum(dim=0, keepdim=True)
        attribution = delta * total / self.steps
        return attribution.abs().sum(dim=1)[0].detach().cpu().numpy()

    def smoothgrad(self, x, target, seed):
        # Mean signed gradients at noisy inputs, then channelwise L1 magnitude.
        generator = torch.Generator(device=x.device).manual_seed(seed)
        total = torch.zeros_like(x)
        for start in range(0, self.samples, self.chunk):
            n = min(self.chunk, self.samples - start)
            noise = torch.randn((n, *x.shape[1:]), device=x.device, generator=generator)
            z = (x + self.noise_std * noise).detach().requires_grad_(True)
            grad, = torch.autograd.grad(self.model(z)[:, target].sum(), z)
            total += grad.sum(dim=0, keepdim=True)
        return (total / self.samples).abs().sum(dim=1)[0].detach().cpu().numpy()

    def explain(self, x, target, baseline, seed, method):
        if method == 'Grad-CAM':
            return self.grad_cam(x, target)
        if method == 'Integrated Gradients':
            return self.integrated_gradients(x, target, baseline)
        if method == 'SmoothGrad':
            return self.smoothgrad(x, target, seed)
        raise ValueError(method)


def stable_seed(seed, ident, label):
    return int.from_bytes(hashlib.sha256(f'{seed}:{ident}:{label}'.encode()).digest()[:4], 'little') # Generate a seed using a hash of the following arguments


def save_panel(image, gt, panels, ident, label, probability, out, threshold):
    h, w = gt.shape
    # Thin original-resolution display to keep PNG size and memory reasonable.
    thumb = image.copy()
    thumb.thumbnail((850, 850), Image.Resampling.BILINEAR)

    extent = (0, w, h, 0)
    fig, axes = plt.subplots(1, 2 + len(panels), figsize=(3.1*(2+len(panels)), 4.2), layout='constrained') # Create enough subplots for each saliency method + original image and GT mask

    axes[0].imshow(thumb, cmap='gray', extent=extent); axes[0].set_title('Original CXR') # Display the original image in the first column

    mask_thumb = Image.fromarray(gt.astype(np.uint8)*255).resize(thumb.size, Image.Resampling.NEAREST) # Conver the GT boolean contents into grayscale values and resize to match the original CXR thumbnail size
    axes[1].imshow(mask_thumb, cmap='gray', vmin=0, vmax=255, extent=extent); axes[1].set_title('Expert mask') # Display GT tumbnail in second column

    for ax, (method, sal, hit, iou, peak) in zip(axes[2:], panels):
        ax.imshow(thumb, cmap='gray', extent=extent) # Show Original CXR
        ax.imshow(sal, cmap='inferno', vmin=0, vmax=1, alpha=.55, extent=extent) # Overlay salient heatmap onto the CXR

        if peak is not None:
            y, x = peak
            ax.scatter(x+.5, y+.5, marker='+', color='cyan', s=75, linewidths=1.8) # Plot most salient point on the image

        ax.set_title(f'{method}\n{"Hit" if hit else "Miss"} | IoU {iou:.3f}', fontsize=11) # Set title and show localisation metrics

    for ax in axes: # Disable x axis since we are displaying images
        x.axis('off')

    fig.suptitle(f'{label} | {ident} | model probability {probability:.3f}\nIoU threshold {threshold:g}; cyan cross = peak') # Give title to the full plot
    fig.savefig(out, dpi=220, bbox_inches='tight'); plt.close(fig) # Save the figure to the 'out' directory


def make_plots(summary, focus, methods, out):
    for metric, label in [('pointing_game_accuracy', 'Pointing Game accuracy'), ('mean_iou', 'Mean IoU')]:
        pivot = summary.pivot(index='pathology', columns='method', values=metric).reindex(index=LOCALISATION_CLASSES, columns=methods)
        fig, ax = plt.subplots(figsize=(8.6, 6), layout='constrained')
        im = ax.imshow(pivot.to_numpy(dtype=float), cmap='viridis', vmin=0, vmax=1, aspect='auto')
        n = summary.groupby('pathology')['n'].first()
        ax.set(xticks=range(len(methods)), xticklabels=methods, yticks=range(len(pivot)),
               yticklabels=[f'{c} (n={int(n.get(c, 0))})' for c in pivot.index], title=label + ' by observation and method')
        for i in range(len(pivot)):
            for j in range(len(methods)):
                v = pivot.iloc[i, j]
                ax.text(j, i, 'N/A' if pd.isna(v) else f'{v:.3f}', ha='center', va='center',
                        color='white' if pd.isna(v) or v < .5 else 'black', fontsize=10)
        fig.colorbar(im, ax=ax, shrink=.85); fig.savefig(out / f'{metric}_heatmap.png', dpi=300); plt.close(fig)
        classes = focus['high'] + focus['low']
        fig, ax = plt.subplots(figsize=(10, 4.8), layout='constrained')
        x = np.arange(len(classes)); width = .8 / len(methods)
        for j, method in enumerate(methods):
            v = pivot.reindex(classes)[method].to_numpy(dtype=float)
            ax.bar(x + (j-(len(methods)-1)/2)*width, v, width, label=method)
        ax.set(xticks=x, xticklabels=[f'{c}\n({"high" if c in focus["high"] else "low"} AUROC)' for c in classes],
               ylim=(0, 1.08), ylabel=label, title='Localisation across high- and low-AUROC observations')
        ax.tick_params(axis='x', labelsize=9); ax.grid(axis='y', alpha=.2); ax.legend(loc='upper right')
        fig.savefig(out / f'{metric}_high_low.png', dpi=300); plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run-dir', type=Path, required=True) # Path for model configuration directory
    p.add_argument('--images', type=Path, required=True, help='Image-only root for one CheXlocalize split') # Path for CheXlocalize images (CheXpert validation set)
    p.add_argument('--masks', type=Path, required=True, help='Official gt_segmentations_val/test.json') # Path for json file encoding ground truth regions for each image
    p.add_argument('--output-dir', type=Path, required=True) # Results directory
    p.add_argument('--split', choices=['val', 'test'], required=True) # validation or test set?
    p.add_argument('--threshold', type=float, default=.5)
    p.add_argument('--ig-steps', type=int, default=32)
    p.add_argument('--sg-samples', type=int, default=25)
    p.add_argument('--sg-noise', type=float, default=.1, help='Gaussian SD in normalized input units')
    p.add_argument('--chunk', type=int, default=4)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--max-per-class', type=int, default=0, help='0 = all; nonzero = smoke/pilot only') # How many instances should be tested per class?
    p.add_argument('--panels-per-class', type=int, default=2) # How many panel comparison images should be generated?
    p.add_argument('--device', choices=['auto', 'cpu', 'cuda'], default='auto')
    p.add_argument('--methods', nargs='+', choices=METHODS, default=METHODS) # argument determining saliency methods used
    args = p.parse_args()

    if not 0 < args.threshold <= 1 or min(args.ig_steps, args.sg_samples, args.chunk) < 1 or args.sg_noise < 0 or min(args.max_per_class, args.panels_per_class) < 0: # Validate constraints on terminal arguments have been met
        p.error('Invalid threshold, sample count, chunk or noise')

    if len(set(args.methods)) != len(args.methods): # Ensure that a saliency methods hasnt been listed twice
        p.error('Duplicate methods')

    if not args.images.is_dir() or not args.masks.is_file(): # Validate that image directory and mask json file exist
        p.error('Check image root and mask file')

    if args.masks.name != f'gt_segmentations_{args.split}.json': # Cross-reference mask path with the assumed path relative to the specified data split
        p.error('Mask filename does not match declared split; use official JSON filename')

    out = args.output_dir
    if out.exists() and any(out.iterdir()): # Verifies that the specified output directory is empty to avoid data being overwritten
        raise FileExistsError(f'Use an empty or new output directory: {out}')
    out.mkdir(parents=True, exist_ok=True) # Construct directory is it doesn't already exist
    (out / 'panels').mkdir() # Create subdirectory for storing the example image panels

    random.seed(args.seed) # Seed everything for reproducible results
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    device = torch.device(('cuda' if torch.cuda.is_available() else 'cpu') if args.device == 'auto' else args.device)
    if device.type == 'cuda' and not torch.cuda.is_available(): raise RuntimeError('CUDA requested but unavailable')
    if device.type == 'cuda':
        torch.cuda.manual_seed_all(args.seed) # apply seed to cuda behaviour
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True # Enable consistent algorithmic behaviour

    ckpt_path = args.run_dir / 'best.pt' # Model path corresponding to best checkpoint
    ckpt = torch.load(ckpt_path, map_location='cpu', weights_only=True) # Load model onto cpu

    if ckpt['architecture'] != 'resnet50': # We expect the model to be a resnet50 architecture
        raise ValueError('Checkpoint is not ResNet50')
    
    names = ckpt['class_names'] # Extract information about which classes the model is trained to identify
    size = int(ckpt['image_size'])
    norm = ckpt['normalization'] # Normalisation parameters

    if not set(LOCALISATION_CLASSES).issubset(names): # Ensure that all localisation classes are recognised classes by the model (i.e. a subset of all identifiable classes)
        raise ValueError('Missing required classifier classes')
    
    metrics = pd.read_csv(args.run_dir / 'metrics.csv') # Gather metrics from generated csv file
    epoch = int(ckpt['epoch']) + 1 # Extract epoch number from the best checkpoint model file (+1 since it is 0 indexed)
    ranking, row = rank_classes(metrics, epoch) # Extract the performance information corresponding to the highest scoring epoch
    
    if not np.isclose(row['mean_auc'], ckpt['validation_auc']): # Cross-reference row mean performance data with checkpoint file data
        raise ValueError('Metrics/checkpoint mismatch')
    
    for c in LOCALISATION_CLASSES: # Iterate over all classes with corresponding GT masks
        value = ckpt['per_class_auc'][c] # Extract auc for the specified class 'c'
        if (value is None and not pd.isna(ranking[c])) or (value is not None and not np.isclose(value, ranking[c])): # Esnure that the extracted value exists and that it alligns with the info contained within metrics.csv
            raise ValueError(f'Checkpoint/CSV mismatch: {c}')
        
    eligible = ranking.reindex(LOCALISATION_CLASSES).dropna().sort_values(ascending=False, kind='stable') # Remove classes that don't have GT masks
    if len(eligible) < 4: # Need at least 4 eligible classes for the 'top 2 vs bottom 2' comparison
        raise ValueError('Fewer than four eligible classes have AUROC')
    
    focus = {'high': eligible.head(2).index.tolist(), 'low': eligible.tail(2).index.tolist()} # Extract highest and lowest performing classes

    model = resnet50(weights=None) # Create resnet50 structure
    model.fc = torch.nn.Linear(model.fc.in_features, len(names)) # Change output dimension to match the number of CheXpert classes
    model.load_state_dict(ckpt['model_state_dict'], strict=True) # Load checkpoint model parameters into the resnet50 model
    del ckpt # Delete checkpiont object now that it has been loaded into the model
    model = model.to(device).eval() # Move to GPU in evaluation mode to prevent altering trained parameters

    for parameter in model.parameters():
        parameter.requires_grad_(False) # Prevent the recording of gradient operations

    transform = transforms.Compose([transforms.Resize((size, size)), transforms.ToTensor(), transforms.Normalize(norm['mean'], norm['std'])]) # Transformation pipeline for incoming images (resize to correct input dimensions and normalize across colour channels)

    baseline = (-torch.tensor(norm['mean'], device=device) / torch.tensor(norm['std'], device=device)).view(1, 3, 1, 1).expand(1, 3, size, size) # Constucts a baseline 'black' image for Integrated gradients (and potentially other methods), normalized across each colour dimension to match the transformations applied to the images

    explainer = Explainer(model, model.layer4[-1], args.ig_steps, args.sg_samples, args.sg_noise, args.chunk) # Initialise explainer instance

    with args.masks.open(encoding='utf-8') as f:
        annotations = json.load(f) # Load the json mask encodings

    index = build_index(args.images) # Build index of all unique image identifiers and file paths

    # Check the entire annotated frontal population against BOTH classifier splits.
    classifier_patients = set()
    for filename in ['train_split.csv', 'val_split.csv']: # Iterate over the custom train and validation split from training
        split = pd.read_csv(args.run_dir / filename, usecols=['Path']) 
        classifier_patients.update(split['Path'].map(patient_id)) # Update the classifier patients set with the extracted patient ids

    annotation_ids = {image_id(k): k for k in annotations if image_id(k) is not None} # Construct dictionary of all image ids extracted from the annotations json file
    if len(annotation_ids) != sum(image_id(k) is not None for k in annotations): # Expects all entries within the json file to correspond to unique image identifiers
        raise ValueError('Duplicate annotation IDs')
    
    if not annotation_ids:
        raise ValueError('No frontal annotation IDs')
    
    overlap = {patient_id(k) for k in annotation_ids} & classifier_patients # Determine the patients whose ids exist in both the json file and within the internal train/test csv files
    if overlap:
        raise ValueError(f'Patient overlap with classifier training/internal validation: {sorted(overlap)[:10]}') # Should be no overlap (we are using either the dedicated validation set or test set)
    
    missing = sorted(set(annotation_ids) - set(index)) # Determine whether all ids extracted from the json file match with all the ids extracted from image paths in CheXpert's train/val directory
    if missing:
        raise FileNotFoundError(f'{len(missing)} annotated frontal images missing: {missing[:8]}. Check split and image root.')
    
    # Enumerate non-empty positive masks without keeping the full native masks in RAM.
    cases = {c: [] for c in LOCALISATION_CLASSES}
    observed = set() # Observed classes across all patients
    for ident, key in sorted(annotation_ids.items()): # Iterate over each stored annotation image identity
        seen = set() # Observed classes for the particular patient id

        for raw_label, rle in annotations[key].items(): # Iterate over each class mask for every patient in the json file
            label = mask_class(raw_label) # Convert class name to match the original CheXpert labels
            if label not in cases:
                continue
            if label in seen:
                raise ValueError(f'Duplicate class mapping for {ident}: {label}')
            seen.add(label) # Update observation sets
            observed.add(label)
            if decode_mask(rle).any(): # Verify that a valid binary mask can be extracted from the RLE
                cases[label].append((ident, raw_label)) # If RLE valid, then append the unique identifier and raw label tuple to an array corresponding to that classes entire corpus of GT masks

    absent = set(cases) - observed # Ensure that all localisation classes have at least one observed instance of a GT correspondence
    if absent:
        raise ValueError(f'Expected annotation classes absent: {sorted(absent)}')
    
    selected = []
    panel_cases = set()
    for label, items in cases.items():
        rng = random.Random(stable_seed(args.seed, 'sampling', label)) # Constuct a unique random number generator for each label by creating a u32 hash of the concatenated arguments for stable_seed()
        n = len(items) # Represents the total number of unique masks for the given label

        if args.max_per_class and n > args.max_per_class: # If the number of instances evaluated per class is bounded, then randomly reduce the items array to 2 elements using the seeded random number generator
            items = sorted(rng.sample(items, args.max_per_class))

        panel_cases.update((label, ident) for ident, _ in rng.sample(items, min(len(items), args.panels_per_class))) # Randomly sample panels_per_class images from each class array, storing the label and unique image identifiers
        selected.extend((label, ident, raw) for ident, raw in items) # Add the label, identifier, and raw label from each retained item to the selected array
        print(f'{label}: {len(items)}/{n} positive annotated frontal cases', flush=True) # Print the exact amount of sampled images for saliency evaluation

    if not selected: # If somehow nothing gets sampled
        raise ValueError('No positive cases')
    
    config = vars(args).copy()
    config.update({'device_used': str(device), 'torch_version': torch.__version__, 'torchvision_version': tv_version,
        'numpy_version': np.__version__, 'pandas_version': pd.__version__, 'python_version': sys.version,
        'checkpoint_epoch': epoch, 'checkpoint_sha256': hashlib.file_digest(ckpt_path.open('rb'), 'sha256').hexdigest() if hasattr(hashlib,'file_digest') else None,
        'class_names': names, 'image_size': size, 'normalization': norm, 'focus_classes': focus,
        'mask_file_sha256': hashlib.sha256(args.masks.read_bytes()).hexdigest(),
        'n_frontal_annotated_images': len(annotation_ids), 'patient_overlap': len(overlap),
        'ig_baseline': 'black image in normalized coordinates', 'ig_reduction': 'absolute channel sum',
        'sg_reduction': 'absolute channel sum of mean signed gradients', 'gradcam_layer': 'layer4[-1]',
        'target': 'pre-sigmoid logit', 'population': 'positive nonempty masks; no confidence filter',
        'note': 'GPU numerical reproducibility is not guaranteed across devices or versions'}) # Document configuration of experiment
    
    (out / 'evaluation_config.json').write_text(json.dumps(config, indent=2, default=str), encoding='utf-8') # Write configuration to results in json file

    pd.DataFrame([{
        'pathology': label, 
        'image_id': ident, 
        'image_path': str(index[ident]), 
        'annotation_class': raw,
        'panel_selected': (label, ident) in panel_cases
        } for label, ident, raw in selected]).to_csv(out / 'evaluation_manifest.csv', index=False) # Dataframe containing information about image paths, labels, and whether they have been selected for individual panel generation
    
    # Group cases by image, so the same image is opened and its probabilities calculated once.
    grouped = {}
    for label, ident, raw in selected:
        grouped.setdefault(ident, []).append((label, raw))

    rows = []
    print(f'Device: {device}; {len(selected)} image-class pairs; {len(selected)*len(args.methods)} explanations', flush=True) # General print info
    
    with (out / 'per_image_metrics.csv').open('w', newline='', encoding='utf-8') as f: # Open csv file to write performance metrics into for each image
        writer = None
        for i, (ident, targets) in enumerate(sorted(grouped.items()), 1): # Iterate over each identifier and its array of associated pathology labels
            with Image.open(index[ident]) as source: # Open image corresponding to the unique identifier (RGB)
                image = source.convert('RGB')

            x = transform(image)[None].to(device) # Resize and normalize the image

            with torch.no_grad():
                probabilities = model(x).sigmoid()[0].cpu().numpy() # Convert raw logits into per-class prediction probabilities after passing the image through the model

            for label, raw in targets: # Iterate over each GT mask corresponding to the image ident
                gt = decode_mask(annotations[annotation_ids[ident]][raw])
                h, w = gt.shape # Extract the GT mask corresponding to the particular pathology for the image

                ratio = (image.width / image.height) / (w / h) # Ensure that aspect ratio matches between the original image and the GT mask
                if abs(ratio - 1) > .025:
                    raise ValueError(f'Image/mask aspect ratio mismatch for {ident}: image {image.size}, mask {(w,h)}. Use matching uncropped images.')
                
                target = names.index(label) # Gather numerical index of the target class
                probability = float(probabilities[target]) # Extract the model probability of the target class based on its predictions
                panels = [] # Array storing the example images to be displayed

                for method in args.methods:
                    sal = explainer.explain(x, target, baseline, stable_seed(args.seed, ident, label), method)
                    hit, iou, peak, flat, pred_area, native = score_map(sal, gt, args.threshold) # Generate evaluation metrics by comparing GT to salient heatmap
                    record = { # Performance of the image with saliency method applied
                        'image_id': ident, 
                        'patient_id': patient_id(ident), 
                        'pathology': label, 'method': method,
                        'pointing_game_hit': hit, 
                        'iou': iou, 
                        'probability': probability, 
                        'gt_area_fraction': float(gt.mean()),
                        'pred_area_fraction': pred_area, 
                        'flat_map': flat, 
                        'peak_y': None if peak is None else peak[0],
                        'peak_x': None if peak is None else peak[1], 
                        'mask_height': h, 
                        'mask_width': w
                        }
                    
                    if writer is None:
                        writer = csv.DictWriter(f, fieldnames=list(record))
                        writer.writeheader() # Write recorded metrics along with headers if writing for the first time
                    writer.writerow(record)
                    f.flush()
                    rows.append(record) # Append the recorded performance to the rows array

                    if (label, ident) in panel_cases: # Determine visual scale and shape if the iterated identifier and label are within panel_cases
                        scale = min(1, 850 / max(h,w))
                        shape = (max(1, round(h*scale)), max(1, round(w*scale)))
                        panels.append((method, resize_map(native, shape), hit, iou, peak)) # Append information to be included in visual plot

                    del native

                if panels:
                    save_panel(image, gt, panels, ident, label, probability, out/'panels'/f'{label.replace(" ","_")}__{ident}.png', args.threshold) # Save panel comparing each saliency method on selected CXR

            if i % 10 == 0 or i == len(grouped): # Print status of processed images after every 10th ident has been processed
                print(f'Images complete: {i}/{len(grouped)}', flush=True)

    frame = pd.DataFrame(rows)

    if len(frame) != len(selected)*len(args.methods) or frame.duplicated(['image_id','pathology','method']).any():
        raise ValueError('Incomplete or duplicate results')
    
    summary = frame.groupby(['pathology','method'], as_index=False).agg(n=('iou','size'), n_patients=('patient_id','nunique'),
        pointing_game_accuracy=('pointing_game_hit','mean'), mean_iou=('iou','mean'), mean_gt_area_fraction=('gt_area_fraction','mean'),
        mean_pred_area_fraction=('pred_area_fraction','mean'), flat_maps=('flat_map','sum'))
    
    # Uniform random pointing has expected hit rate equal to the positive-mask area fraction.
    summary['validation_auroc'] = summary['pathology'].map(ranking)
    summary['auroc_group'] = np.select([summary['pathology'].isin(focus['high']),summary['pathology'].isin(focus['low'])], ['high','low'], default='other')
    summary.to_csv(out/'per_class_metrics.csv', index=False)
    macro = summary.groupby('method', as_index=False).agg(n_classes=('pathology','nunique'), n_pairs=('n','sum'),
        macro_pointing_game_accuracy=('pointing_game_accuracy','mean'), macro_mean_iou=('mean_iou','mean'))
    macro.to_csv(out/'macro_metrics.csv', index=False)
    summary[summary['auroc_group'].isin(['high','low'])].to_csv(out/'high_low_metrics.csv', index=False)
    make_plots(summary, focus, args.methods, out)
    print(summary.round(4).to_string(index=False))
    print('\nMacro averages:\n'+macro.round(4).to_string(index=False))
    (out/'evaluation_complete.ok').write_text('All selected pairs evaluated and outputs exported.\n', encoding='utf-8')

if __name__ == '__main__':
    main()
