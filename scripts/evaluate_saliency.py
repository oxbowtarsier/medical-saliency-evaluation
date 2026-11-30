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

METHODS = ['Grad-CAM', 'Integrated Gradients', 'SmoothGrad']
PATIENT = re.compile(r'patient\d+', re.I)
IMAGE_ID = re.compile(r'(patient\d+)[/_\\](study\d+)[/_\\](view\d+_frontal)(?=$|\.)', re.I)


def image_id(value):
    match = IMAGE_ID.search(str(value))
    return '_'.join(match.groups()).lower() if match else None


def patient_id(value):
    match = PATIENT.search(str(value))
    if not match:
        raise ValueError(f'No patient identifier in {value}')
    return match.group().lower()


def mask_class(name):
    return 'Lung Opacity' if name == 'Airspace Opacity' else name


def build_index(root):
    index = {}
    for path in sorted(root.rglob('*')):
        if path.is_file() and path.suffix.lower() in {'.jpg', '.jpeg', '.png'}:
            ident = image_id(path)
            if ident is None:
                continue
            if ident in index:
                raise ValueError(f'Duplicate image ID {ident}: {index[ident]} and {path}. Use an image-only root for one split.')
            index[ident] = path
    if not index:
        raise ValueError(f'No frontal image IDs found in {root}')
    return index


def decode_mask(rle):
    from pycocotools import mask as coco_mask
    rle = dict(rle)
    if isinstance(rle['counts'], str):
        rle['counts'] = rle['counts'].encode('ascii')
    elif isinstance(rle['counts'], list):
        rle = coco_mask.frPyObjects(rle, *rle['size'])
    out = coco_mask.decode(rle)
    if out.ndim != 2 or tuple(out.shape) != tuple(rle['size']):
        raise ValueError('Expected one 2D RLE mask')
    return out.astype(bool)


def normalise_map(array):
    array = np.asarray(array, dtype=np.float32)
    if not np.isfinite(array).all():
        raise ValueError('Non-finite saliency values')
    lo, hi = float(array.min()), float(array.max())
    if hi - lo <= 1e-12:
        return np.zeros_like(array), True
    return (array - lo) / (hi - lo), False


def resize_map(array, shape):
    return F.interpolate(torch.from_numpy(np.ascontiguousarray(array))[None, None],
                         size=shape, mode='bilinear', align_corners=False)[0, 0].numpy()


def score_map(array, gt, threshold):
    """Score on the native GT grid. Flat maps are failures, not arbitrary hits."""
    array, flat = normalise_map(resize_map(array, gt.shape))
    if not gt.any():
        raise ValueError('Empty ground-truth mask passed to scoring')
    if flat:
        return 0, 0., None, True, 0., array
    y, x = np.unravel_index(array.argmax(), array.shape)
    pred = array >= threshold
    hit = int(gt[y, x])
    iou = float(np.count_nonzero(pred & gt) / np.count_nonzero(pred | gt))
    return hit, iou, (int(y), int(x)), False, float(pred.mean()), array


class Explainer:
    def __init__(self, model, layer, steps=32, samples=25, noise_std=.1, chunk=4):
        self.model, self.layer = model, layer
        self.steps, self.samples = steps, samples
        self.noise_std, self.chunk = noise_std, chunk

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
        if method == 'Grad-CAM': return self.grad_cam(x, target)
        if method == 'Integrated Gradients': return self.integrated_gradients(x, target, baseline)
        if method == 'SmoothGrad': return self.smoothgrad(x, target, seed)
        raise ValueError(method)


def stable_seed(seed, ident, label):
    return int.from_bytes(hashlib.sha256(f'{seed}:{ident}:{label}'.encode()).digest()[:4], 'little')


def save_panel(image, gt, panels, ident, label, probability, out, threshold):
    h, w = gt.shape
    # Thin original-resolution display to keep PNG size and memory reasonable.
    thumb = image.copy(); thumb.thumbnail((850, 850), Image.Resampling.BILINEAR)
    extent = (0, w, h, 0)
    fig, axes = plt.subplots(1, 2 + len(panels), figsize=(3.1*(2+len(panels)), 4.2), layout='constrained')
    axes[0].imshow(thumb, cmap='gray', extent=extent); axes[0].set_title('Original CXR')
    mask_thumb = Image.fromarray(gt.astype(np.uint8)*255).resize(thumb.size, Image.Resampling.NEAREST)
    axes[1].imshow(mask_thumb, cmap='gray', vmin=0, vmax=255, extent=extent); axes[1].set_title('Expert mask')
    for ax, (method, sal, hit, iou, peak) in zip(axes[2:], panels):
        ax.imshow(thumb, cmap='gray', extent=extent)
        ax.imshow(sal, cmap='inferno', vmin=0, vmax=1, alpha=.55, extent=extent)
        if peak is not None:
            y, x = peak; ax.scatter(x+.5, y+.5, marker='+', color='cyan', s=75, linewidths=1.8)
        ax.set_title(f'{method}\n{"Hit" if hit else "Miss"} | IoU {iou:.3f}', fontsize=11)
    for ax in axes: ax.axis('off')
    fig.suptitle(f'{label} | {ident} | model probability {probability:.3f}\nIoU threshold {threshold:g}; cyan cross = peak')
    fig.savefig(out, dpi=220, bbox_inches='tight'); plt.close(fig)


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
    p.add_argument('--run-dir', type=Path, required=True)
    p.add_argument('--images', type=Path, required=True, help='Image-only root for one CheXlocalize split')
    p.add_argument('--masks', type=Path, required=True, help='Official gt_segmentations_val/test.json')
    p.add_argument('--output-dir', type=Path, required=True)
    p.add_argument('--split', choices=['val', 'test'], required=True)
    p.add_argument('--threshold', type=float, default=.5)
    p.add_argument('--ig-steps', type=int, default=32)
    p.add_argument('--sg-samples', type=int, default=25)
    p.add_argument('--sg-noise', type=float, default=.1, help='Gaussian SD in normalized input units')
    p.add_argument('--chunk', type=int, default=4)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--max-per-class', type=int, default=0, help='0 = all; nonzero = smoke/pilot only')
    p.add_argument('--panels-per-class', type=int, default=2)
    p.add_argument('--device', choices=['auto', 'cpu', 'cuda'], default='auto')
    p.add_argument('--methods', nargs='+', choices=METHODS, default=METHODS)
    args = p.parse_args()
    if not 0 < args.threshold <= 1 or min(args.ig_steps, args.sg_samples, args.chunk) < 1 or args.sg_noise < 0 or min(args.max_per_class, args.panels_per_class) < 0:
        p.error('Invalid threshold, sample count, chunk or noise')
    if len(set(args.methods)) != len(args.methods): p.error('Duplicate methods')
    if not args.images.is_dir() or not args.masks.is_file(): p.error('Check image root and mask file')
    if args.masks.name != f'gt_segmentations_{args.split}.json':
        p.error('Mask filename does not match declared split; use official JSON filename')
    out = args.output_dir
    if out.exists() and any(out.iterdir()): raise FileExistsError(f'Use an empty or new output directory: {out}')
    out.mkdir(parents=True, exist_ok=True); (out / 'panels').mkdir()
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    device = torch.device(('cuda' if torch.cuda.is_available() else 'cpu') if args.device == 'auto' else args.device)
    if device.type == 'cuda' and not torch.cuda.is_available(): raise RuntimeError('CUDA requested but unavailable')
    if device.type == 'cuda':
        torch.cuda.manual_seed_all(args.seed); torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
    from torchvision import transforms, __version__ as tv_version
    from torchvision.models import resnet50
    from pycocotools import mask as _unused  # fail before evaluation if dependency absent
    ckpt_path = args.run_dir / 'best.pt'
    ckpt = torch.load(ckpt_path, map_location='cpu', weights_only=True)
    if ckpt['architecture'] != 'resnet50': raise ValueError('Checkpoint is not ResNet50')
    names = ckpt['class_names']; size = int(ckpt['image_size']); norm = ckpt['normalization']
    if not set(LOCALISATION_CLASSES).issubset(names): raise ValueError('Missing required classifier classes')
    metrics = pd.read_csv(args.run_dir / 'metrics.csv')
    epoch = int(ckpt['epoch']) + 1
    ranking, row = rank_classes(metrics, epoch)
    if not np.isclose(row['mean_auc'], ckpt['validation_auc']): raise ValueError('Metrics/checkpoint mismatch')
    for c in LOCALISATION_CLASSES:
        value = ckpt['per_class_auc'][c]
        if (value is None and not pd.isna(ranking[c])) or (value is not None and not np.isclose(value, ranking[c])):
            raise ValueError(f'Checkpoint/CSV mismatch: {c}')
    eligible = ranking.reindex(LOCALISATION_CLASSES).dropna().sort_values(ascending=False, kind='stable')
    if len(eligible) < 4: raise ValueError('Fewer than four eligible classes have AUROC')
    focus = {'high': eligible.head(2).index.tolist(), 'low': eligible.tail(2).index.tolist()}
    model = resnet50(weights=None); model.fc = torch.nn.Linear(model.fc.in_features, len(names))
    model.load_state_dict(ckpt['model_state_dict'], strict=True); del ckpt
    model = model.to(device).eval()
    for parameter in model.parameters(): parameter.requires_grad_(False)
    transform = transforms.Compose([transforms.Resize((size, size)), transforms.ToTensor(), transforms.Normalize(norm['mean'], norm['std'])])
    baseline = (-torch.tensor(norm['mean'], device=device) / torch.tensor(norm['std'], device=device)).view(1, 3, 1, 1).expand(1, 3, size, size)
    explainer = Explainer(model, model.layer4[-1], args.ig_steps, args.sg_samples, args.sg_noise, args.chunk)
    with args.masks.open(encoding='utf-8') as f: annotations = json.load(f)
    index = build_index(args.images)
    # Check the entire annotated frontal population against BOTH classifier splits.
    classifier_patients = set()
    for filename in ['train_split.csv', 'val_split.csv']:
        split = pd.read_csv(args.run_dir / filename, usecols=['Path'])
        classifier_patients.update(split['Path'].map(patient_id))
    annotation_ids = {image_id(k): k for k in annotations if image_id(k) is not None}
    if len(annotation_ids) != sum(image_id(k) is not None for k in annotations): raise ValueError('Duplicate annotation IDs')
    if not annotation_ids: raise ValueError('No frontal annotation IDs')
    overlap = {patient_id(k) for k in annotation_ids} & classifier_patients
    if overlap: raise ValueError(f'Patient overlap with classifier training/internal validation: {sorted(overlap)[:10]}')
    missing = sorted(set(annotation_ids) - set(index))
    if missing: raise FileNotFoundError(f'{len(missing)} annotated frontal images missing: {missing[:8]}. Check split and image root.')
    # Enumerate non-empty positive masks without keeping the full native masks in RAM.
    cases = {c: [] for c in LOCALISATION_CLASSES}
    observed = set()
    for ident, key in sorted(annotation_ids.items()):
        seen = set()
        for raw_label, rle in annotations[key].items():
            label = mask_class(raw_label)
            if label not in cases: continue
            if label in seen: raise ValueError(f'Duplicate class mapping for {ident}: {label}')
            seen.add(label); observed.add(label)
            if decode_mask(rle).any(): cases[label].append((ident, raw_label))
    absent = set(cases) - observed
    if absent: raise ValueError(f'Expected annotation classes absent: {sorted(absent)}')
    selected, panel_cases = [], set()
    for label, items in cases.items():
        rng = random.Random(stable_seed(args.seed, 'sampling', label))
        n = len(items)
        if args.max_per_class and n > args.max_per_class: items = sorted(rng.sample(items, args.max_per_class))
        panel_cases.update((label, ident) for ident, _ in rng.sample(items, min(len(items), args.panels_per_class)))
        selected.extend((label, ident, raw) for ident, raw in items)
        print(f'{label}: {len(items)}/{n} positive annotated frontal cases', flush=True)
    if not selected: raise ValueError('No positive cases')
    config = vars(args).copy(); config.update({'device_used': str(device), 'torch_version': torch.__version__, 'torchvision_version': tv_version,
        'numpy_version': np.__version__, 'pandas_version': pd.__version__, 'python_version': sys.version,
        'checkpoint_epoch': epoch, 'checkpoint_sha256': hashlib.file_digest(ckpt_path.open('rb'), 'sha256').hexdigest() if hasattr(hashlib,'file_digest') else None,
        'class_names': names, 'image_size': size, 'normalization': norm, 'focus_classes': focus,
        'mask_file_sha256': hashlib.sha256(args.masks.read_bytes()).hexdigest(),
        'n_frontal_annotated_images': len(annotation_ids), 'patient_overlap': len(overlap),
        'ig_baseline': 'black image in normalized coordinates', 'ig_reduction': 'absolute channel sum',
        'sg_reduction': 'absolute channel sum of mean signed gradients', 'gradcam_layer': 'layer4[-1]',
        'target': 'pre-sigmoid logit', 'population': 'positive nonempty masks; no confidence filter',
        'note': 'GPU numerical reproducibility is not guaranteed across devices or versions'})
    (out / 'evaluation_config.json').write_text(json.dumps(config, indent=2, default=str), encoding='utf-8')
    pd.DataFrame([{'pathology': label, 'image_id': ident, 'image_path': str(index[ident]), 'annotation_class': raw,
                   'panel_selected': (label, ident) in panel_cases} for label, ident, raw in selected]).to_csv(out / 'evaluation_manifest.csv', index=False)
    # Group cases by image, so the same image is opened and its probabilities calculated once.
    grouped = {}
    for label, ident, raw in selected: grouped.setdefault(ident, []).append((label, raw))
    rows = []
    print(f'Device: {device}; {len(selected)} image-class pairs; {len(selected)*len(args.methods)} explanations', flush=True)
    import csv
    with (out / 'per_image_metrics.csv').open('w', newline='', encoding='utf-8') as f:
        writer = None
        for i, (ident, targets) in enumerate(sorted(grouped.items()), 1):
            with Image.open(index[ident]) as source: image = source.convert('RGB')
            x = transform(image)[None].to(device)
            with torch.no_grad(): probabilities = model(x).sigmoid()[0].cpu().numpy()
            for label, raw in targets:
                gt = decode_mask(annotations[annotation_ids[ident]][raw]); h, w = gt.shape
                ratio = (image.width / image.height) / (w / h)
                if abs(ratio - 1) > .025:
                    raise ValueError(f'Image/mask aspect ratio mismatch for {ident}: image {image.size}, mask {(w,h)}. Use matching uncropped images.')
                target = names.index(label); probability = float(probabilities[target]); panels = []
                for method in args.methods:
                    sal = explainer.explain(x, target, baseline, stable_seed(args.seed, ident, label), method)
                    hit, iou, peak, flat, pred_area, native = score_map(sal, gt, args.threshold)
                    record = {'image_id': ident, 'patient_id': patient_id(ident), 'pathology': label, 'method': method,
                              'pointing_game_hit': hit, 'iou': iou, 'probability': probability, 'gt_area_fraction': float(gt.mean()),
                              'pred_area_fraction': pred_area, 'flat_map': flat, 'peak_y': None if peak is None else peak[0],
                              'peak_x': None if peak is None else peak[1], 'mask_height': h, 'mask_width': w}
                    if writer is None:
                        writer = csv.DictWriter(f, fieldnames=list(record)); writer.writeheader()
                    writer.writerow(record); f.flush(); rows.append(record)
                    if (label, ident) in panel_cases:
                        scale = min(1, 850 / max(h,w)); shape = (max(1, round(h*scale)), max(1, round(w*scale)))
                        panels.append((method, resize_map(native, shape), hit, iou, peak))
                    del native
                if panels:
                    save_panel(image, gt, panels, ident, label, probability, out/'panels'/f'{label.replace(" ","_")}__{ident}.png', args.threshold)
            if i % 10 == 0 or i == len(grouped): print(f'Images complete: {i}/{len(grouped)}', flush=True)
    frame = pd.DataFrame(rows)
    if len(frame) != len(selected)*len(args.methods) or frame.duplicated(['image_id','pathology','method']).any(): raise ValueError('Incomplete or duplicate results')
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
    print(summary.round(4).to_string(index=False)); print('\nMacro averages:\n'+macro.round(4).to_string(index=False))
    (out/'evaluation_complete.ok').write_text('All selected pairs evaluated and outputs exported.\n', encoding='utf-8')

if __name__ == '__main__':
    main()
