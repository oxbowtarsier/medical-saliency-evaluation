import hashlib
import json
import random
import sys
import numpy as np
import pandas as pd
import torch
from torchvision import __version__ as tv_version

def stable_seed(seed, ident, label):
    return int.from_bytes(hashlib.sha256(f'{seed}:{ident}:{label}'.encode()).digest()[:4], 'little') # Generate a seed using a hash of the following arguments


def setup_run(args):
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

    return out, device


def write_config(
        args,
        out,
        device,
        epoch,
        ckpt_path,
        names,
        size,
        norm,
        focus,
        annotation_ids,
        overlap,
        selected,
        index,
        panel_cases
    ):

    config = vars(args).copy()
    config.update({'device_used': str(device), 'torch_version': torch.__version__, 'torchvision_version': tv_version,
        'numpy_version': np.__version__, 'pandas_version': pd.__version__, 'python_version': sys.version,
        'checkpoint_epoch': epoch, 'checkpoint_sha256': hashlib.file_digest(ckpt_path.open('rb'), 'sha256').hexdigest() if hasattr(hashlib,'file_digest') else None,
        'class_names': names, 'image_size': size, 'normalization': norm, 'focus_classes': focus,
        'mask_file_sha256': hashlib.sha256(args.masks.read_bytes()).hexdigest(),
        'n_frontal_annotated_images': len(annotation_ids), 'patient_overlap': len(overlap),
        'ig_baseline': 'black image in normalized coordinates', 'ig_reduction': 'absolute channel sum',
        'gbp_reduction': 'absolute channel sum', 'score_cam_layer': 'layer4[-1]', 'deletion_baseline': 'black in normalized coordinates', 'deletion_score': 'target sigmoid probability', 'identity_preprocessing': 'input-grid independent min-max; Euclidean L2 (RMSE also reported)', 'identity_seed_policy': 'distinct deterministic per-case seeds', 'deletion_tie_policy': 'seeded random tie order shared across methods', 'deletion_random_control': 'one seeded random permutation per image-class pair', 'flat_map_grid': 'native mask grid if localisation selected; model input grid otherwise', 'gradcam_layer': 'layer4[-1]',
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


