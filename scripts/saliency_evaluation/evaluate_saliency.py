"""Paired CheXlocalize saliency evaluation."""
import argparse
import csv
from contextlib import nullcontext
from pathlib import Path
import pandas as pd
from PIL import Image
import torch

from .saliency_methods import METHODS
from .dataset_utils import load_cases, decode_mask, patient_id
from .experiment_utils import setup_run, write_config, stable_seed
from .model_utils import load_model
from .evaluation_metrics import EVALUATIONS, MetricContext, evaluate_metrics
from .evaluation_metrics.common import resize_map
from .visualisation import save_panel, plot_deletion_curves
from .reporting import summarise_results

def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run-dir', type=Path, required=True) # Path for model configuration directory
    p.add_argument('--images', type=Path, required=True, help='Image-only root for one CheXlocalize split') # Path for CheXlocalize images (CheXpert validation set)
    p.add_argument('--masks', type=Path, required=True, help='Official gt_segmentations_val/test.json') # Path for json file encoding ground truth regions for each image
    p.add_argument('--output-dir', type=Path, required=True) # Results directory
    p.add_argument('--split', choices=['val', 'test'], required=True) # validation or test set?
    p.add_argument('--threshold', type=float, default=.5)
    p.add_argument('--ig-steps', type=int, default=32)
    p.add_argument('--chunk', type=int, default=4)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--max-per-class', type=int, default=0, help='0 = all; nonzero = smoke/pilot only') # How many instances should be tested per class?
    p.add_argument('--panels-per-class', type=int, default=2) # How many panel comparison images should be generated?
    p.add_argument('--device', choices=['auto', 'cpu', 'cuda'], default='auto')
    p.add_argument('--methods', nargs='+', choices=METHODS, default=METHODS) # argument determining saliency methods used
    p.add_argument('--evaluations', nargs='+', choices=EVALUATIONS, default=EVALUATIONS)
    p.add_argument('--score-cam-batch-size', type=int, default=16)
    p.add_argument('--deletion-steps', type=int, default=100)
    p.add_argument('--deletion-batch-size', type=int, default=8)
    p.add_argument('--identity-threshold', type=float, default=.05)
    args = p.parse_args()

    if not 0 < args.threshold <= 1 or min(args.ig_steps, args.chunk, args.score_cam_batch_size, args.deletion_steps, args.deletion_batch_size) < 1 or not 0 <= args.identity_threshold < float("inf") or min(args.max_per_class, args.panels_per_class) < 0: # Validate constraints on terminal arguments have been met
        p.error('Invalid threshold, sample count, chunk or noise')

    if len(set(args.evaluations)) != len(args.evaluations):
        p.error('Duplicate evaluations')

    if len(set(args.methods)) != len(args.methods): # Ensure that a saliency methods hasnt been listed twice
        p.error('Duplicate methods')

    if not args.images.is_dir() or not args.masks.is_file(): # Validate that image directory and mask json file exist
        p.error('Check image root and mask file')

    if args.masks.name != f'gt_segmentations_{args.split}.json': # Cross-reference mask path with the assumed path relative to the specified data split
        p.error('Mask filename does not match declared split; use official JSON filename')

    return args


def run_evaluations(
        args, 
        out,
        device,
        model,
        transform,
        baseline,
        explainer,
        names,
        annotations,
        index,
        annotation_ids,
        selected,
        panel_cases
    ):

    # Group cases by image, so the same image is opened and its probabilities calculated once.
    grouped = {}
    for label, ident, raw in selected:
        grouped.setdefault(ident, []).append((label, raw))

    rows = []
    print(f'Device: {device}; {len(selected)} image-class pairs; {len(selected)*len(args.methods)} explanations', flush=True) # General print info

    with (out / 'per_image_metrics.csv').open('w', newline='', encoding='utf-8') as f, (out / 'deletion_curves.csv').open('w', newline='', encoding='utf-8') if 'deletion' in args.evaluations else nullcontext() as cf: # Open csv file to write performance metrics into for each image

        curve_writer = csv.writer(cf) if cf is not None else None
        if curve_writer is not None:
            curve_writer.writerow(["image_id", "pathology", "method", "fraction_deleted", "probability"]) # Per image/deletion dAUC metric columns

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

                curves = {}
                case_cache = {}
                panels = [] # Array storing the example images to be displayed

                for method in args.methods:
                    sal = explainer.explain(
                        x,
                        target,
                        baseline,
                        stable_seed(args.seed, ident, label),
                        method
                    ) # Apply saliency methods using the explainer class

                    ctx = MetricContext(
                        sal=sal,
                        gt=gt,
                        x=x,
                        model=model,
                        target=target,
                        baseline=baseline,
                        explainer=explainer,
                        method=method,
                        seed=stable_seed(args.seed, ident, label),
                        threshold=args.threshold,
                        deletion_steps=args.deletion_steps,
                        deletion_batch_size=args.deletion_batch_size,
                        identity_threshold=args.identity_threshold,
                        case_cache=case_cache
                    ) # Pass explanation and corresponding context into MetricContext so that evaluations can be conducted separately

                    scores = evaluate_metrics(ctx, args.evaluations) # Evaluate the specified metrics for the specific context instance

                    native = ctx.native if (label, ident) in panel_cases else None

                    if 'deletion' in ctx.curves: # Extracts the deletion metrics from the context instance if the dAUC was performed
                        fractions, values = ctx.curves['deletion']

                        for fraction, value in zip(fractions, values):
                            curve_writer.writerow([ident, label, method, fraction, value]) # Write each deletion-prediction pair to a row of the curves csv file
                        curves[method] = (fractions, values) # Write the end-to-end plot for the input to the set of curves corresponding to the given saliency method

                    record = { # Performance of the image with saliency method applied logged alongside input and config info
                        'image_id': ident,
                        'patient_id': patient_id(ident),
                        'pathology': label, 'method': method,
                        'probability': probability,
                        'gt_area_fraction': float(gt.mean()),
                        'mask_height': h, 'mask_width': w,
                        **scores,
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
                        peak = None if scores.get('peak_y') is None else (scores['peak_y'], scores['peak_x'])
                        panels.append((
                            method, 
                            resize_map(native, shape),
                            scores.get('pointing_game_hit'),
                            scores.get('iou'),
                            peak
                        )) # Append information to be included in visual plot

                    del native, ctx # Context no longer needed since results are now locally recorded

                if curves:
                    rf, rs = case_cache['random_deletion_curve'] # Extract the random deletion curve corresponding to the image and target class
                    for fraction, value in zip(rf, rs):
                        curve_writer.writerow([ident, label, 'Random order', fraction, value]) # Simultaneously store the random deletions corresponding to each image and threshold for further analysis of each saliency method

                if panels and curves: # Write end-to-end plot to curves array and plot all saliency methods + random deletion curves side-by-side
                    curves['Random order'] = case_cache['random_deletion_curve']
                    plot_deletion_curves(curves, out/'panels'/f'{label.replace(" ", "_")}__{ident}__deletion.png')
                if panels:
                    save_panel(image, gt, panels, ident, label, probability, out/'panels'/f'{label.replace(" ","_")}__{ident}.png', args.threshold) # Save panel comparing each saliency method on selected CXR

            if i % 10 == 0 or i == len(grouped): # Print status of processed images after every 10th ident has been processed
                print(f'Images complete: {i}/{len(grouped)}', flush=True)

    frame = pd.DataFrame(rows)

    if len(frame) != len(selected)*len(args.methods) or frame.duplicated(['image_id','pathology','method']).any():
        raise ValueError('Incomplete or duplicate results')

    return frame


def main():
    args = parse_args()

    out, device = setup_run(args)

    (
        model,
        transform,
        baseline,
        explainer,
        names,
        ranking,
        focus,
        epoch,
        size,
        norm,
        ckpt_path
    ) = load_model(args, device)

    annotations, index, annotation_ids, overlap, selected, panel_cases = load_cases(args)

    write_config(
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
    )

    frame = run_evaluations(
        args,
        out,
        device,
        model,
        transform,
        baseline,
        explainer,
        names,
        annotations,
        index,
        annotation_ids,
        selected,
        panel_cases
    )
    
    summarise_results(frame, ranking, focus, args.methods, out)


if __name__ == '__main__':
    main()
