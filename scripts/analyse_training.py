#Inspect the actual selected checkpoint and export classifier plots.
import argparse
from pathlib import Path
import json
import numpy as np
import pandas as pd
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

LOCALISATION_CLASSES = [
    'Enlarged Cardiomediastinum', 'Cardiomegaly', 'Lung Opacity',
    'Lung Lesion', 'Edema', 'Consolidation', 'Atelectasis',
    'Pneumothorax', 'Pleural Effusion', 'Support Devices',
] # 4 of the original classes don't have ground-truth masks


def rank_classes(metrics, epoch): # Rank per-class performance
    rows = metrics.loc[metrics['epoch'] == epoch] # Extract the metrics corresponding to the particular epoch
    if len(rows) != 1: # Should only expect one row per epoch
        raise ValueError(f'Expected one metrics row for checkpoint epoch {epoch}; found {len(rows)}')
    
    row = rows.iloc[0] # Move inside the row

    scores = pd.Series({c[4:]: row[c] for c in metrics if c.startswith('auc_')}, dtype=float) # Ignore first 4 columns and extract only those whose title starts with auc_

    return scores.sort_values(ascending=False, na_position='last'), row


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--run-dir', type=Path, required=True) # Directory containing checkpoint information
    p.add_argument('--output-dir', type=Path, required=True) # Output directory for per-epoch and best-run metrics visualised
    args = p.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True) # Create the output directory if it doesn't already exist

    metrics = pd.read_csv(args.run_dir / 'metrics.csv').sort_values('epoch') # Read the metrics csv file within the run directory
    if metrics.empty or metrics['epoch'].duplicated().any():
        raise ValueError('Empty or duplicate epoch rows; inspect metrics.csv')
    
    ckpt = torch.load(args.run_dir / 'best.pt', map_location='cpu', weights_only=True) # Extract checkpoint weights from the best run

    epoch = int(ckpt['epoch']) + 1  # Training script uses zero-based checkpoint epochs

    auc, row = rank_classes(metrics, epoch) # Extract the ranked auc scores and complete set of metrics from the best epoch
    
    if not np.isclose(row['mean_auc'], ckpt['validation_auc']): # Cross reference the documented epoch metrics with the checkpoint's cached validation performance (should match)
        raise ValueError('Checkpoint and metrics disagree')
    
    for name, value in ckpt['per_class_auc'].items(): # Also cross references documented per-class metrics
        if name not in auc or (value is None and not pd.isna(auc[name])) or (value is not None and not np.isclose(auc[name], value)):
            raise ValueError(f'Checkpoint and CSV disagree: {name}')
        
    if not np.isclose(row['mean_auc'], metrics['mean_auc'].max()): # Ensure that the mean_auc for the best checkpoint corresponds to the best mean_auc across all epochs
        print('WARNING: best.pt does not match maximum logged AUROC; investigate before evaluation')

    del ckpt # Delete checkpoint object since all data has been extracted into separate variables

    ranking = auc.rename('validation_auroc').rename_axis('pathology').reset_index() # Reformat series into a dataframe with the following headers
    ranking['chexlocalize_eligible'] = ranking['pathology'].isin(LOCALISATION_CLASSES) # Add column corresponding to whether the pathology has cheXlocalize ground truth masks
    ranking.to_csv(args.output_dir / 'class_auroc.csv', index=False) # Write dataframe to csv file without index column

    eligible = auc.reindex(LOCALISATION_CLASSES).dropna().sort_values(ascending=False, kind='stable') # Extract only the auc metrics corresponding to the pathologies inlcuded in LOCALISATION_CLASSES
    if len(eligible) < 4: # Need at least 4 classes so that it is possible to visualise saliency performance on best and worst classes
        raise ValueError('Need at least four eligible classes with valid AUROC')
    
    focus = {
        'checkpoint_epoch': epoch,
        'selection_mean_auroc': float(row['mean_auc']),
        'high': eligible.head(2).index.tolist(),
        'low': eligible.tail(2).index.tolist()
    }

    (args.output_dir / 'focus_classes.json').write_text(json.dumps(focus, indent=2), encoding='utf-8') # Store information about the target classes for closer investigation

    print(metrics[['epoch', 'train_loss', 'val_loss', 'mean_auc']].to_string(index=False))
    print(f'\nSelected checkpoint: epoch {epoch}, five-class mean AUROC {row["mean_auc"]:.4f}')
    print(ranking.to_string(index=False)); print(json.dumps(focus, indent=2)) # General print statements

    # Use exact epoch tick labels, and highlight the selected epoch.
    for columns, labels, ylabel, filename in [ # Plotting information and file output names
        (['train_loss', 'val_loss'], ['Training', 'Internal validation'], 'Masked BCE loss', 'learning_curves.png'),
        (['mean_auc'], ['Five-class mean AUROC'], 'Internal validation AUROC', 'validation_auroc.png'),
    ]:
        fig, ax = plt.subplots(figsize=(8, 4.5), layout='constrained') # Create subplot

        for c, label in zip(columns, labels):
            ax.plot(metrics['epoch'], metrics[c], 'o-', label=label, linewidth=2)

        ax.axvline(epoch, linestyle='--', color='0.4', label=f'Best checkpoint (epoch {epoch})')
        ax.set(
            xlabel='Epoch',
            ylabel=ylabel,
            xticks=metrics['epoch']
        )

        if columns == ['mean_auc']:
            ax.set_ylim(0, 1)

        ax.grid(alpha=.25); ax.legend()
        fig.savefig(args.output_dir / filename, dpi=300)
        plt.close(fig)

    ordered = ranking.dropna(subset=['validation_auroc']).sort_values('validation_auroc')
    fig, ax = plt.subplots(figsize=(9, 6), layout='constrained') # barplot for per-class auc

    bars = ax.barh(
        ordered['pathology'], 
        ordered['validation_auroc'],
        color=['#236b8e' if x else '#aeb7c2' for x in ordered['chexlocalize_eligible']])
    
    ax.bar_label(bars, fmt='%.3f', padding=3, fontsize=8)
    ax.axvline(.5, color='0.4', linestyle='--')

    ax.set(
        xlim=(0, 1.08),
        xlabel='AUROC',
        title=f'Internal validation: best checkpoint (epoch {epoch})'
    )

    ax.text(.99, .02, 'Blue: CheXlocalize-eligible', transform=ax.transAxes, ha='right', fontsize=9)
    fig.savefig(args.output_dir / 'per_class_auroc.png', dpi=300)
    plt.close(fig)

if __name__ == '__main__':
    main()
