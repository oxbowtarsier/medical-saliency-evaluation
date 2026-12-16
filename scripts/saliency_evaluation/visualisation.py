import numpy as np
import pandas as pd
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from ..analyse_training import LOCALISATION_CLASSES
from .evaluation_metrics import METRIC_REGISTRY

def save_panel(image, gt, panels, ident, label, probability, out, threshold):
    h, w = gt.shape
    # Thin original-resolution display to keep PNG size and memory reasonable.
    thumb = image.copy()
    thumb.thumbnail((850, 850), Image.Resampling.BILINEAR)

    extent = (0, w, h, 0)
    fig, axes = plt.subplots(1, 2 + len(panels), figsize=(3.1*(2+len(panels)), 4.2), layout='constrained') # Create enough subplots for each saliency method + original image and GT mask

    axes[0].imshow(thumb, cmap='gray', extent=extent); axes[0].set_title('Original CXR') # Display the original image in the first column

    mask_thumb = Image.fromarray(gt.astype(np.uint8)*255).resize(thumb.size, Image.Resampling.NEAREST) # Convert the GT boolean contents into grayscale values and resize to match the original CXR thumbnail size
    axes[1].imshow(mask_thumb, cmap='gray', vmin=0, vmax=255, extent=extent); axes[1].set_title('Expert mask') # Display GT tumbnail in second column

    for ax, (method, sal, hit, iou, peak) in zip(axes[2:], panels):
        ax.imshow(thumb, cmap='gray', extent=extent) # Show Original CXR
        ax.imshow(sal, cmap='inferno', vmin=0, vmax=1, alpha=.55, extent=extent) # Overlay salient heatmap onto the CXR

        if peak is not None:
            y, x = peak
            ax.scatter(x+.5, y+.5, marker='+', color='cyan', s=75, linewidths=1.8) # Plot most salient point on the image

        parts = []
        if hit is not None:
            parts.append('Hit' if hit else 'Miss')
        if iou is not None:
            parts.append(f'IoU {iou:.3f}')
        ax.set_title(method + ('\n' + ' | '.join(parts) if parts else ''), fontsize=11) # Set title and show localisation metrics

    for ax in axes: # Disable x axis since we are displaying images
        ax.axis('off')

    notes = []
    if any(p[3] is not None for p in panels):
        notes.append(f'IoU threshold {threshold:g}')
    if any(p[2] is not None for p in panels):
        notes.append('cyan cross = peak')
    fig.suptitle(f'{label} | {ident} | model probability {probability:.3f}' + ('\n' + '; '.join(notes) if notes else '')) # Give title to the full plot
    fig.savefig(out, dpi=220, bbox_inches='tight') # Save the figure to the 'out' directory
    plt.close(fig)


def make_plots(summary, focus, methods, out):
    for spec in METRIC_REGISTRY.values():
        for _, metric, label, direction in spec.summaries:

            if label is None or metric not in summary:
                continue

            plot_metric(summary, focus, methods, out, metric, label + (' ↓' if direction == 'lower' else ' ↑'))


def plot_metric(summary, focus, methods, out, metric, label):
    # Heatmap plots
    pivot = summary.pivot(index='pathology', columns='method', values=metric).reindex(index=LOCALISATION_CLASSES, columns=methods)
    fig, ax = plt.subplots(figsize=(8.6, 6), layout='constrained')

    im = ax.imshow(
        pivot.to_numpy(dtype=float),
        cmap='coolwarm' if metric == 'mean_deletion_gain' else 'viridis',
        vmin=-1 if metric == 'mean_deletion_gain' else 0,
        vmax=1, aspect='auto'
    )

    n = summary.groupby('pathology')['n'].first()

    ax.set(
        xticks=range(len(methods)),
        xticklabels=methods, yticks=range(len(pivot)),
        yticklabels=[f'{c} (n={int(n.get(c, 0))})' for c in pivot.index],
        title=label + ' by observation and method'
    )
    
    for i in range(len(pivot)):
        for j in range(len(methods)):
            v = pivot.iloc[i, j]

            ax.text(
                j,
                i,
                'N/A' if pd.isna(v) else f'{v:.3f}',
                ha='center',
                va='center',
                color='white' if pd.isna(v) or v < .5 else 'black',
                fontsize=10
            )

    fig.colorbar(im, ax=ax, shrink=.85)
    fig.savefig(out / f'{metric}_heatmap.png', dpi=300)
    plt.close(fig)

    # Bar plots for top 2 and bottom 2 performing classes
    classes = focus['high'] + focus['low']
    fig, ax = plt.subplots(figsize=(10, 4.8), layout='constrained')
    x = np.arange(len(classes))
    width = .8 / len(methods)
    for j, method in enumerate(methods):
        v = pivot.reindex(classes)[method].to_numpy(dtype=float)
        ax.bar(x + (j-(len(methods)-1)/2)*width, v, width, label=method)

    ax.set(
        xticks=x,
        xticklabels=[f'{c}\n({"high" if c in focus["high"] else "low"} AUROC)' for c in classes],
        ylim=(0, 1.08),
        ylabel=label,
        title='Evaluation across high- and low-AUROC observations'
    )

    ax.tick_params(axis='x', labelsize=9)
    ax.grid(axis='y', alpha=.2)
    ax.legend(loc='upper right')
    fig.savefig(out / f'{metric}_high_low.png', dpi=300)
    plt.close(fig)


def plot_deletion_curves(curves, out):
    fig, ax = plt.subplots(layout='constrained')

    for method, (fractions, scores) in curves.items():
        ax.plot(fractions, scores, label=method)

    ax.set(
        xlabel='Fraction of pixels deleted',
        ylabel='Target probability',
        ylim=(0, 1)
    )

    ax.legend()
    fig.savefig(out, dpi=220)
    plt.close(fig)