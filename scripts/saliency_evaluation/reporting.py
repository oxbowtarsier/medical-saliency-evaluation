import numpy as np
from .evaluation_metrics import METRIC_REGISTRY
from .visualisation import make_plots

def summarise_results(frame, ranking, focus, methods, out):
    #Aggregate only metrics present in the selected evaluation run.

    aggregations = dict(
        n=('image_id', 'size'),
        n_patients=('patient_id', 'nunique'),
        mean_gt_area_fraction=('gt_area_fraction', 'mean'),
        flat_maps=('flat_map', 'sum')
    ) # General aggregation information across entire dataset

    macro_aggregations = dict(n_classes=('pathology', 'nunique'), n_pairs=('n', 'sum'))

    for spec in METRIC_REGISTRY.values():
        for column, name, label, direction in spec.summaries:
            if column in frame:
                aggregations[name] = (column, 'mean')
                if label is not None:
                    macro_aggregations['macro_' + name] = (name, 'mean')

    summary = frame.groupby(['pathology', 'method'], as_index=False).agg(**aggregations)
    summary['validation_auroc'] = summary['pathology'].map(ranking)
    summary['auroc_group'] = np.select([summary['pathology'].isin(focus['high']),summary['pathology'].isin(focus['low'])], ['high','low'], default='other')
    summary.to_csv(out/'per_class_metrics.csv', index=False)

    macro = summary.groupby('method', as_index=False).agg(**macro_aggregations)
    macro.to_csv(out/'macro_metrics.csv', index=False)

    summary[summary['auroc_group'].isin(['high','low'])].to_csv(out/'high_low_metrics.csv', index=False)

    make_plots(summary, focus, methods, out) # Plot the calculated results
    print(summary.round(4).to_string(index=False))
    print('\nMacro averages:\n'+macro.round(4).to_string(index=False))
    (out/'evaluation_complete.ok').write_text('All selected pairs evaluated and outputs exported.\n', encoding='utf-8')


