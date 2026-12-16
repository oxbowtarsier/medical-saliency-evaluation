from dataclasses import dataclass, field
from functools import cached_property
import numpy as np
import torch
from .common import prepare_map, normalise_map, resize_map
from .localisation import pointing_game, iou
from .faithfulness import deletion
from .consistency import identity

@dataclass
class MetricContext:
    sal: np.ndarray
    gt: np.ndarray
    x: torch.Tensor
    model: torch.nn.Module
    target: int
    baseline: torch.Tensor
    explainer: object
    method: str
    seed: int
    threshold: float
    deletion_steps: int
    deletion_batch_size: int
    identity_threshold: float
    curves: dict = field(default_factory=dict)
    case_cache: dict = field(default_factory=dict)

    @cached_property
    def native_map(self):
        return prepare_map(self.sal, self.gt)

    @property
    def native(self):
        return self.native_map[0]

    @property
    def flat(self):
        return self.native_map[1]

    @cached_property
    def input_map(self):
        return normalise_map(resize_map(self.sal, self.x.shape[-2:]))

@dataclass(frozen=True)
class MetricSpec:
    function: object
    # (per-case column, class-summary column, display label, favorable direction)
    summaries: tuple

METRIC_REGISTRY = {
    'pointing_game': MetricSpec(pointing_game, (('pointing_game_hit', 'pointing_game_accuracy', 'Pointing Game accuracy', 'higher'),)),
    'iou': MetricSpec(iou, (('iou', 'mean_iou', 'Mean IoU', 'higher'), ('pred_area_fraction', 'mean_pred_area_fraction', None, None))),
    'deletion': MetricSpec(deletion, (('deletion_auc', 'mean_deletion_auc', 'Mean deletion AUC', 'lower'), ('random_deletion_auc', 'mean_random_deletion_auc', None, None), ('deletion_gain', 'mean_deletion_gain', 'Deletion gain vs random', 'higher'))),
    'identity': MetricSpec(identity, (('identity_hit', 'identity_accuracy', 'Identity rate', 'higher'), ('identity_rmse', 'mean_identity_rmse', 'Identity RMSE', 'lower'), ('identity_l2', 'mean_identity_l2', None, None), ('identity_both_flat', 'identity_both_flat_fraction', None, None))),
}
EVALUATIONS = list(METRIC_REGISTRY)


def evaluate_metrics(ctx, evaluations):
    record = {'flat_map': ctx.flat if any(name in evaluations for name in ('pointing_game', 'iou')) else ctx.input_map[1]}
    for name in evaluations:
        record.update(METRIC_REGISTRY[name].function(ctx))
    return record
