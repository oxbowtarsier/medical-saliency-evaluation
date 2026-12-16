import numpy as np
from .common import normalise_map, resize_map


def identity(ctx):
    repeat_seed = (ctx.seed + 1) % (2**32) # new pseudorandom seed for identity check

    repeated = ctx.explainer.explain( # Apply explanation method to the input with the new seed
        ctx.x,
        ctx.target,
        ctx.baseline,
        repeat_seed,
        ctx.method
    )

    first, flat_first = ctx.input_map # Extract the saliency map and the flat flag from the initial explanation's application
    second, flat_second = normalise_map(resize_map(repeated, ctx.x.shape[-2:])) # Upsample and normalize the repeat explanation to match input dimensions

    diff = first.astype(np.float64) - second.astype(np.float64) # Calculate the pairwise difference between salient values in each explanation
    l2 = float(np.linalg.norm(diff.ravel())) # Unravel the salient differences into a 1D vector and calculate the euclidean distance (l2 norm) as per skiarov's study

    rmse = l2 / np.sqrt(diff.size) # Additionally compute the Root mean squared error to allow for comparison against models with different input dimensions

    return dict(
        identity_repeat_seed=repeat_seed,
        identity_hit=int(l2 <= ctx.identity_threshold), # Evaluate whether difference between explanations is too far apart (> threshold)
        identity_rmse=float(rmse),
        identity_l2=l2,
        identity_both_flat=bool(flat_first and flat_second)
    ) # Report second seed, identity pass/fail, rmse/l2, and whether both explanations were flat
