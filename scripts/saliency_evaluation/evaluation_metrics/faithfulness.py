import numpy as np
import torch

@torch.no_grad()
def deletion_curve(model, x, target, baseline, order, steps=100, batch_size=8):
    #Cumulative pixel removal; order is a permutation of spatial indices.

    n = x.shape[-2] * x.shape[-1] # Determine input image area from final two dimension sizes
    if not 1 <= steps <= n or batch_size < 1:
        raise ValueError('Invalid deletion steps or batch size')
    
    counts = np.arange(steps + 1, dtype=np.int64) * n // steps # Calculate how many salient pixels should be removed from the image each iteration (increasing in intervals of 1%)

    rank = torch.empty(n, dtype=torch.long, device=x.device)
    rank[torch.as_tensor(order, device=x.device)] = torch.arange(n, device=x.device) # Place order into a tensor, which contains the flattened pixel indices sorted by decreasing saliency, and enumerate them from 0 to image-area

    probabilities = [] # Sigmoid logits corresponding to each thresholding interval

    for start in range(0, len(counts), batch_size): # Conduct deletion procedure in small batches
        cut = torch.as_tensor(counts[start:start+batch_size], device=x.device) # Extract the batch of deletions/cuts

        removed = (rank[None, :] < cut[:, None]).reshape(-1, 1, *x.shape[-2:]) # Gather pixels which have been deleted at the given interval and map to image dimensions
        masked = torch.where(removed, baseline, x) # Replace the 'removed' pixel locations with the baseline background (black) on the input image (will eventually be gaussian blurred replacement)

        probabilities.extend(model(masked)[:, target].sigmoid().cpu().tolist()) # Apply the model to the masked image, taking the sigmoid of the raw logit for the target class and storing within list of probabilities

    fractions = counts / n # Convert list tallying raw pixel removals per step into fractions of the image removed each step

    probabilities = np.asarray(probabilities, dtype=np.float64) # Convert probabilities into numpy array

    auc = float(np.sum(np.diff(fractions) * (probabilities[:-1] + probabilities[1:]) / 2)) # Calculate dAUC using trapezoidal rule to integrate deletion-probability curve

    return fractions, probabilities, auc # Return data necessary for plotting deletion curve as well as dAUC


def deletion(ctx):
    sal, flat = ctx.input_map
    # Seeded tie-breaking; for a flat map this gives a random ordering.
    rng = np.random.default_rng(ctx.seed) # set seed to use for random deletion

    shuffled = rng.permutation(sal.size) # Generate a random permutation of deletion order
    order = shuffled[np.argsort(-sal.ravel()[shuffled], kind='stable')] # flatten saliency map into 1D tensor and apply shuffled ordering before sorting by argument (random shuffle used to introduce nondeterminism to tied values)

    fractions, scores, auc = deletion_curve( # Measure the deletion curve using above function
        ctx.model,
        ctx.x,
        ctx.target,
        ctx.baseline,
        order,
        ctx.deletion_steps,
        ctx.deletion_batch_size
    )

    ctx.curves['deletion'] = (fractions, scores) # Save dAUC plotting data under 'deletion' in ctx.curves

    if 'random_deletion_auc' not in ctx.case_cache: # Checks if a random baseline has already been calculated
        rf, rs, ra = deletion_curve(
            ctx.model,
            ctx.x,
            ctx.target,
            ctx.baseline,
            shuffled, # Completely random shuffle is passed as deletion ordering rather than the seeded-tie sorted saliency ordering
            ctx.deletion_steps,
            ctx.deletion_batch_size
        )

        ctx.case_cache['random_deletion_auc'] = ra # Store random baseline results (ran across multiple seeded runs would be better)
        ctx.case_cache['random_deletion_curve'] = (rf, rs)
    random_auc = ctx.case_cache['random_deletion_auc']

    return dict(
        deletion_auc=auc,
        deletion_flat_map=flat,
        random_deletion_auc=random_auc,
        deletion_gain=random_auc - auc
    ) # return dAUC for both saliency method and random baseline, as well as relative dAUC gain.
