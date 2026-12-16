import numpy as np
import torch
import torch.nn.functional as F

def normalise_map(array):
    array = np.asarray(array, dtype=np.float32)
    if not np.isfinite(array).all(): # Ensure that the upsampled array contains plausible floating point values (i.e. non-infinite)
        raise ValueError('Non-finite saliency values')
    
    lo = float(array.min())
    hi = float(array.max()) # Extract the lowest and highest activated pixels
    if hi - lo <= 1e-12: # If difference between highest/lowest activation is incredibly small, then it is assumed that the heatmap is flat (no meaningful peak activations to use for localisation measurement)
        return np.zeros_like(array), True
    
    return (array - lo) / (hi - lo), False # Return the salient pixel array, normalized by the max/minimum activations, and report that the map isn't flat


def resize_map(array, shape):
    return F.interpolate(
        torch.from_numpy(np.ascontiguousarray(array))[None, None],
        size=shape,
        mode='bilinear',
        align_corners=False
    )[0, 0].numpy() # Biliniarly interpolates the pixels within the array to match the shape argument


def prepare_map(array, gt):
    if not gt.any():
        raise ValueError('Empty ground-truth mask passed to scoring')
    return normalise_map(resize_map(array, gt.shape))


