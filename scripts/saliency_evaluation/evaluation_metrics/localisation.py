import numpy as np

def evaluate_pointing_game(array, gt, flat=False):
    # Return a binary hit and peak (row, column); flat maps fail.
    if flat:
        return 0, None
    
    y, x = np.unravel_index(array.argmax(), array.shape) # Extract the coordinated of the most salient pixel in the heatmap

    return int(gt[y, x]), (int(y), int(x)) # Return the coordinates, as well as the ground truth value at the coordinates (0 if miss or 1 if hit)

def evaluate_iou(array, gt, threshold=.5, flat=False):
    # Return IoU and predicted foreground fraction.
    if flat:
        return 0., 0.
    
    pred = array >= threshold # Only retain pixels that lie above the threshold (eventually may want to use otsu thresholding), and keep as a boolean measure

    return float(np.count_nonzero(pred & gt) / np.count_nonzero(pred | gt)), float(pred.mean()) # Report Intersection over Union, as well as the coverage of remaining pixels post-thresholding (sum of 1's in pred / dimensionality of pred)

def pointing_game(ctx):
    hit, peak = evaluate_pointing_game(ctx.native, ctx.gt, ctx.flat) # Execute PG function (could probably merge into single function)
    
    return dict( # Return PG results
        pointing_game_hit=hit,
        peak_y=None if peak is None else peak[0],
        peak_x=None if peak is None else peak[1]
    )

def iou(ctx): # Same for IoU
    value, area = evaluate_iou(ctx.native, ctx.gt, ctx.threshold, ctx.flat)

    return dict(iou=value, pred_area_fraction=area)
