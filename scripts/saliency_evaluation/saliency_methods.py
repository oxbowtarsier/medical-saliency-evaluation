# Class-specific post-hoc attribution. No dataset or evaluation dependencies.

# Inputs: one normalised image [1,C,H,W], a class index, and (where needed)
# a baseline in the same coordinates. Model must return pre-sigmoid logits.
# Outputs: raw 2-D NumPy maps; resizing and normalisation belong to evaluation.

from contextlib import contextmanager
import torch
import torch.nn.functional as F
import torch.nn as nn

# Single source of truth: public name -> (implementation, needs baseline).
METHOD_REGISTRY = {
    'Grad-CAM': ('grad_cam', False),
    'Integrated Gradients': ('integrated_gradients', True),
    'Score-CAM': ('score_cam', True),
    'Guided Backpropagation': ('guided_backpropagation', False),
}
METHODS = list(METHOD_REGISTRY)

# Custom Guided ReLU function for Guided Backprop.
class GuidedReLUFunction(torch.autograd.Function):

    @staticmethod
    def forward(ctx, x):
        ctx.save_for_backward(x) # Original input to the ReLU is stored so that it can be subsequently used during backprop
        return x.clamp_min(0) # Implements ordinary ReLU operation so there is no modification to forward prediction behaviour

    @staticmethod
    def backward(ctx, grad_output):

        x, = ctx.saved_tensors # Retrieve the ReLU inputs from the forward pass

        positive_activation = x > 0 # Determine which neurons activated
        positive_gradient = grad_output > 0 # Determine which gradient values are positive

        return (grad_output * positive_activation * positive_gradient)

class GuidedReLU(nn.Module): # Integrates the custom operation into the model architecture
    def forward(self, x):
        return GuidedReLUFunction.apply(x)
    

class Explainer:
    def __init__(self, model, layer, steps=32, samples=None, noise_std=None,
                 chunk=4, *, score_cam_batch_size=16, eps=1e-12):
        # samples/noise_std are ignored legacy SmoothGrad arguments, retained
        # temporarily so existing positional constructor calls still work.
        if min(steps, chunk, score_cam_batch_size) < 1 or eps <= 0:
            raise ValueError('Step counts, batch sizes and epsilon must be positive')
        self.model = model
        self.layer = layer
        self.steps = steps
        self.chunk = chunk
        self.score_cam_batch_size = score_cam_batch_size
        self.eps = eps

    @contextmanager
    def _capture_activations(self):
        features = []
        handle = self.layer.register_forward_hook( # Register a forward hook on the selected CNN layer
            lambda _module, _inputs, output: features.append(output) # The hook intercepts the layer's output on a forward pass and stores in in features
        )
        try:
            yield features
        finally:
            handle.remove() # Remove hook

    @contextmanager
    def _guided_relu_context(self): # Temporarily replace regular ReLU with Guided ReLU for guided backprop.
        replacements = []
        try:
            for parent in list(self.model.modules()):
                for name, child in list(parent.named_children()):
                    if isinstance(child, nn.ReLU):
                        replacements.append((parent, name, child))

                        setattr(
                            parent,
                            name,
                            GuidedReLU()
                        )
            yield

        finally:
            for parent, name, original in reversed(replacements):
                
                setattr(
                    parent,
                    name,
                    original
                )

    @torch.enable_grad()
    def grad_cam(self, x, target, baseline=None, seed=None):
        #Spatial mean of target gradients weights convolutional channels.
        with self._capture_activations() as features: # Extract feature maps from the target layer (usually final residual block)
            z = x.detach().requires_grad_(True) # Allow gradients to propagate through the network even though parameters are frozen
            score = self.model(z)[0, target] # Extract logit score of 'target' class (need to first enter the structure [0]) 
            a = features[0] # Similarly, enter into the first dimension [0] and extract all feature maps

            g, = torch.autograd.grad(score, a) # Determine the sensitivity of the target class logit to every activation value in the selected layer

        weights = g.mean(dim=(2, 3), keepdim=True) # Average across the spatial dimensions of each feature map, yielding shape [1, k, 1, 1]
        cam = (weights * a).sum(dim=1).relu() # Multiply each feature map by its average gradient relative to the target logit, and relu to eliminate negative activations

        return cam[0].detach().cpu().numpy()

    @torch.enable_grad()
    def integrated_gradients(self, x, target, baseline, seed=None):
        #Trapezoidal integration - absolute channel sum for localisation.
        delta = x - baseline # Calculate pixel-wise difference between input image and the black baseline image (both ImageNet normalized)

        total = torch.zeros_like(x) # Construct a zero-based torch structure with same shape as the input image
        for start in range(0, self.steps + 1, self.chunk): # Steps recomended between 20 and 300 in original paper
            idx = torch.arange(start, min(start + self.chunk, self.steps + 1),
                               device=x.device)
            
            a = (idx / self.steps).view(-1, 1, 1, 1) # Divide the path into 32 (steps) equally sized intervals, requiring 33 gradient evaluations including both endpoints
            z = (baseline + a * delta).detach().requires_grad_(True) # Implement x_a = x' + a(x - x') for each alpha value in the chunk, enabling gradient propagation

            grad, = torch.autograd.grad(self.model(z)[:, target].sum(), z) # Compute the gradients between the input image (blended with different amounts of baseline) and the summed logits from each chunk image

            weights = torch.where((idx == 0) | (idx == self.steps), .5, 1.).view(-1, 1, 1, 1) # Approximate integral of alpha-gradient curce via trapezoidal rule, assigning weight of 0.5 to end points and 1 to interior points
            total += (grad * weights).sum(dim=0, keepdim=True)
        attribution = delta * total / self.steps

        return attribution.abs().sum(dim=1)[0].detach().cpu().numpy() # Reduce the three colour channels to a single spatial heatmap (dim=1 corresponds to the different RGB channels)

    @torch.no_grad()
    def score_cam(self, x, target, baseline, seed=None):
        # Score-CAM with logit/channel-softmax weighting and black-baseline masking
        # All nonconstant channels are considered; no top-k approximation.
        # Masks interpolate between baseline and input in normalised coordinates.

        with self._capture_activations() as features: # Extract feature maps from the target layer (usually final residual block)
            self.model(x) # Dont need to include requires_grad since Score-CAM doesn't use gradients, just raw activation maps
            activations = features[0][0]  # [K,h,w]
        # Hook removed before running masked inputs.

        base_score = self.model(baseline)[0, target] # logit for baseline (black) image

        scores = []
        indices = []
        for start in range(0, len(activations), self.score_cam_batch_size): # Iterate over all feature maps within the target layer
            block = activations[start:start + self.score_cam_batch_size] # Extract a chunk of activation maps

            masks = F.interpolate( # Bilinearly interpolate the feature maps to match the spatial resolution of the input images
                block[:, None],
                size=x.shape[-2:],
                mode='bilinear',
                align_corners=False
            )

            lo = masks.amin(dim=(2, 3), keepdim=True) # Identify smallest value within each activation map
            hi = masks.amax(dim=(2, 3), keepdim=True) # Same for highest
            span = hi - lo

            valid = span[:, 0, 0, 0] > self.eps # Ensure that only activation maps are retained that don't produce flat distributions of values
            if not valid.any():
                continue

            masks = (masks[valid] - lo[valid]) / span[valid] # Normalize the valid upsampled activation maps using their own activation distributions

            masked = baseline + masks * (x - baseline) # Generate the masked images using baseline-relative masking

            scores.append(self.model(masked)[:, target] - base_score) # Perform a forward pass on the masked images and store score increase over baseline score
            indices.append(torch.arange(start, start + len(block), device=x.device)[valid]) # Channel indices retained so that each contribution score can be matched to its corresponding activation map

        if not scores: # No valid activation maps or a catastrophic fault
            return torch.zeros_like(activations[0]).cpu().numpy()
        
        # One softmax over all retained channels, not one per batch in order to weight feature map class importance.
        weights = torch.cat(scores).softmax(dim=0)

        maps = activations[torch.cat(indices)] # Retain the original activation maps that were valid for saliency (upsampling takes place during implementation)

        cam = (weights[:, None, None] * maps).sum(dim=0).relu() # take weighted sum of activation maps before taking relu similarly to grad-cam

        return cam.cpu().numpy()

    @torch.enable_grad()
    def guided_backpropagation(self, x, target, baseline=None, seed=None):
        # Guided Backpropagation - propagates gradients through ReLU activations only when the forward activation
        # and incoming gradient are both positive.

        with self._guided_relu_context():

            z = x.detach().requires_grad_(True) # Allow gradients to propagate through the network even though parameters are frozen
            score = self.model(z)[0, target] # Extract raw logit score of 'target' class (need to first enter the structure [0])

            guided_gradient, = torch.autograd.grad(score, z) # Compute gradients using the guided ReLU variant

            saliency = guided_gradient.abs().sum(dim=1) # Sum gradients across RGB channels for saliency output

            return saliency[0].detach().cpu().numpy()

    def explain(self, x, target, baseline, seed=None, method='Grad-CAM'):
        # Dispatch through registry. Seed retained for future stochastic methods.
        # Registered methods use the common (x, target, baseline, seed) signature.
        
        if method not in METHOD_REGISTRY:
            raise ValueError(f'Unknown method {method!r}; choose from {METHODS}')
        if self.model.training:
            raise ValueError('Call model.eval() before generating explanations')
        if x.ndim != 4 or x.shape[0] != 1 or not x.is_floating_point():
            raise ValueError('Expected one floating-point image [1,C,H,W]')
        implementation, needs_baseline = METHOD_REGISTRY[method]
        if needs_baseline and (baseline is None or baseline.shape != x.shape
                or baseline.device != x.device or baseline.dtype != x.dtype):
            raise ValueError('Baseline must match input shape, device and dtype')
        function = getattr(self, implementation)
        
        return function(x, target, baseline, seed)
