import numpy as np
import pandas as pd
import torch
from torchvision import transforms
from torchvision.models import resnet50
from ..analyse_training import LOCALISATION_CLASSES, rank_classes
from .saliency_methods import Explainer

def load_model(args, device):
    ckpt_path = args.run_dir / 'best.pt' # Model path corresponding to best checkpoint
    ckpt = torch.load(ckpt_path, map_location='cpu', weights_only=True) # Load model onto cpu

    if ckpt['architecture'] != 'resnet50': # We expect the model to be a resnet50 architecture
        raise ValueError('Checkpoint is not ResNet50')

    names = ckpt['class_names'] # Extract information about which classes the model is trained to identify
    size = int(ckpt['image_size'])
    norm = ckpt['normalization'] # Normalisation parameters

    if not set(LOCALISATION_CLASSES).issubset(names): # Ensure that all localisation classes are recognised classes by the model (i.e. a subset of all identifiable classes)
        raise ValueError('Missing required classifier classes')

    metrics = pd.read_csv(args.run_dir / 'metrics.csv') # Gather metrics from generated csv file
    epoch = int(ckpt['epoch']) + 1 # Extract epoch number from the best checkpoint model file (+1 since it is 0 indexed)
    ranking, row = rank_classes(metrics, epoch) # Extract the performance information corresponding to the highest scoring epoch

    if not np.isclose(row['mean_auc'], ckpt['validation_auc']): # Cross-reference row mean performance data with checkpoint file data
        raise ValueError('Metrics/checkpoint mismatch')

    for c in LOCALISATION_CLASSES: # Iterate over all classes with corresponding GT masks
        value = ckpt['per_class_auc'][c] # Extract auc for the specified class 'c'
        if (value is None and not pd.isna(ranking[c])) or (value is not None and not np.isclose(value, ranking[c])): # Esnure that the extracted value exists and that it alligns with the info contained within metrics.csv
            raise ValueError(f'Checkpoint/CSV mismatch: {c}')

    eligible = ranking.reindex(LOCALISATION_CLASSES).dropna().sort_values(ascending=False, kind='stable') # Remove classes that don't have GT masks
    if len(eligible) < 4: # Need at least 4 eligible classes for the 'top 2 vs bottom 2' comparison
        raise ValueError('Fewer than four eligible classes have AUROC')

    focus = {'high': eligible.head(2).index.tolist(), 'low': eligible.tail(2).index.tolist()} # Extract highest and lowest performing classes

    model = resnet50(weights=None) # Create resnet50 structure
    model.fc = torch.nn.Linear(model.fc.in_features, len(names)) # Change output dimension to match the number of CheXpert classes
    model.load_state_dict(ckpt['model_state_dict'], strict=True) # Load checkpoint model parameters into the resnet50 model
    del ckpt # Delete checkpiont object now that it has been loaded into the model
    model = model.to(device).eval() # Move to GPU in evaluation mode to prevent altering trained parameters

    for parameter in model.parameters():
        parameter.requires_grad_(False) # Prevent the recording of gradient operations

    transform = transforms.Compose([transforms.Resize((size, size)), transforms.ToTensor(), transforms.Normalize(norm['mean'], norm['std'])]) # Transformation pipeline for incoming images (resize to correct input dimensions and normalize across colour channels)

    baseline = (-torch.tensor(norm['mean'], device=device) / torch.tensor(norm['std'], device=device)).view(1, 3, 1, 1).expand(1, 3, size, size) # Constucts a baseline 'black' image for Integrated gradients (and potentially other methods), normalized across each colour dimension to match the transformations applied to the images

    explainer = Explainer(
        model,
        model.layer4[-1],
        steps=args.ig_steps,
        chunk=args.chunk,
        score_cam_batch_size=args.score_cam_batch_size
    ) # Initialise explainer instance

    return model, transform, baseline, explainer, names, ranking, focus, epoch, size, norm, ckpt_path # Return model parameters, diagnostic info, and explainer (saliency) instance


