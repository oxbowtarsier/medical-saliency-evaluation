import re
import json
import random
import pandas as pd
from pycocotools import mask as coco_mask
from ..analyse_training import LOCALISATION_CLASSES
from .experiment_utils import stable_seed

PATIENT = re.compile(r'patient\d+', re.I)
IMAGE_ID = re.compile(r'(patient\d+)[/_\\](study\d+)[/_\\](view\d+_frontal)(?=$|\.)', re.I)

def image_id(value):
    match = IMAGE_ID.search(str(value)) # Look for IMAGE_ID path substring within the input path string
    return '_'.join(match.groups()).lower() if match else None # Join each path segment by an '_' to form a single Image ID string, returning 'None' if the IMAGE_ID substring can't be found


def patient_id(value):
    match = PATIENT.search(str(value)) # Look for the PATIENT substring within each entry of the 'path' column
    if not match: # Error if provided path doesn't contain expected substring
        raise ValueError(f'No patient identifier in {value}')
    return match.group().lower() # Return converted to lowercase


def mask_class(name):
    return 'Lung Opacity' if name == 'Airspace Opacity' else name # Airspace Opacity is named differently within CheXlocalize


def build_index(root):
    index = {} # Dictionary containing file paths for each unique image
    for path in sorted(root.rglob('*')): # Iterate over all files, subdirectories, and files within subdirectories in the root directory
        if path.is_file() and path.suffix.lower() in {'.jpg', '.jpeg', '.png'}:
            ident = image_id(path) # Attempt to extract a unique Image identifier that follows the expected structure for CheXlocalize images

            if ident is None: # Ignore the file path if it doesn't follow the expected CheXlocalize structure
                continue
            if ident in index: # Flag error since the same image shouldn't be indexed twice
                raise ValueError(f'Duplicate image ID {ident}: {index[ident]} and {path}. Use an image-only root for one split.')
            index[ident] = path # Add the image path to the index, with the merged image_id function output as its identifier

    if not index: # Case where no file paths are found which follow the expected structure
        raise ValueError(f'No frontal image IDs found in {root}')

    return index


def decode_mask(rle):
    rle = dict(rle) # Create shallow copy to prevent in-place modification

    if isinstance(rle['counts'], str):
        rle['counts'] = rle['counts'].encode('ascii') # Encode counts as ascii if it is stored as a string since pycocotools expects bytes
    elif isinstance(rle['counts'], list):
        rle = coco_mask.frPyObjects(rle, *rle['size']) # Convert an uncompressed RLE list into compressed byte-string format

    out = coco_mask.decode(rle)
    if out.ndim != 2 or tuple(out.shape) != tuple(rle['size']):
        raise ValueError('Expected one 2D RLE mask')

    return out.astype(bool)


def load_cases(args):
    with args.masks.open(encoding='utf-8') as f:
        annotations = json.load(f) # Load the json mask encodings

    index = build_index(args.images) # Build index of all unique image identifiers and file paths

    # Check the entire annotated frontal population against BOTH classifier splits.
    classifier_patients = set()
    for filename in ['train_split.csv', 'val_split.csv']: # Iterate over the custom train and validation split from training
        split = pd.read_csv(args.run_dir / filename, usecols=['Path'])
        classifier_patients.update(split['Path'].map(patient_id)) # Update the classifier patients set with the extracted patient ids

    annotation_ids = {image_id(k): k for k in annotations if image_id(k) is not None} # Construct dictionary of all image ids extracted from the annotations json file
    if len(annotation_ids) != sum(image_id(k) is not None for k in annotations): # Expects all entries within the json file to correspond to unique image identifiers
        raise ValueError('Duplicate annotation IDs')

    if not annotation_ids:
        raise ValueError('No frontal annotation IDs')

    overlap = {patient_id(k) for k in annotation_ids} & classifier_patients # Determine the patients whose ids exist in both the json file and within the internal train/test csv files
    if overlap:
        raise ValueError(f'Patient overlap with classifier training/internal validation: {sorted(overlap)[:10]}') # Should be no overlap (we are using either the dedicated validation set or test set)

    missing = sorted(set(annotation_ids) - set(index)) # Determine whether all ids extracted from the json file match with all the ids extracted from image paths in CheXpert's train/val directory
    if missing:
        raise FileNotFoundError(f'{len(missing)} annotated frontal images missing: {missing[:8]}. Check split and image root.')

    # Enumerate non-empty positive masks without keeping the full native masks in RAM.
    cases = {c: [] for c in LOCALISATION_CLASSES}
    observed = set() # Observed classes across all patients
    for ident, key in sorted(annotation_ids.items()): # Iterate over each stored annotation image identity
        seen = set() # Observed classes for the particular patient id

        for raw_label, rle in annotations[key].items(): # Iterate over each class mask for every patient in the json file
            label = mask_class(raw_label) # Convert class name to match the original CheXpert labels
            if label not in cases:
                continue
            if label in seen:
                raise ValueError(f'Duplicate class mapping for {ident}: {label}')
            seen.add(label) # Update observation sets
            observed.add(label)
            if decode_mask(rle).any(): # Verify that a valid binary mask can be extracted from the RLE
                cases[label].append((ident, raw_label)) # If RLE valid, then append the unique identifier and raw label tuple to an array corresponding to that classes entire corpus of GT masks

    absent = set(cases) - observed # Ensure that all localisation classes have at least one observed instance of a GT correspondence
    if absent:
        raise ValueError(f'Expected annotation classes absent: {sorted(absent)}')

    selected = []
    panel_cases = set()
    for label, items in cases.items():
        rng = random.Random(stable_seed(args.seed, 'sampling', label)) # Constuct a unique random number generator for each label by creating a u32 hash of the concatenated arguments for stable_seed()
        n = len(items) # Represents the total number of unique masks for the given label

        if args.max_per_class and n > args.max_per_class: # If the number of instances evaluated per class is bounded, then randomly reduce the items array to 2 elements using the seeded random number generator
            items = sorted(rng.sample(items, args.max_per_class))

        panel_cases.update((label, ident) for ident, _ in rng.sample(items, min(len(items), args.panels_per_class))) # Randomly sample panels_per_class images from each class array, storing the label and unique image identifiers
        selected.extend((label, ident, raw) for ident, raw in items) # Add the label, identifier, and raw label from each retained item to the selected array
        print(f'{label}: {len(items)}/{n} positive annotated frontal cases', flush=True) # Print the exact amount of sampled images for saliency evaluation

    if not selected: # If somehow nothing gets sampled
        raise ValueError('No positive cases')

    return annotations, index, annotation_ids, overlap, selected, panel_cases


