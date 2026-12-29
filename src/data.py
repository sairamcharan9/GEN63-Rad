import os
import pandas as pd
import torch
from torch.utils.data import Dataset
from PIL import Image
import numpy as np
import json
import radgraph
from radgraph import utils
from transformers import AutoImageProcessor

from conditions import prompt_ids

VISION_MODEL_ID = "google/siglip-base-patch16-224"

def compute_pos_weight(labels):
    """Negatives divided by positives, per label column. Unsure labels (NaN) do not count.

    A label without a positive or without a negative image gets weight 1.
    """
    positive, negative = (labels == 1).sum(), (labels == 0).sum()
    weight = (negative / positive).where((positive > 0) & (negative > 0), 1.0)
    return torch.tensor(weight.values, dtype=torch.float)


def check_patient_overlap(df, path_col):
    """Raise if a patient is in more than one split: the validation AUC would be too good."""
    if 'deid_patient_id' in df.columns:
        patient = df['deid_patient_id']
    else:
        patient = df[path_col].str.extract(r'(patient\d+)', expand=False)
    if patient.isna().any():
        raise ValueError(f"{patient.isna().sum()} rows have no patient id, so the splits cannot be checked")
    splits = df.groupby(patient)['split'].nunique()
    shared = splits[splits > 1].index.tolist()
    if shared:
        raise ValueError(f"{len(shared)} patients are in more than one split, e.g. {shared[:3]}")


class CheXpertPlusDataset(Dataset):
    def __init__(self, csv_path, image_root, tokenizer, transform=None, max_length=512, split='train', mock_images=False, labels_path=None, path_col="path_to_image", image_processor=None, conditions=None):
        self.image_root = image_root
        self.transform = transform
        self.tokenizer = tokenizer
        # The same processor as in the web app, so the model sees equal pixels everywhere.
        self.image_processor = image_processor or AutoImageProcessor.from_pretrained(VISION_MODEL_ID)
        self.max_length = max_length
        self.split = split
        self.mock_images = mock_images
        self.labels_path = labels_path
        self.path_col = path_col
        # A conditions.ConditionInput, or None for the baseline without a condition text
        self.conditions = conditions

        # Without labels the score layer would silently stay untrained, so stop at once.
        if labels_path and not os.path.exists(labels_path):
            raise FileNotFoundError(f"CheXbert label file not found: {labels_path}")

        # Load CSV
        self.df = pd.read_csv(csv_path)
        
        # Define label columns
        self.label_cols = [
            'Enlarged Cardiomediastinum', 'Cardiomegaly', 'Lung Opacity', 
            'Lung Lesion', 'Edema', 'Consolidation', 'Pneumonia', 'Atelectasis', 
            'Pneumothorax', 'Pleural Effusion', 'Pleural Other', 'Fracture', 
            'Support Devices', 'No Finding'
        ]

        # Load Labels if provided
        if labels_path:
            print(f"Loading CheXbert labels from {labels_path}...")
            labels_df = pd.read_json(labels_path, lines=True)
            # Merge
            self.df = pd.merge(self.df, labels_df, on=self.path_col, how='left', indicator='label_record')
            has_record = self.df['label_record'] == 'both'
            print(f"Merged labels. {has_record.sum()} of {len(self.df)} images have a label record.")
            if not has_record.any():
                raise ValueError(f"No {self.path_col} in {csv_path} matches one in {labels_path}")
        else:
            has_record = pd.Series(True, index=self.df.index)
        
        # Check if labels exist in DF (e.g. for CheXlocalize)
        if not all(col in self.df.columns for col in self.label_cols):
            missing = [col for col in self.label_cols if col not in self.df.columns]
            raise ValueError(f"Label columns missing in {labels_path or csv_path}: {', '.join(missing)}")
        # Blank means the report does not mention the condition. Radiologists mostly write down
        # what they see, so blank counts as negative, as is usual for CheXpert. Without this
        # nearly no negatives would be left.
        # -1 (unsure) and images without a label record become NaN: unknown, left out of loss and AUC.
        labels = self.df[self.label_cols].astype(float).fillna(0).replace(-1, np.nan)
        self.df[self.label_cols] = labels.where(has_record)
        
        # Filter for rows with Findings (Impression is no longer required)
        if 'section_findings' in self.df.columns:
            initial_len = len(self.df)
            self.df = self.df.dropna(subset=['section_findings'])
            print(f"Filtered dataset from {initial_len} to {len(self.df)} samples (keeping only rows with Findings).")
        else:
            print("Warning: 'section_findings' column not found. Assuming inference mode (no text reports).")

        # Filter for Frontal views only
        if 'frontal_lateral' in self.df.columns:
            before_view_filter = len(self.df)
            self.df = self.df[self.df['frontal_lateral'] == 'Frontal']
            print(f"Filtered for Frontal views: {before_view_filter} -> {len(self.df)}")
        else:
            # Fallback: Check if 'frontal' is in the path (common in CheXpert/CheXlocalize)
            before_view_filter = len(self.df)
            # Case insensitive check for 'frontal' in the path column
            self.df = self.df[self.df[self.path_col].str.lower().str.contains('frontal')]
            print(f"Filtered for Frontal views (by path): {before_view_filter} -> {len(self.df)}")

        # Filter by Split (Train/Valid)
        if split is not None:
            check_patient_overlap(self.df, path_col)
            self.df = self.df[self.df['split'] == split]
            print(f"Filtered to '{split}' split: {len(self.df)} samples.")

        # Filter for existing images
        if not mock_images:
            print("Scanning for available images... (this is faster)")
            available_images = set()
            # Walk the directory to find all files
            for root, dirs, files in os.walk(self.image_root):
                for file in files:
                    if file.endswith('.png') or file.endswith('.jpg'):
                        full_path = os.path.join(root, file)
                        rel_path = os.path.relpath(full_path, self.image_root)
                        rel_path = rel_path.replace('\\', '/')
                        available_images.add(rel_path)
            
            print(f"Found {len(available_images)} images on disk.")

            def check_exists(row):
                rel_path = row[self.path_col]
                if rel_path.endswith('.jpg'):
                    rel_path_png = rel_path.replace('.jpg', '.png')
                    if rel_path_png in available_images:
                        return True
                if rel_path in available_images:
                    return True
                return False
            
            self.df['image_exists'] = self.df.apply(check_exists, axis=1)
            num_exists = self.df['image_exists'].sum()
            print(f"DEBUG: Number of rows with image_exists=True: {num_exists}")
            if num_exists == 0:
                print("DEBUG: First 5 paths in DF:")
                print(self.df[self.path_col].head().tolist())
                print("DEBUG: Sample of available images:")
                print(list(available_images)[:5])
            
            self.df = self.df[self.df['image_exists']]
            print(f"Filtered dataset to {len(self.df)} samples with existing images.")

        # Load RadGraph annotations
        self.radgraph_annotations = {}
        radgraph_path = "annotations_KG/section_findings.json"
        if os.path.exists(radgraph_path):
            print(f"Loading RadGraph annotations from {radgraph_path}...")
            with open(radgraph_path) as f:
                annotations = json.load(f)
            
            try:
                # Handle list vs dict format
                if isinstance(annotations, list):
                     # If list, assume each item has "0" -> "text"
                     self.radgraph_annotations = {a["0"]["text"]: a for a in annotations}
                elif isinstance(annotations, dict):
                     # If dict, assume values are the annotations
                     self.radgraph_annotations = {val["0"]["text"]: val for val in annotations.values()}
                else:
                    print(f"Unknown RadGraph annotation format: {type(annotations)}")
                
                print(f"Loaded {len(self.radgraph_annotations)} RadGraph annotations.")
            except Exception as e:
                print(f"Error parsing RadGraph annotations: {e}")
                self.radgraph_annotations = {}
        else:
            print(f"Warning: RadGraph annotations not found at {radgraph_path}")

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        
        # Image handling
        image_path = os.path.join(self.image_root, row[self.path_col])
        
        # Check if file exists as is
        if not os.path.exists(image_path):
            # If not, try swapping extension (jpg <-> png)
            if image_path.endswith('.jpg'):
                alt_path = image_path.replace('.jpg', '.png')
                if os.path.exists(alt_path):
                    image_path = alt_path
            elif image_path.endswith('.png'):
                alt_path = image_path.replace('.png', '.jpg')
                if os.path.exists(alt_path):
                    image_path = alt_path
        
        if self.mock_images:
            if not os.path.exists(image_path):
                os.makedirs(os.path.dirname(image_path), exist_ok=True)
                img = Image.fromarray(np.random.randint(0, 255, (224, 224, 3), dtype=np.uint8))
                img.save(image_path)
            else:
                 img = Image.open(image_path).convert('RGB')
        else:
            try:
                img = Image.open(image_path).convert('RGB')
            except FileNotFoundError:
                if self.split == 'train':
                    print(f"Warning: Image not found at {image_path}. Using black image.")
                    img = Image.new('RGB', (224, 224), color='black')
                else:
                    raise FileNotFoundError(f"Image not found at {image_path}")

        if self.transform:
            pixel_values = self.transform(img)
        else:
            pixel_values = self.image_processor(images=img, return_tensors="pt").pixel_values[0]

        # Text handling (Findings ONLY)
        if 'section_findings' in row:
            findings = str(row['section_findings'])
        else:
            findings = "" # Empty findings for inference/CheXlocalize
        
        # Preprocess for RadGraph lookup
        try:
            preprocessed_findings = utils.radgraph_xl_preprocess_report(findings)
            radgraph_annotation = self.radgraph_annotations.get(preprocessed_findings, None)
        except Exception:
            radgraph_annotation = None

        # Randomized Prompts (Instruction Tuning) - Simplified for Findings
        prompts = [
            "Generate Findings:",
            "Describe the findings:",
            "What does this X-ray show?",
            "Write the findings section:",
            "Analyze the image findings:",
            "Findings:",
            "Provide the clinical findings:",
            "Interpret the chest radiograph findings:"
        ]
        import random
        prompt = random.choice(prompts)
        
        full_report = f"{prompt}\n{findings}"

        # Tokenize and add an end token, so the model learns where a report stops. A report that
        # is too long is cut and gets no end token, because it does not end there.
        condition = self.conditions.text(row[self.path_col], row[self.label_cols]) if self.conditions else None
        token_ids, num_condition = prompt_ids(self.tokenizer, full_report, condition)
        token_ids = token_ids + [self.tokenizer.eos_token_id]
        token_ids = token_ids[:self.max_length]
        num_padding = self.max_length - len(token_ids)
        input_ids = torch.tensor(token_ids + [self.tokenizer.pad_token_id] * num_padding)
        attention_mask = torch.tensor([1] * len(token_ids) + [0] * num_padding)
        # Mask by position: the padding token can be the end token.
        text_labels = input_ids.masked_fill(attention_mask == 0, -100)
        text_labels[:num_condition] = -100  # given to the decoder, not learned by it
        
        # Labels
        class_labels = torch.tensor(row[self.label_cols].values.astype(float), dtype=torch.float)

        return {
            'pixel_values': pixel_values,
            'input_ids': input_ids,
            'attention_mask': attention_mask,
            'labels': text_labels,
            'report_text': findings, # Return raw findings for evaluation
            'image_path': image_path,
            'class_labels': class_labels,
            'radgraph_annotation': json.dumps(radgraph_annotation) if radgraph_annotation else "" # Return as string to pass through collator easily
        }
