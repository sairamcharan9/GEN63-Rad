import torch
from torch.utils.data import DataLoader
from transformers import AutoTokenizer, AutoImageProcessor
from peft import PeftModel
from src.model import RadiologyVLM
from src.data import CheXpertPlusDataset
import os
import numpy as np
from sklearn.metrics import roc_auc_score
import pandas as pd

# Config
OUTPUT_DIR = "./final_model" 
MODEL_ID = "microsoft/BioGPT-Large" # Base model used during training
VISION_MODEL_ID = "google/siglip-base-patch16-224"

# CheXlocalize Configuration
CHEXLOCALIZE_ROOT = "chexlocalize/chexlocalize/CheXpert"
CSV_PATH = os.path.join(CHEXLOCALIZE_ROOT, "test_labels.csv")
IMAGE_ROOT = CHEXLOCALIZE_ROOT

def collate_fn(batch):
    pixel_values = torch.stack([item['pixel_values'] for item in batch])
    input_ids = torch.stack([item['input_ids'] for item in batch])
    attention_mask = torch.stack([item['attention_mask'] for item in batch])
    
    # Handle class labels
    if 'class_labels' in batch[0] and batch[0]['class_labels'].numel() > 0:
        class_labels = torch.stack([item['class_labels'] for item in batch])
    else:
        class_labels = None
        
    return {
        'pixel_values': pixel_values,
        'input_ids': input_ids,
        'attention_mask': attention_mask,
        'class_labels': class_labels,
        'image_paths': [item['image_path'] for item in batch]
    }

def run_evaluation():
    print("1. Initializing Architecture...")
    model = RadiologyVLM(model_id=MODEL_ID, vision_model_id=VISION_MODEL_ID, use_lora=False)
    
    print(f"2. Loading Trained Weights from {OUTPUT_DIR}...")
    
    projector_path = os.path.join(OUTPUT_DIR, "projector.pt")
    if os.path.exists(projector_path):
        print("   Loading Projector weights...")
        model.projector.load_state_dict(torch.load(projector_path))
    else:
        print("⚠️ WARNING: Projector weights not found!")

    llm_path = os.path.join(OUTPUT_DIR, "llm")
    if os.path.exists(llm_path):
        print("   Loading LoRA Adapter...")
        model.llm = PeftModel.from_pretrained(model.llm, llm_path)
    else:
        print("⚠️ WARNING: LoRA weights not found!")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    model.eval()
    
    print("3. Preparing Dataset...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        
    dataset = CheXpertPlusDataset(
        csv_path=CSV_PATH,
        image_root=IMAGE_ROOT,
        tokenizer=tokenizer,
        split=None, # CheXlocalize CSV doesn't have split column
        path_col="Path" # CheXlocalize uses 'Path' column
    )
    
    print(f"   Dataset size: {len(dataset)}")
    
    dataloader = DataLoader(dataset, batch_size=8, shuffle=False, collate_fn=collate_fn, num_workers=4)
    
    print("4. Running Evaluation...")
    
    all_preds = []
    all_labels = []
    
    # For qualitative check
    num_samples_to_print = 3
    samples_printed = 0
    
    with torch.no_grad():
        for i, batch in enumerate(dataloader):
            pixel_values = batch['pixel_values'].to(device)
            class_labels = batch['class_labels']
            
            # --- Classification ---
            logits = model.predict_class(pixel_values)
            probs = torch.sigmoid(logits).cpu().numpy()
            
            if class_labels is not None:
                all_preds.append(probs)
                all_labels.append(class_labels.numpy())
            
            # --- Text Generation (Qualitative Check) ---
            if samples_printed < num_samples_to_print:
                # Generate for the first image in the batch
                prompt = "Generate Findings:"
                prompt_inputs = tokenizer(prompt, return_tensors="pt").to(device)
                
                generated_ids = model.generate(
                    pixel_values[0].unsqueeze(0),
                    input_ids=prompt_inputs.input_ids,
                    max_new_tokens=80,
                    do_sample=False,
                    num_beams=1,
                    no_repeat_ngram_size=3
                )
                generated_text = tokenizer.decode(generated_ids[0], skip_special_tokens=True)
                
                print(f"\n--- Sample Report {samples_printed + 1} ---")
                print(f"Image: {batch['image_paths'][0]}")
                print(f"Generated: {generated_text}")
                samples_printed += 1
                
            if i % 10 == 0:
                print(f"Processed batch {i}/{len(dataloader)}")

    print("\n" + "="*30)
    print("EVALUATION RESULTS")
    print("="*30)
    
    if all_labels:
        y_true = np.concatenate(all_labels, axis=0)
        y_pred = np.concatenate(all_preds, axis=0)
        
        print(f"y_true shape: {y_true.shape}")
        print(f"y_pred shape: {y_pred.shape}")
        
        labels = [
            'Enlarged Cardiomediastinum', 'Cardiomegaly', 'Lung Opacity', 
            'Lung Lesion', 'Edema', 'Consolidation', 'Pneumonia', 'Atelectasis', 
            'Pneumothorax', 'Pleural Effusion', 'Pleural Other', 'Fracture', 
            'Support Devices', 'No Finding'
        ]
        
        aucs = []
        print("\nPer-Class AUC:")
        for j, label in enumerate(labels):
            try:
                # Check if class has both 0 and 1
                if len(np.unique(y_true[:, j])) > 1:
                    auc = roc_auc_score(y_true[:, j], y_pred[:, j])
                    aucs.append(auc)
                    print(f"{label}: {auc:.4f}")
                else:
                    print(f"{label}: Skipped (Only one class present)")
            except Exception as e:
                print(f"{label}: Error ({e})")
                
        if aucs:
            print(f"\nMacro AUC: {np.mean(aucs):.4f}")
    else:
        print("No labels found for evaluation.")

if __name__ == "__main__":
    run_evaluation()