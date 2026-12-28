import torch
from torch.utils.data import DataLoader
from transformers import AutoTokenizer
from src.model import RadiologyVLM
from src.data import CheXpertPlusDataset
from src.metrics import classification_report, print_report
import json
import os
import numpy as np

# Config
OUTPUT_DIR = "./final_model" 
MODEL_ID = "microsoft/BioGPT-Large" # Base model used during training
VISION_MODEL_ID = "google/siglip-base-patch16-224"

# CheXlocalize Configuration
CHEXLOCALIZE_ROOT = "chexlocalize/chexlocalize/CheXpert"
CSV_PATH = os.path.join(CHEXLOCALIZE_ROOT, "test_labels.csv")
IMAGE_ROOT = CHEXLOCALIZE_ROOT
METRICS_FILE = "test_metrics.json"

def collate_fn(batch):
    pixel_values = torch.stack([item['pixel_values'] for item in batch])
    input_ids = torch.stack([item['input_ids'] for item in batch])
    attention_mask = torch.stack([item['attention_mask'] for item in batch])
    
    class_labels = torch.stack([item['class_labels'] for item in batch])
        
    return {
        'pixel_values': pixel_values,
        'input_ids': input_ids,
        'attention_mask': attention_mask,
        'class_labels': class_labels,
        'image_paths': [item['image_path'] for item in batch]
    }

def run_evaluation(model_path=OUTPUT_DIR):
    print(f"1. Loading trained model from {model_path}...")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = RadiologyVLM.from_checkpoint(model_path, MODEL_ID, VISION_MODEL_ID, device)
    
    print("2. Preparing Dataset...")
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
    
    print("3. Running Evaluation...")
    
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
    
    report = classification_report(np.concatenate(all_labels), np.concatenate(all_preds), dataset.label_cols)
    print_report(report)
    with open(METRICS_FILE, "w") as f:
        json.dump(report, f, indent=2)
    print(f"Saved to {METRICS_FILE}")

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default=OUTPUT_DIR, help="final_model folder or raw training checkpoint")
    run_evaluation(parser.parse_args().model)
