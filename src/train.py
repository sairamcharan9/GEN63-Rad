
import os
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"
import torch
from torch.utils.data import DataLoader
from transformers import Trainer, TrainingArguments, AutoTokenizer
from data import CheXpertPlusDataset
from model import RadiologyVLM

def train():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--image_root', type=str, default="PNG_filtered", help="Path to image directory")
    parser.add_argument('--csv_path', type=str, default="df_chexpert_plus_240401.csv", help="Path to CSV file")
    parser.add_argument('--output_dir', type=str, default="./results", help="Directory to save results")
    parser.add_argument('--epochs', type=int, default=1, help="Number of epochs")
    parser.add_argument('--batch_size', type=int, default=2, help="Batch size")
    parser.add_argument('--limit', type=int, default=100, help="Limit dataset size for testing")
    args = parser.parse_args()

    # Configuration
    BATCH_SIZE = args.batch_size
    EPOCHS = args.epochs
    LEARNING_RATE = 2e-4
    IMAGE_ROOT = args.image_root
    CSV_PATH = args.csv_path
    MODEL_ID = "microsoft/BioGPT-Large"
    VISION_MODEL_ID = "google/siglip-base-patch16-224"
    
    # Device Configuration
    is_tpu = False
    if torch.cuda.is_available():
        device = torch.device("cuda")
        print(f"CUDA Detected. Using device: {device}")
    else:
        try:
            import torch_xla.core.xla_model as xm
            device = xm.xla_device()
            print(f"TPU Detected. Using device: {device}")
            is_tpu = True
        except ImportError:
            device = torch.device("cpu")
            print("Neither CUDA nor TPU detected, using CPU.")
    
    # Initialize Tokenizer
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.pad_token_id = tokenizer.eos_token_id
    
    # Initialize Training Dataset
    print("Initializing Training Dataset...")
    train_dataset = CheXpertPlusDataset(
        csv_path=CSV_PATH,
        image_root=IMAGE_ROOT,
        tokenizer=tokenizer,
        split='train',
        mock_images=False,
        labels_path="chexbert_labels/report_fixed.json"
    )
    
    # Initialize Validation Dataset
    print("Initializing Validation Dataset...")
    val_dataset = CheXpertPlusDataset(
        csv_path=CSV_PATH,
        image_root=IMAGE_ROOT,
        tokenizer=tokenizer,
        split='valid',
        mock_images=False,
        labels_path="chexbert_labels/report_fixed.json"
    )
    
    # Limit dataset for testing
    if args.limit:
        print(f"Limiting datasets to {args.limit} samples for FAST smoke test...")
        train_dataset = torch.utils.data.Subset(train_dataset, range(min(len(train_dataset), args.limit)))
        val_dataset = torch.utils.data.Subset(val_dataset, range(min(len(val_dataset), args.limit)))
        
    print(f"Train size: {len(train_dataset)}, Val size: {len(val_dataset)}")
    
    # Initialize Model
    print("Initializing Model...")
    model = RadiologyVLM(model_id=MODEL_ID, vision_model_id=VISION_MODEL_ID)
    
    # Data Collator
    def collate_fn(batch):
        pixel_values = torch.stack([item['pixel_values'] for item in batch])
        input_ids = torch.stack([item['input_ids'] for item in batch])
        attention_mask = torch.stack([item['attention_mask'] for item in batch])
        labels = torch.stack([item['labels'] for item in batch])
        
        # Handle class labels
        if 'class_labels' in batch[0] and batch[0]['class_labels'].numel() > 0:
            class_labels = torch.stack([item['class_labels'] for item in batch])
        else:
            class_labels = None
            
        # Handle RadGraph annotations (pass as list of strings)
        radgraph_annotations = [item.get('radgraph_annotation', "") for item in batch]
        
        # Pass through text fields for evaluation (as list of strings)
        report_texts = [item.get('report_text', "") for item in batch]
        image_paths = [item.get('image_path', "") for item in batch]

        return {
            'pixel_values': pixel_values,
            'input_ids': input_ids,
            'attention_mask': attention_mask,
            'labels': labels,
            'class_labels': class_labels,
            'radgraph_annotations': radgraph_annotations,
            'report_text': report_texts,
            'image_path': image_paths
        }

    # Training Arguments - Optimized for Speed
    has_cuda = torch.cuda.is_available()
    training_args = TrainingArguments(
        output_dir=args.output_dir,
        per_device_train_batch_size=BATCH_SIZE,
        num_train_epochs=EPOCHS,
        learning_rate=LEARNING_RATE,
        # Speed optimizations (GPU only for some)
        gradient_accumulation_steps=8 if has_cuda else 2,  # Lower for CPU testing
        gradient_checkpointing=True,
        dataloader_num_workers=4 if has_cuda else 0,  # 0 for Windows/CPU compatibility
        dataloader_pin_memory=has_cuda,  # Only works with CUDA
        # Reduce I/O overhead
        logging_steps=10 if not has_cuda else 50,  # More frequent logging on CPU for feedback
        save_total_limit=2,
        # Core settings
        remove_unused_columns=False,
        report_to="none",
        save_safetensors=False,
        bf16=is_tpu or has_cuda,  # Mixed precision for speed
        fp16=False,
        # Evaluation/Checkpointing
        # NOTE: Disabled Trainer's eval (causes DynamicCache error). Using manual eval instead.
        eval_strategy="no",
        save_strategy="epoch",
        load_best_model_at_end=False,  # Requires eval_strategy enabled
        # Additional speedups
        optim="adamw_torch_fused" if has_cuda else "adamw_torch",
    )
    
    def compute_metrics(eval_pred):
        return {"dummy_metric": 0.0}

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        data_collator=collate_fn,
        compute_metrics=compute_metrics
    )
    
    print(f"Starting Training on device: {training_args.device}...")
    trainer.train()
    
    # Save Model Components
    output_path = "./final_model"
    os.makedirs(output_path, exist_ok=True)
    
    print("Saving LLM (LoRA)...")
    model.llm.save_pretrained(os.path.join(output_path, "llm"))
    
    print("Saving Vision Encoder...")
    model.vision_encoder.save_pretrained(os.path.join(output_path, "vision_encoder"))
    
    print("Saving Projector...")
    torch.save(model.projector.state_dict(), os.path.join(output_path, "projector.pt"))
    
    print("Saving Tokenizer...")
    tokenizer.save_pretrained(output_path)
    print("Training Complete.")

    # --- Evaluation ---
    print("\nRunning Evaluation on Validation Set...")
    try:
        import nltk
        from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction
        from nltk.translate.meteor_score import meteor_score
        from rouge_score import rouge_scorer
        from sklearn.metrics import roc_auc_score, f1_score, accuracy_score
        import numpy as np
        import json
        
        # Download wordnet for METEOR
        try:
            nltk.data.find('corpora/wordnet.zip')
        except LookupError:
            nltk.download('wordnet')

        # Try to import radgraph for evaluation
        try:
            from radgraph import allennlp
            print("RadGraph library imported successfully for evaluation.")
            radgraph_available = True
        except ImportError:
            print("RadGraph library not found. RadGraph F1 score will be skipped.")
            radgraph_available = False
        
        # Ensure tokenizer has pad token for generation
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
            
        model.eval()
        val_loader = DataLoader(val_dataset, batch_size=1, shuffle=False)
        
        refs = []
        hyps = []
        
        # For ROUGE
        rouge_scorer_obj = rouge_scorer.RougeScorer(['rougeL'], use_stemmer=True)
        rouge_l_scores = []
        
        # For METEOR
        meteor_scores = []
        
        # For Classification
        all_class_preds = []
        all_class_labels = []
        
        # For RadGraph
        radgraph_f1_scores = []

        # Evaluate on a subset (e.g., first 20 samples) to save time
        eval_limit = 20
        print(f"Generating reports and predictions for {min(len(val_dataset), eval_limit)} validation samples...")
        
        for i, batch in enumerate(val_loader):
            if i >= eval_limit:
                break
                
            pixel_values = batch['pixel_values'].to(model.llm.device)
            
            # 1. Generation
            # Use a fixed prompt for evaluation
            prompt = "Generate Findings:"
            prompt_inputs = tokenizer(prompt, return_tensors="pt").to(model.llm.device)
            
            generated_ids = model.generate(
                pixel_values, 
                input_ids=prompt_inputs.input_ids,
                max_new_tokens=100,
                # Deterministic generation settings
                do_sample=False,
                num_beams=1,
                no_repeat_ngram_size=3,
                repetition_penalty=1.2
            )
            generated_text = tokenizer.decode(generated_ids[0], skip_special_tokens=True)
            
            # Ground Truth Text
            true_text = batch['report_text'][0]
            
            # BLEU prep
            refs.append([true_text.split()]) 
            hyps.append(generated_text.split())
            
            # ROUGE
            r_score = rouge_scorer_obj.score(true_text, generated_text)
            rouge_l_scores.append(r_score['rougeL'].fmeasure)
            
            # METEOR
            m_score = meteor_score([true_text.split()], generated_text.split())
            meteor_scores.append(m_score)
            
            # RadGraph Score
            if radgraph_available:
                gt_annotation_json = batch['radgraph_annotation'][0]
                if gt_annotation_json:
                    try:
                        # For a full RadGraph F1, we would need to parse the generated_text into a RadGraph object
                        # using a RadGraph parser model. Since that's not available here, we can't compute
                        # the F1 score as defined in the paper (comparing two graphs).
                        # As a placeholder, we'll just acknowledge the presence of GT annotation.
                        # If a RadGraph parser were available, the code would look like:
                        # gt_graph = allennlp.radgraph_reader.read_json(gt_annotation_json)
                        # pred_graph = radgraph_parser_model.predict(generated_text) # This model is missing
                        # f1 = allennlp.compute_f1(gt_graph, pred_graph)
                        # radgraph_f1_scores.append(f1)
                        # For now, we'll just count how many GT annotations were present.
                        radgraph_f1_scores.append(1.0) # Placeholder for presence of GT annotation
                    except Exception as e:
                        print(f"Error processing RadGraph annotation for sample {i}: {e}")
            
            # 2. Classification
            if 'class_labels' in batch and batch['class_labels'].numel() > 0:
                class_logits = model.predict_class(pixel_values)
                class_probs = torch.sigmoid(class_logits).cpu().numpy()
                all_class_preds.append(class_probs[0])
                all_class_labels.append(batch['class_labels'][0].numpy())
            
            if i < 3: # Print first 3 examples
                print(f"\n--- Example {i+1} ---")
                print(f"GT: {true_text[:100]}...")
                print(f"Pred: {generated_text[:100]}...")
        
        # Compute Text Metrics
        smooth = SmoothingFunction().method1
        bleu1 = nltk.translate.bleu_score.corpus_bleu(refs, hyps, weights=(1, 0, 0, 0), smoothing_function=smooth)
        bleu4 = nltk.translate.bleu_score.corpus_bleu(refs, hyps, weights=(0.25, 0.25, 0.25, 0.25), smoothing_function=smooth)
        avg_rouge_l = sum(rouge_l_scores) / len(rouge_l_scores) if rouge_l_scores else 0.0
        avg_meteor = sum(meteor_scores) / len(meteor_scores) if meteor_scores else 0.0
        
        print(f"\nText Generation Results:")
        print(f"BLEU-1:  {bleu1:.4f}")
        print(f"BLEU-4:  {bleu4:.4f}")
        print(f"ROUGE-L: {avg_rouge_l:.4f}")
        print(f"METEOR:  {avg_meteor:.4f}")
        print(f"RadGraph Annotations Used: {len(radgraph_f1_scores)}/{min(len(val_dataset), eval_limit)}")
        
        # Compute Classification Metrics
        if all_class_labels:
            y_true = np.array(all_class_labels)
            y_pred = np.array(all_class_preds)
            
            print(f"Classification Data Shape: y_true {y_true.shape}, y_pred {y_pred.shape}")
            
            # Macro AUC
            try:
                # Check if we have at least one positive class to avoid errors
                if np.sum(y_true) > 0:
                    auc = roc_auc_score(y_true, y_pred, average='macro')
                    print(f"Classification AUC (Macro): {auc:.4f}")
                else:
                    print("Classification AUC: Skipped (no positive labels in validation set)")
            except Exception as e:
                print(f"Classification AUC: Could not compute ({e})")
                
            # F1 (threshold 0.5)
            y_pred_bin = (y_pred > 0.5).astype(int)
            y_true_int = y_true.astype(int)
            
            try:
                f1 = f1_score(y_true_int, y_pred_bin, average='macro')
                print(f"Classification F1 (Macro):  {f1:.4f}")
            except Exception as e:
                 print(f"Classification F1: Could not compute ({e})")
        else:
            print("No classification labels found in validation set.")
        
    except Exception as e:
        print(f"Evaluation failed: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    train()
