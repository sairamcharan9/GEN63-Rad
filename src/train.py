import json
import os
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"
import torch
from torch.utils.data import DataLoader
from transformers import AutoTokenizer, Trainer, TrainerCallback, TrainingArguments
from data import CheXpertPlusDataset, compute_pos_weight
from metrics import classification_report, print_report
from model import RadiologyVLM


def score_dataset(model, dataset, collate_fn, batch_size):
    """Classification report over every image of a dataset."""
    model.eval()
    scores, labels = [], []
    for batch in DataLoader(dataset, batch_size=batch_size, shuffle=False, collate_fn=collate_fn):
        logits = model.predict_class(batch['pixel_values'].to(model.classifier.weight.device))
        scores.append(torch.sigmoid(logits).float().cpu())
        labels.append(batch['class_labels'])
    return classification_report(torch.cat(labels).numpy(), torch.cat(scores).numpy(), dataset.label_cols)


class ValidationTracker(TrainerCallback):
    """After every epoch: score the validation set, log it, and keep the best model.

    Best means the highest macro AUC. If AUC is undefined for every label, the last epoch wins.
    """
    def __init__(self, model, dataset, collate_fn, batch_size, output_dir):
        self.model, self.dataset, self.collate_fn = model, dataset, collate_fn
        self.batch_size = batch_size
        self.log_path = os.path.join(output_dir, "val_metrics.jsonl")
        self.best_path = os.path.join(output_dir, "best_model")
        self.epoch, self.best, self.best_state = 0, None, None
        os.makedirs(output_dir, exist_ok=True)
        open(self.log_path, "w").close()

    def on_epoch_end(self, args, state, control, **kwargs):
        self.epoch += 1
        report = score_dataset(self.model, self.dataset, self.collate_fn, self.batch_size)
        print(f"\nValidation after epoch {self.epoch}:")
        print_report(report)
        entry = {"epoch": self.epoch, "updates": state.global_step, **report}
        with open(self.log_path, "a") as f:
            f.write(json.dumps(entry) + "\n")

        auc, best_auc = entry["macro_auc"], self.best and self.best["macro_auc"]
        if best_auc is None or (auc is not None and auc > best_auc):
            self.best = entry
            self.best_state = {name: p.detach().cpu().clone()
                               for name, p in self.model.named_parameters() if p.requires_grad}
            self.model.save_components(self.best_path)

    def restore_best(self):
        self.model.load_state_dict(self.best_state, strict=False)


def train():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--image_root', type=str, default="PNG_filtered", help="Path to image directory")
    parser.add_argument('--csv_path', type=str, default="df_chexpert_plus_240401.csv", help="Path to CSV file")
    parser.add_argument('--output_dir', type=str, default="./results", help="Directory to save results")
    parser.add_argument('--epochs', type=int, default=1, help="Number of epochs")
    parser.add_argument('--batch_size', type=int, default=2, help="Batch size")
    parser.add_argument('--limit', type=int, default=100, help="Limit the training set; validation always uses every image")
    parser.add_argument('--text_eval_limit', type=int, default=20,
                        help="Number of validation images for the slow text metrics (0 = all)")
    parser.add_argument('--learning_rate', type=float, default=2e-4, help="Learning rate")
    args = parser.parse_args()

    # Configuration
    BATCH_SIZE = args.batch_size
    EPOCHS = args.epochs
    LEARNING_RATE = args.learning_rate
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
    train_labels = train_dataset.df[train_dataset.label_cols]
    if args.limit:
        train_labels = train_labels.iloc[:args.limit]
        print(f"Limiting the training set to {args.limit} samples...")
        train_dataset = torch.utils.data.Subset(train_dataset, range(min(len(train_dataset), args.limit)))
        
    print(f"Train size: {len(train_dataset)}, Val size: {len(val_dataset)}")
    
    # Initialize Model
    print("Initializing Model...")
    model = RadiologyVLM(model_id=MODEL_ID, vision_model_id=VISION_MODEL_ID)
    # From the images that are trained on only, never from validation
    model.pos_weight = compute_pos_weight(train_labels)
    print("Positive weights:", dict(zip(train_labels.columns, model.pos_weight.tolist())))
    
    # Data Collator
    def collate_fn(batch):
        pixel_values = torch.stack([item['pixel_values'] for item in batch])
        input_ids = torch.stack([item['input_ids'] for item in batch])
        attention_mask = torch.stack([item['attention_mask'] for item in batch])
        labels = torch.stack([item['labels'] for item in batch])
        
        class_labels = torch.stack([item['class_labels'] for item in batch])
        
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
    tracker = ValidationTracker(model, val_dataset, collate_fn, BATCH_SIZE, args.output_dir)
    trainer.add_callback(tracker)
    
    print(f"Starting Training on device: {training_args.device}...")
    trainer.train()
    
    # Save Model Components
    output_path = "./final_model"
    tracker.restore_best()
    print(f"Saving the model of epoch {tracker.best['epoch']}, "
          f"the best of {tracker.epoch} by validation AUC ({tracker.best['macro_auc']})...")
    model.save_components(output_path)
    
    print("Saving Tokenizer...")
    tokenizer.save_pretrained(output_path)
    print("Training Complete.")

    # --- Text metrics ---
    print("\nRunning Text Evaluation on Validation Set...")
    try:
        import nltk
        from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction
        from nltk.translate.meteor_score import meteor_score
        from rouge_score import rouge_scorer
        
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
        
        # For RadGraph
        radgraph_f1_scores = []

        eval_limit = min(args.text_eval_limit or len(val_dataset), len(val_dataset))
        print(f"Generating reports for {eval_limit} of {len(val_dataset)} validation samples...")
        
        for i, batch in enumerate(val_loader):
            if i >= eval_limit:
                break
                
            pixel_values = batch['pixel_values'].to(model.llm.device)
            
            # Generation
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
        print(f"RadGraph Annotations Used: {len(radgraph_f1_scores)}/{eval_limit}")
        
    except Exception as e:
        print(f"Evaluation failed: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    train()
