import json
import os
import re
import shutil
import time
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"
import torch
from torch.utils.data import DataLoader
from transformers import AutoTokenizer, Trainer, TrainerCallback, TrainingArguments
from conditions import MODES, ConditionInput, cuts_for_share, load_cross_fitted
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

    def resume(self, progress, log):
        """Continue from what BackupCallback saved, including the best model so far."""
        self.epoch, self.best, self.best_state = progress["epoch"], progress["best"], progress["best_state"]
        with open(self.log_path, "w") as f:
            f.write(log)
        self.restore_best()  # the Trainer loads the latest weights over it afterwards
        self.model.save_components(self.best_path)


class BackupCallback(TrainerCallback):
    """After every epoch, copy what is needed to go on to a safe place, such as Google Drive.

    The frozen weights are left out, because they are the public ones: a full checkpoint of
    BioGPT-Large has several GB. The two newest backups are kept, in case the last one is cut off.
    """
    PROGRESS = "progress.pt"

    def __init__(self, model, tracker, backup_dir, settings):
        self.model, self.tracker, self.backup_dir, self.settings = model, tracker, backup_dir, settings
        os.makedirs(backup_dir, exist_ok=True)

    @staticmethod
    def find(backup_dir):
        """Backup folders, newest first."""
        names = [n for n in os.listdir(backup_dir) if re.fullmatch(r"backup-\d+", n)]
        return [os.path.join(backup_dir, n) for n in sorted(names, key=lambda n: -int(n[7:]))]

    def on_save(self, args, state, control, **kwargs):
        checkpoint = os.path.join(args.output_dir, f"checkpoint-{state.global_step}")
        target = os.path.join(self.backup_dir, f"backup-{state.global_step}")
        partial = target + ".partial"
        for folder in (partial, target):
            shutil.rmtree(folder, ignore_errors=True)
        shutil.copytree(checkpoint, partial, ignore=shutil.ignore_patterns(RadiologyVLM.RAW_CHECKPOINT))
        shutil.copy(self.tracker.log_path, partial)
        weights = {name: p.detach().cpu() for name, p in self.model.named_parameters() if p.requires_grad}
        torch.save({"weights": weights, "epoch": self.tracker.epoch, "best": self.tracker.best,
                    "best_state": self.tracker.best_state, "settings": self.settings},
                   os.path.join(partial, self.PROGRESS))
        os.rename(partial, target)
        for old in self.find(self.backup_dir)[2:]:
            shutil.rmtree(old, ignore_errors=True)
        print(f"Backup of epoch {self.tracker.epoch} saved to {target}")

    def restore(self):
        """Folder of the newest readable backup, or None. Raises if it was made with other settings."""
        for folder in self.find(self.backup_dir):
            try:
                progress = torch.load(os.path.join(folder, self.PROGRESS), map_location="cpu", weights_only=True)
                torch.load(os.path.join(folder, "optimizer.pt"), map_location="cpu", weights_only=True)
                with open(os.path.join(folder, "trainer_state.json")) as f:
                    json.load(f)
                with open(os.path.join(folder, os.path.basename(self.tracker.log_path))) as f:
                    log = f.read()
            except Exception as e:
                print(f"Backup {folder} cannot be read, trying an older one: {e}")
                continue
            if progress["settings"] != self.settings:
                raise ValueError(f"{folder} was made with other settings: {progress['settings']}, now "
                                 f"{self.settings}. Use the same settings or another --backup_dir.")
            self.tracker.resume(progress, log)
            print(f"Resuming after epoch {self.tracker.epoch} from {folder}")
            return folder
        print(f"No usable backup in {self.backup_dir}, starting from the beginning.")
        return None


class StepTimer(TrainerCallback):
    """Time of each update. The first one is left out of the average, because it includes warming up."""
    def __init__(self):
        self.ends = []

    def on_step_end(self, args, state, control, **kwargs):
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        self.ends.append(time.perf_counter())

    def seconds_per_update(self):
        return (self.ends[-1] - self.ends[0]) / (len(self.ends) - 1)


class RadiologyTrainer(Trainer):
    """Trainer with an own learning rate for the score layer, able to resume from a small backup."""
    # Weight decay of the score layer, tuned together with its rate (openi/RESULTS.md)
    CLASSIFIER_WEIGHT_DECAY = 0.1

    def __init__(self, *args, classifier_learning_rate, **kwargs):
        super().__init__(*args, **kwargs)
        self.classifier_learning_rate = classifier_learning_rate

    def create_optimizer(self):
        if self.optimizer is None:
            score_layer = list(self.model.classifier.parameters())
            ids = {id(p) for p in score_layer}
            others = [p for p in self.model.parameters() if p.requires_grad and id(p) not in ids]
            cls, options = self.get_optimizer_cls_and_kwargs(self.args, self.model)
            self.optimizer = cls([
                {"params": others, "weight_decay": self.args.weight_decay},
                {"params": score_layer, "lr": self.classifier_learning_rate,
                 "weight_decay": self.CLASSIFIER_WEIGHT_DECAY},
            ], **options)
        return self.optimizer

    def _load_from_checkpoint(self, resume_from_checkpoint, model=None):
        progress = torch.load(os.path.join(resume_from_checkpoint, BackupCallback.PROGRESS),
                              map_location="cpu", weights_only=True)
        unknown = self.model.load_state_dict(progress["weights"], strict=False).unexpected_keys
        if unknown:
            raise ValueError(f"The backup does not fit this model: {unknown[:3]}")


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
    parser.add_argument('--learning_rate', type=float, default=2e-4, help="Learning rate of the text side")
    parser.add_argument('--classifier_learning_rate', type=float, default=3e-3,
                        help="Learning rate of the score layer")
    parser.add_argument('--backup_dir', type=str, help="Save what is needed to go on here after every epoch")
    parser.add_argument('--resume', action='store_true', help="Go on from the newest backup in --backup_dir, if any")
    parser.add_argument('--time_steps', type=int, default=0,
                        help="Only time this many updates, print how long the full run takes, and save no model")
    parser.add_argument('--model_id', type=str, default="microsoft/BioGPT-Large", help="Language model, e.g. gpt2")
    parser.add_argument('--conditions', choices=MODES, default="none",
                        help="Findings the decoder is told while training (see conditions.py); none is the baseline")
    parser.add_argument('--condition_file', type=str,
                        help="Cross-fitted decisions and error rates, from openi/condition_errors.py")
    parser.add_argument('--condition_dropout', type=float, default=0.3,
                        help="Share of training images whose conditions are withheld")
    parser.add_argument('--seed', type=int, default=42, help="Seed of the training and of the condition errors")
    args = parser.parse_args()
    if args.conditions != "none" and not args.condition_file:
        parser.error("--conditions needs --condition_file: it says how often each finding is listed")
    if args.resume and not args.backup_dir:
        parser.error("--resume needs --backup_dir")
    if args.time_steps == 1 or args.time_steps < 0:
        parser.error("--time_steps needs at least 2, because the first update is not counted")

    # Configuration
    BATCH_SIZE = args.batch_size
    EPOCHS = args.epochs
    LEARNING_RATE = args.learning_rate
    IMAGE_ROOT = args.image_root
    CSV_PATH = args.csv_path
    MODEL_ID = args.model_id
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
    
    # Conditions: findings told to the decoder while training
    conditions = condition_config = None
    if args.conditions != "none":
        fitted = load_cross_fitted(args.condition_file)
        conditions = ConditionInput(args.conditions, fitted["names"], fitted["rates"], fitted["decisions"],
                                    args.condition_dropout, args.seed)
        condition_config = {"mode": args.conditions, "names": fitted["names"], "thresholds": None,
                            "dropout": args.condition_dropout, "seed": args.seed}
    
    # Initialize Training Dataset
    print("Initializing Training Dataset...")
    train_dataset = CheXpertPlusDataset(
        csv_path=CSV_PATH,
        image_root=IMAGE_ROOT,
        tokenizer=tokenizer,
        split='train',
        mock_images=False,
        labels_path="chexbert_labels/report_fixed.json",
        conditions=conditions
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
    
    if conditions and conditions.names != train_dataset.label_cols:
        raise ValueError(f"{args.condition_file} lists other findings than the label file")
    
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
    model.condition_config = condition_config
    print("Trained weights per part:", model.trainable_counts())
    # From the images that are trained on only, never from validation
    model.pos_weight = compute_pos_weight(train_labels)
    print("Positive weights:", dict(zip(train_labels.columns, model.pos_weight.tolist())))
    
    # Data Collator
    def collate_fn(batch):
        # Cut the padding after the longest report of the batch. It is masked everywhere, so this
        # changes the time and memory only, not the loss.
        longest = max(int(item['attention_mask'].sum()) for item in batch)
        pixel_values = torch.stack([item['pixel_values'] for item in batch])
        input_ids = torch.stack([item['input_ids'][:longest] for item in batch])
        attention_mask = torch.stack([item['attention_mask'][:longest] for item in batch])
        labels = torch.stack([item['labels'][:longest] for item in batch])
        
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
        max_steps=args.time_steps or -1,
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
        seed=args.seed,
        # Evaluation/Checkpointing
        # NOTE: Disabled Trainer's eval (causes DynamicCache error). Using manual eval instead.
        eval_strategy="no",
        save_strategy="no" if args.time_steps else "epoch",
        load_best_model_at_end=False,  # Requires eval_strategy enabled
        # Additional speedups
        optim="adamw_torch_fused" if has_cuda else "adamw_torch",
    )
    
    def compute_metrics(eval_pred):
        return {"dummy_metric": 0.0}

    trainer = RadiologyTrainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        data_collator=collate_fn,
        compute_metrics=compute_metrics,
        classifier_learning_rate=args.classifier_learning_rate
    )
    if args.time_steps:
        timer = StepTimer()
        trainer.add_callback(timer)
        trainer.train()
        batches = -(-len(train_dataset) // BATCH_SIZE)
        updates = -(-batches // training_args.gradient_accumulation_steps) * EPOCHS
        seconds = timer.seconds_per_update()
        print(f"\nTIMING: {seconds:.1f} seconds per update over {len(timer.ends) - 1} updates. "
              f"{updates} updates take about {seconds * updates / 3600:.1f} hours, "
              "plus validation and writing the reports.")
        return
    os.makedirs(args.output_dir, exist_ok=True)
    model.save_condition_config(args.output_dir)  # raw checkpoints below it read this
    tracker = ValidationTracker(model, val_dataset, collate_fn, BATCH_SIZE, args.output_dir)
    trainer.add_callback(tracker)
    resume_from = None
    if args.backup_dir:
        settings = {name: getattr(args, name) for name in
                    ("epochs", "batch_size", "limit", "learning_rate", "classifier_learning_rate",
                     "model_id", "conditions", "condition_dropout", "seed")}
        settings["train_images"] = len(train_dataset)
        backup = BackupCallback(model, tracker, args.backup_dir, settings)
        trainer.add_callback(backup)
        if args.resume:
            resume_from = backup.restore()
    
    print(f"Starting Training on device: {training_args.device}...")
    trainer.train(resume_from_checkpoint=resume_from)
    
    # Save Model Components
    output_path = "./final_model"
    tracker.restore_best()
    if conditions:
        # List each finding as often as the cross-fitted classifier does, by the scores of this model's own layer
        few = range(0, len(train_dataset), max(1, len(train_dataset) // 1000))
        model.eval()
        scores = torch.cat([torch.sigmoid(model.predict_class(batch['pixel_values'].to(model.classifier.weight.device)))
                            .float().cpu() for batch in DataLoader(torch.utils.data.Subset(train_dataset, few),
                                                                   batch_size=BATCH_SIZE, collate_fn=collate_fn)])
        share = [sum(row[c] for row in fitted["decisions"].values()) / len(fitted["decisions"])
                 for c in range(len(fitted["names"]))]
        condition_config["thresholds"] = cuts_for_share(scores.numpy(), share)
        model.save_condition_config(args.output_dir)
        model.save_condition_config(tracker.best_path)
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
        
        started = time.perf_counter()
        for i, batch in enumerate(val_loader):
            if i >= eval_limit:
                break
                
            pixel_values = batch['pixel_values'].to(model.llm.device)
            
            # Generation
            # Use a fixed prompt for evaluation
            # The baseline gets the prompt only, a model with conditions also its own predicted findings
            generated_text = model.write_report(
                pixel_values,
                max_new_tokens=100,
                # Deterministic generation settings
                do_sample=False,
                num_beams=1,
                no_repeat_ngram_size=3,
                repetition_penalty=1.2
            )[0]
            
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
        
        print(f"Wrote {len(hyps)} reports in {time.perf_counter() - started:.0f} seconds.")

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
