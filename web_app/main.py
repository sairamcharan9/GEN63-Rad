import sys
import os
import torch
import uvicorn
import re
import shutil
from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.staticfiles import StaticFiles
from fastapi.responses import RedirectResponse
from transformers import AutoTokenizer, AutoImageProcessor
from peft import PeftModel
from PIL import Image
import io
from google.cloud import storage

# Add parent directory to path to import src modules
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.model import RadiologyVLM

app = FastAPI(title="GEN63-RAD API")

# Mount static files
app.mount("/static", StaticFiles(directory="web_app/static"), name="static")

# ===== CONFIG =====
GCS_BUCKET = "chexpert-data-tonal-griffin-475400-e9"
GCS_RESULTS_PREFIX = "results_20251201_010201/"
LOCAL_MODEL_CACHE = "./model_cache"
DEFAULT_MODEL = "final_model"  # Local fallback

MODEL_ID = "microsoft/BioGPT-Large"
VISION_MODEL_ID = "google/siglip-base-patch16-224"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# Global state
model = None
tokenizer = None
image_processor = None
current_model_name = None
gcs_client = None

LABELS = [
    'Enlarged Cardiomediastinum', 'Cardiomegaly', 'Lung Opacity', 
    'Lung Lesion', 'Edema', 'Consolidation', 'Pneumonia', 'Atelectasis', 
    'Pneumothorax', 'Pleural Effusion', 'Pleural Other', 'Fracture', 
    'Support Devices', 'No Finding'
]

def clean_generated_text(text):
    """Remove BioGPT artifacts and clean up generated text."""
    text = re.sub(r'<\s*/?\s*\w+\s*>', '', text)
    text = re.sub(r'[▃▂▁▄▅▆▇█░▒▓]+', '', text)
    text = re.sub(r'\b\d(\s+\d)+\b', '', text)
    text = re.sub(r'\s+', ' ', text)
    text = re.sub(r'\s+([.,;:!?])', r'\1', text)
    text = text.strip()
    if len(text) < 10:
        return "No significant findings to report."
    return text

def get_gcs_client():
    global gcs_client
    if gcs_client is None:
        # Explicitly use the chexpert project
        # This overrides any GOOGLE_APPLICATION_CREDENTIALS env var
        try:
            from google.auth import default
            credentials, project = default()
            gcs_client = storage.Client(project="chexpert-data-tonal-griffin-475400-e9", credentials=credentials)
        except Exception as e:
            print(f"Warning: Could not get default credentials: {e}")
            gcs_client = storage.Client(project="chexpert-data-tonal-griffin-475400-e9")
    return gcs_client

def list_gcs_checkpoints():
    """List available checkpoints from GCS."""
    try:
        client = get_gcs_client()
        bucket = client.bucket(GCS_BUCKET)
        blobs = bucket.list_blobs(prefix=GCS_RESULTS_PREFIX)
        
        checkpoints = set()
        for blob in blobs:
            # Extract checkpoint folder name
            path = blob.name.replace(GCS_RESULTS_PREFIX, "")
            if path.startswith("checkpoint-"):
                checkpoint_name = path.split("/")[0]
                checkpoints.add(checkpoint_name)
        
        # Sort by checkpoint number
        sorted_checkpoints = sorted(checkpoints, key=lambda x: int(x.split("-")[1]) if "-" in x else 0)
        return sorted_checkpoints
    except Exception as e:
        print(f"Error listing GCS checkpoints: {e}")
        return []

def download_checkpoint_from_gcs(checkpoint_name):
    """Download a checkpoint from GCS to local cache."""
    local_path = os.path.join(LOCAL_MODEL_CACHE, checkpoint_name)
    
    # Check if already cached
    if os.path.exists(local_path) and os.path.exists(os.path.join(local_path, "projector.pt")):
        print(f"Using cached checkpoint: {local_path}")
        return local_path
    
    # Download from GCS
    print(f"Downloading {checkpoint_name} from GCS...")
    os.makedirs(local_path, exist_ok=True)
    
    try:
        client = get_gcs_client()
        bucket = client.bucket(GCS_BUCKET)
        prefix = f"{GCS_RESULTS_PREFIX}{checkpoint_name}/"
        blobs = bucket.list_blobs(prefix=prefix)
        
        for blob in blobs:
            # Get relative path within checkpoint
            rel_path = blob.name.replace(prefix, "")
            if rel_path and not rel_path.endswith("/"):
                local_file = os.path.join(local_path, rel_path)
                os.makedirs(os.path.dirname(local_file), exist_ok=True)
                print(f"  Downloading: {rel_path}")
                blob.download_to_filename(local_file)
        
        print(f"Downloaded checkpoint to: {local_path}")
        return local_path
    except Exception as e:
        print(f"Error downloading checkpoint: {e}")
        raise

def load_model_from_path(model_path, model_name):
    """Load model weights from a given path."""
    global model, tokenizer, image_processor, current_model_name
    
    print(f"Loading model from: {model_path}")
    
    # Initialize base architecture if not done
    if model is None:
        model = RadiologyVLM(model_id=MODEL_ID, vision_model_id=VISION_MODEL_ID, use_lora=False)
    
    # Load Projector
    projector_path = os.path.join(model_path, "projector.pt")
    if os.path.exists(projector_path):
        print(f"  Loading projector...")
        state_dict = torch.load(projector_path, map_location=DEVICE)
        model.projector.load_state_dict(state_dict)
    else:
        print(f"  WARNING: projector.pt not found in {model_path}")
    
    # Load LoRA adapter
    llm_path = os.path.join(model_path, "llm")
    if os.path.exists(llm_path):
        print(f"  Loading LoRA adapter...")
        # Need to reload base LLM if switching adapters
        if current_model_name is not None:
            # Reload base model
            from transformers import AutoModelForCausalLM
            model.llm = AutoModelForCausalLM.from_pretrained(MODEL_ID)
        model.llm = PeftModel.from_pretrained(model.llm, llm_path)
        model.llm.to(DEVICE)
    
    model.to(DEVICE)
    model.eval()
    
    # Load tokenizer & processor if not done
    if tokenizer is None:
        tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
    
    if image_processor is None:
        image_processor = AutoImageProcessor.from_pretrained(VISION_MODEL_ID)
    
    current_model_name = model_name
    print(f"Model '{model_name}' loaded successfully!")

@app.on_event("startup")
async def startup():
    os.makedirs(LOCAL_MODEL_CACHE, exist_ok=True)
    # Load default local model
    if os.path.exists(DEFAULT_MODEL):
        load_model_from_path(DEFAULT_MODEL, "final_model (local)")
    else:
        print("No local model found. Use /load-model to load from GCS.")

@app.get("/")
async def root():
    return RedirectResponse(url="/static/index.html")

@app.get("/models")
async def get_models():
    """List available models (local + GCS)."""
    models = []
    
    # Add local model if exists
    if os.path.exists(DEFAULT_MODEL):
        models.append({"name": "final_model", "source": "local", "display": "Final Model (Local)"})
    
    # Add cached models
    if os.path.exists(LOCAL_MODEL_CACHE):
        for name in os.listdir(LOCAL_MODEL_CACHE):
            if name.startswith("checkpoint-"):
                models.append({"name": name, "source": "cached", "display": f"{name} (Cached)"})
    
    # Add GCS models
    gcs_checkpoints = list_gcs_checkpoints()
    cached_names = {m["name"] for m in models}
    for cp in gcs_checkpoints:
        if cp not in cached_names:
            models.append({"name": cp, "source": "gcs", "display": f"{cp} (GCS)"})
    
    return {"models": models, "current": current_model_name}

@app.post("/load-model/{model_name}")
async def load_model_endpoint(model_name: str):
    """Load a specific model by name."""
    global current_model_name
    
    try:
        if model_name == "final_model":
            load_model_from_path(DEFAULT_MODEL, "final_model (local)")
        else:
            # Download from GCS if needed, then load
            local_path = download_checkpoint_from_gcs(model_name)
            load_model_from_path(local_path, model_name)
        
        return {"success": True, "loaded": current_model_name}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    if model is None:
        raise HTTPException(status_code=503, detail="No model loaded")
    
    try:
        contents = await file.read()
        image = Image.open(io.BytesIO(contents)).convert("RGB")
        
        inputs = image_processor(images=image, return_tensors="pt")
        pixel_values = inputs.pixel_values.to(DEVICE)
        
        # Classification
        with torch.no_grad():
            logits = model.predict_class(pixel_values)
            probs = torch.sigmoid(logits).cpu().numpy()[0]
        
        class_results = []
        for i, label in enumerate(LABELS):
            class_results.append({
                "label": label,
                "score": float(probs[i]),
                "percentage": f"{probs[i]*100:.1f}%"
            })
        class_results.sort(key=lambda x: x["score"], reverse=True)
        
        # Text Generation
        prompt = "Generate Findings:"
        prompt_inputs = tokenizer(prompt, return_tensors="pt").to(DEVICE)
        
        with torch.no_grad():
            generated_ids = model.generate(
                pixel_values=pixel_values,
                input_ids=prompt_inputs.input_ids,
                max_new_tokens=150,
                do_sample=False,
                num_beams=3,
                no_repeat_ngram_size=3
            )
        
        generated_text = tokenizer.decode(generated_ids[0], skip_special_tokens=True)
        if generated_text.startswith(prompt):
            generated_text = generated_text[len(prompt):].strip()
        generated_text = clean_generated_text(generated_text)
        
        return {
            "report": generated_text,
            "classifications": class_results,
            "model": current_model_name
        }
    except Exception as e:
        import traceback
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(e))

# ===== EVALUATION ENDPOINT =====
import pandas as pd
import numpy as np
from sklearn.metrics import roc_auc_score

CHEXLOCALIZE_ROOT = "chexlocalize/chexlocalize/CheXpert"
TEST_CSV = os.path.join(CHEXLOCALIZE_ROOT, "test_labels.csv")
TEST_IMAGE_ROOT = os.path.join(CHEXLOCALIZE_ROOT, "test")

@app.get("/evaluate")
async def evaluate_model(max_samples: int = 100):
    """Run evaluation on CheXlocalize test set and return AUC metrics.
    
    Args:
        max_samples: Maximum number of samples to evaluate (default 100 for speed)
    """
    if model is None:
        raise HTTPException(status_code=503, detail="No model loaded")
    
    if not os.path.exists(TEST_CSV):
        raise HTTPException(status_code=404, detail=f"Test dataset not found at {TEST_CSV}")
    
    try:
        print(f"Starting evaluation with model: {current_model_name} (max_samples={max_samples})")
        
        # Load test labels
        df = pd.read_csv(TEST_CSV)
        
        # Limit samples for faster evaluation
        if max_samples and max_samples < len(df):
            df = df.sample(n=max_samples, random_state=42)
            
        print(f"Evaluating on {len(df)} samples")
        
        # Get label columns (the 14 CheXpert labels)
        label_cols = [col for col in df.columns if col in LABELS]
        print(f"Found {len(label_cols)} label columns")
        
        all_preds = []
        all_labels = []
        processed = 0
        errors = 0
        
        # Process each image
        for idx, row in df.iterrows():
            try:
                # Get image path
                image_path = os.path.join(TEST_IMAGE_ROOT, row['Path'].replace("CheXpert/test/", ""))
                if not os.path.exists(image_path):
                    # Try alternate path format
                    image_path = os.path.join(CHEXLOCALIZE_ROOT, row['Path'])
                
                if not os.path.exists(image_path):
                    errors += 1
                    continue
                
                # Load and preprocess image
                image = Image.open(image_path).convert("RGB")
                inputs = image_processor(images=image, return_tensors="pt")
                pixel_values = inputs.pixel_values.to(DEVICE)
                
                # Get predictions
                with torch.no_grad():
                    logits = model.predict_class(pixel_values)
                    probs = torch.sigmoid(logits).cpu().numpy()[0]
                
                # Get ground truth labels (handle -1 as 0)
                labels = []
                for col in label_cols:
                    val = row[col]
                    # Treat uncertain (-1) as negative (0)
                    labels.append(1.0 if val == 1 else 0.0)
                
                all_preds.append(probs[:len(label_cols)])
                all_labels.append(labels)
                processed += 1
                
                if processed % 50 == 0:
                    print(f"Processed {processed} images...")
                    
            except Exception as e:
                errors += 1
                continue
        
        print(f"Evaluation complete: {processed} processed, {errors} errors")
        
        if processed == 0:
            return {"error": "No images could be processed", "model": current_model_name}
        
        # Compute AUC
        y_true = np.array(all_labels)
        y_pred = np.array(all_preds)
        
        per_class_auc = {}
        valid_aucs = []
        
        for i, label in enumerate(label_cols):
            try:
                # Check if both classes present
                if len(np.unique(y_true[:, i])) > 1:
                    auc = roc_auc_score(y_true[:, i], y_pred[:, i])
                    per_class_auc[label] = round(auc, 4)
                    valid_aucs.append(auc)
                else:
                    per_class_auc[label] = "N/A (single class)"
            except Exception as e:
                per_class_auc[label] = f"Error: {str(e)}"
        
        macro_auc = round(np.mean(valid_aucs), 4) if valid_aucs else 0.0
        
        result = {
            "model": current_model_name,
            "num_samples": processed,
            "num_errors": errors,
            "macro_auc": macro_auc,
            "per_class_auc": per_class_auc,
            "timestamp": pd.Timestamp.now().isoformat()
        }
        
        # Save to cache
        save_eval_result(result)
        
        return result
        
    except Exception as e:
        import traceback
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(e))

# ===== EVAL HISTORY =====
import json
from datetime import datetime

EVAL_CACHE_FILE = "eval_cache.json"

def load_eval_cache():
    if os.path.exists(EVAL_CACHE_FILE):
        with open(EVAL_CACHE_FILE, "r") as f:
            return json.load(f)
    return []

def save_eval_result(result):
    cache = load_eval_cache()
    cache.append(result)
    # Keep only last 50 results
    cache = cache[-50:]
    with open(EVAL_CACHE_FILE, "w") as f:
        json.dump(cache, f, indent=2)

@app.get("/eval-history")
async def get_eval_history():
    """Get saved evaluation results."""
    return {"history": load_eval_cache()}

@app.delete("/eval-history")
async def clear_eval_history():
    """Clear evaluation history."""
    if os.path.exists(EVAL_CACHE_FILE):
        os.remove(EVAL_CACHE_FILE)
    return {"message": "History cleared"}

if __name__ == "__main__":
    uvicorn.run("web_app.main:app", host="0.0.0.0", port=8000, reload=True)
