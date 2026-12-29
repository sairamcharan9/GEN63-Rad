# Radiology Vision-Language Model for Automated Report Generation

## Project Overview

This project implements a state-of-the-art Vision-Language Model (VLM) for automated radiology report generation from chest X-ray images using the CheXpert Plus dataset. The model performs multi-task learning combining report generation and disease classification with instruction-following capabilities.

## Table of Contents
1. [Architecture](#architecture)
2. [Features](#features)
3. [Dataset](#dataset)
4. [Implementation Details](#implementation-details)
5. [Installation](#installation)
6. [Usage](#usage)
7. [Results](#results)
8. [Project Structure](#project-structure)

## Architecture

### Model Components

1. **Vision Encoder**: SigLIP (Sigmoid Loss for Language Image Pre-Training)
   - Model: `google/siglip-base-patch16-224`
   - Purpose: Extract visual features from chest X-ray images
   - Output: 196 patch embeddings (14×14 patches) of dimension 768

2. **Language Model**: BioGPT-Large
   - Model: `microsoft/BioGPT-Large`
   - Purpose: Generate clinical reports with biomedical domain expertise
   - Training: LoRA (Low-Rank Adaptation) for efficient fine-tuning

3. **Projector**: MLP (Multi-Layer Perceptron)
   - Maps vision embeddings (768D) to LLM embedding space
   - 2-layer MLP with GELU activation for better alignment
   - Fully trainable

4. **Bi-Directional Alignment**:
   - **Cross-Modal Attention**: Explicitly attends to image features during generation
   - **Contrastive Loss**: Aligns image and text embeddings in shared space

5. **Classification Head**: Multi-task learning component
   - Predicts 14 CheXpert pathology labels
   - Uses Global Average Pooling + Linear layer
   - Loss: Binary Cross-Entropy with Logits, weighted per label; unsure labels are left out

### Multi-Task Learning

The model simultaneously performs:
- **Report Generation**: Causal language modeling with cross-entropy loss
- **Disease Classification**: Multi-label classification with BCE loss
- **Contrastive Alignment**: InfoNCE loss for visual grounding
- **Combined Loss**: `0.7 * LM + 0.2 * Class + 0.1 * Contrastive`

The class loss counts positive images more, by negatives / positives per label. The scores in the web app
are therefore good for ranking but are not calibrated probabilities: rare conditions score too high.

## Features

### 1. Instruction Tuning
Inspired by LLaVA-Rad and CheXinstruct, the model supports multiple instruction formats:
- "Generate Report:"
- "Describe the findings:"
- "What does this X-ray show?"
- "Write a radiology report:"
- "Analyze the image:"
- "Findings and Impression:"
- "Provide a clinical report:"
- "Interpret the chest radiograph:"

Training uses random prompt sampling for robustness.

### 2. Multi-Task Classification
Predicts probabilities for 14 CheXpert pathologies:
- Enlarged Cardiomediastinum
- Cardiomegaly
- Lung Opacity
- Lung Lesion
- Edema
- Consolidation
- Pneumonia
- Atelectasis
- Pneumothorax
- Pleural Effusion
- Pleural Other
- Fracture
- Support Devices
- No Finding

### 3. Comprehensive Evaluation Metrics

**Text Generation Metrics:**
- BLEU-1, BLEU-4
- ROUGE-L
- METEOR

**Classification Metrics:**
- AUC-ROC and F1 per label with image counts, and their macro averages
- Computed on the full validation set after every epoch and saved to `val_metrics.jsonl`

## Dataset

### CheXpert Plus
- **Source**: Stanford AIMI
- **Total Size**: ~220,000+ chest X-ray images
- **Filtered Size**: ~36,000+ (Frontal samples with Findings & Impression)
- **Current Training Set**: **7,500 sample curated subset** (for rapid experimentation stability)
- **Annotations**: 
  - Radiology reports (Findings + Impression sections)
  - CheXbert labels (14 pathologies)
  - RadGraph knowledge graphs (for future enhancement)

### Data Processing
1. **Filtering**: Only frontal images whose report has a Findings section
2. **Labels**: Unsure labels (-1) are masked. Blank labels count as negative, because reports mostly name what is present
3. **Split**: Official train/validation split; training stops if a patient is in both
4. **Image Preprocessing**: SigLIP image processor, the same in training and in the web app

## Implementation Details

### Training Configuration
```python
- Batch Size: 8 (per device)
- Learning Rate: 2e-4
- Epochs: 3
- Optimizer: AdamW (via Hugging Face Trainer)
- LoRA Config:
  - Rank (r): 16
  - Alpha: 32
  - Dropout: 0.05
  - Target Modules: ["q_proj", "v_proj"]
```

### Hardware Requirements
- **Minimum**: 16GB RAM (CPU training possible but slow)
- **Recommended**: 
  - GPU with 16GB+ VRAM (NVIDIA V100/A100)
  - 32GB RAM
  - Google Colab with GPU runtime (Free tier sufficient)

### Software Dependencies
```
torch>=2.0.0
transformers>=4.35.0
peft>=0.6.0
pandas
pillow
scikit-learn
nltk
rouge-score
```

## Installation

### Local Setup
```bash
# Clone repository
git clone https://github.com/YOUR_USERNAME/AI-chexpert.git
cd AI-chexpert

# Install dependencies
pip install -r requirements.txt

# Download NLTK data
python -c "import nltk; nltk.download('wordnet')"
```

### Google Colab Setup
```python
# Authenticate
from google.colab import auth
auth.authenticate_user()

# Set project
!gcloud config set project tonal-griffin-475400-e9

# Download data from GCS
!gsutil cp gs://chexpert-data-tonal-griffin-475400-e9/*.zip .
!gsutil cp gs://chexpert-data-tonal-griffin-475400-e9/*.csv .

# Unzip data
import glob
for zip_file in glob.glob("*.zip"):
    !unzip -q -o "{zip_file}"
```

## Usage

### Training
```bash
# Local training (debug smoke test)
python src/train.py --image_root PNG_filtered --limit 50 --epochs 1

# Colab Training (7.5k subset)
python src/train.py --image_root . --limit 7500 --epochs 5 --batch_size 16
```

### Predicted conditions as input (off by default)
The decoder can get the predicted findings as text, "Conditions: Edema, Fracture.", before the prompt. Without
`--conditions` the model trains as before.
```bash
python openi/condition_errors.py     # real classifier errors on Open-I, needs openi_data
cd openi_data
python ../src/train.py --csv_path df_chexpert_plus_240401.csv --image_root . --model_id gpt2 --limit 0 \
  --epochs 5 --batch_size 8 --conditions matched --condition_file conditions_shared.json --seed 1
python ../src/measure_conditions.py --model final_model --model_id gpt2 --image_root . --split test \
  --condition_file conditions_shared.json
```
`--conditions` sets the errors put into the training conditions: `true` (none), `uniform` (one rate for all),
`matched` (each finding's own rate), `permuted` (the same rates, given to other findings) or `predicted` (the
classifier's own decisions). No model has been trained this way yet. Why it exists, and what it could show:
[Condition trust novelty verdict](reports/Condition%20trust%20novelty%20verdict.md).

### Inference
```python
from src.model import RadiologyVLM
from transformers import AutoTokenizer, AutoImageProcessor
from PIL import Image
import torch

# Load a trained model: a final_model folder, or a raw training checkpoint with pytorch_model.bin.
# It stops with an error if a trained part is missing.
model = RadiologyVLM.from_checkpoint(
    "final_model", "microsoft/BioGPT-Large", "google/siglip-base-patch16-224")

# Load image
image = Image.open("path/to/xray.png").convert('RGB')
image_processor = AutoImageProcessor.from_pretrained("google/siglip-base-patch16-224")
pixel_values = image_processor(images=image, return_tensors="pt").pixel_values

# Tokenize prompt
tokenizer = AutoTokenizer.from_pretrained("microsoft/BioGPT-Large")
prompt = "Generate Findings:"
prompt_inputs = tokenizer(prompt, return_tensors="pt")

# Generate report
with torch.no_grad():
    generated_ids = model.generate(
        pixel_values, 
        input_ids=prompt_inputs.input_ids,
        max_new_tokens=150,
        num_beams=4,
        repetition_penalty=1.3
    )
    report = tokenizer.decode(generated_ids[0], skip_special_tokens=True)
    
    # Predict diseases
    class_logits = model.predict_class(pixel_values)
    class_probs = torch.sigmoid(class_logits)

print(f"Generated Report: {report}")
print(f"Disease Probabilities: {class_probs}")
```

## Results

**The two earlier training runs never trained the score layer.** Their checkpoints and logs were found in
the project's bucket. On 127 frontal CheXpert test images their macro AUC is 0.503 (December 1, 2025,
GPT-2) and 0.464 (December 8, 2025, BioGPT-Large), which is guessing.

A new score layer, trained only on open Indiana University X-rays, reaches 0.728 on the same images. This
is part of the official test set, so it is not comparable with published results. The reports the model
writes have not been measured. All figures and how they were made: [openi/RESULTS.md](openi/RESULTS.md).
[REAL_RUN.md](REAL_RUN.md) has the commands to train the full model on CheXpert.

### Projected, not measured
| Metric | Projected |
|--------|-----------|
| BLEU-4 | 0.15-0.25 |
| ROUGE-L | 0.30-0.40 |
| AUC (Macro) | 0.75-0.85 |
| F1 (Macro) | 0.60-0.75 |

The report and the poster in `documentation/` show an AUC of 0.82 and an F1 of 0.71. Those are
projected as well.

### Training loss of the December 8 run
From its `trainer_state.json`: 29.31 at epoch 0.85, 6.75 at 1.70, 4.53 at 2.55, 3.65 at 3.39 and 3.00 at
4.24. The code of that time could log the loss up to 8 times too large, see [HILL_CLIMB.md](HILL_CLIMB.md).

### Noted before training, no log kept
BLEU-1 0.0299, BLEU-4 0.0012, ROUGE-L 0.0751, METEOR 0.0256, AUC (Macro) 0.4907, F1 (Macro) 0.0373. The
evaluation code of that time used at most 20 images.

### Tests
```bash
python -m pytest tests
```
The tests use a tiny random model and made-up images on a CPU and download nothing. They prove that
the code works, not how good the model is.

## Project Structure

```
AI-chexpert/
├── src/
│   ├── conditions.py        # Predicted conditions as decoder input, and their errors
│   ├── condition_tests.py   # Copying, trust and F1 measures
│   ├── data.py              # Dataset implementation
│   ├── measure_conditions.py # Tests a trained model with changed conditions
│   ├── metrics.py           # AUC, F1 and counts per label
│   ├── model.py             # RadiologyVLM architecture, saving and loading
│   └── train.py             # Training script
├── tests/                   # One test per known fault, on a tiny model
├── web_app/                 # FastAPI app
├── chexbert_labels/
│   └── report_fixed.json    # CheXbert annotations
├── annotations_KG/
│   ├── section_findings.json
│   └── section_impression.json
├── PNG_filtered/            # Filtered dataset
│   ├── train/
│   └── valid/
├── final_submission.ipynb   # Colab notebook
├── inference_test.py        # Standalone inference script
├── sync_code_to_gcs.ps1    # GCS sync script
├── requirements.txt
└── README.md
```

## Project Phases

### Phase 1: Dataset Preparation
- Downloaded CheXpert Plus dataset
- Set up data pipeline with filtering
- Integrated CheXbert labels
- Created initial dataset loader

### Phase 2: Model Development
- Implemented base VLM architecture
- Added LoRA for efficient fine-tuning
- Integrated multi-task learning (classification head)
- Implemented instruction tuning with randomized prompts
- Added comprehensive evaluation metrics

### Phase 3: Training & Evaluation
- Set up Google Cloud Storage for data/code sync
- Created Colab notebook for cloud training
- Implemented smoke testing pipeline
- Added inference demo capabilities
- Fixed label sanitization for robust metrics

## Innovation & Differentiation

### Novel Contributions
1. **Multi-Task Learning**: Combines report generation with disease classification
2. **Instruction Tuning**: Flexible prompt-based generation (8 different formats)
3. **Label Handling**: Unsure labels are masked instead of counted as negative
4. **Comprehensive Metrics**: Both NLG and classification metrics
5. **Cloud-Ready**: Full GCS integration for scalable training

### Comparison to Prior Work
| Method | Generation | Classification | Instruction | Multi-Modal Fusion |
|--------|-----------|----------------|-------------|-------------------|
| R2Gen | ✓ | ✗ | ✗ | Attention |
| LLaVA-Rad | ✓ | ✗ | ✓ | Projection |
| CheXinstruct | ✓ | ✗ | ✓ | Projection |
| **Ours** | **✓** | **✓** | **✓** | **Projection + Classification Head** |

## Future Work
1. Integrate RadGraph for structured entity extraction
2. Add contrastive learning for better image-text alignment
3. Implement retrieval-augmented generation
4. Multi-GPU distributed training
5. Model quantization for edge deployment

## References
1. CheXpert Plus Dataset: https://github.com/Stanford-AIMI/chexpert-plus
2. SigLIP: https://arxiv.org/abs/2303.15343
3. LoRA: https://arxiv.org/abs/2106.09685
4. LLaVA: https://arxiv.org/abs/2304.08485

## License
MIT License

## Contact
For questions or collaborations, please open an issue on GitHub.

---
**Last Updated**: November 30, 2025
