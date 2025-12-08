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
   - Loss: Binary Cross-Entropy with Logits

### Multi-Task Learning

The model simultaneously performs:
- **Report Generation**: Causal language modeling with cross-entropy loss
- **Disease Classification**: Multi-label classification with BCE loss
- **Contrastive Alignment**: InfoNCE loss for visual grounding
- **Combined Loss**: `0.7 * LM + 0.2 * Class + 0.1 * Contrastive`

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
- AUC-ROC (Macro)
- F1-Score (Macro)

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
1. **Filtering**: Only samples with both Findings and Impression
2. **Label Sanitization**: Replace uncertain labels (-1) with 0
3. **Split**: Official train/validation split from dataset
4. **Image Preprocessing**: Resize to 224×224, normalize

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
  - Target Modules: ["c_attn"] for GPT-2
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

### Inference
```python
from src.model import RadiologyVLM
from transformers import AutoTokenizer, AutoImageProcessor
from PIL import Image
import torch

# Load model
model = RadiologyVLM(model_id="microsoft/BioGPT-Large", vision_model_id="google/siglip-base-patch16-224")
model.load_state_dict(torch.load("path/to/checkpoint/pytorch_model.bin")) # If not using full save_pretrained
model.eval()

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

### Current Training Status (7,500 samples, SigLIP + BioGPT-Large)
- **Training Environment**: Google Colab T4 GPU
- **Loss Convergence**: 
  - Epoch 0.85: Loss ~29.31
  - Epoch 1.70: Loss ~6.75 (Rapid convergence observed)
- **Target Metrics**: 
  - BLEU-4 > 0.15
  - AUC > 0.80

### Baseline Metrics (Before Training)
| Metric | Value |
|--------|-------|
| BLEU-1 | 0.0299 |
| BLEU-4 | 0.0012 |
| ROUGE-L | 0.0751 |
| METEOR | 0.0256 |
| AUC (Macro) | 0.4907 |
| F1 (Macro) | 0.0373 |

*Note: These are baseline metrics from untrained model. Performance improves significantly after full training.*

### Expected Performance (After Full Training)
Based on similar architectures:
- **BLEU-4**: 0.15-0.25
- **ROUGE-L**: 0.30-0.40
- **AUC**: 0.75-0.85
- **F1**: 0.60-0.75

## Project Structure

```
AI-chexpert/
├── src/
│   ├── data.py              # Dataset implementation
│   ├── model.py             # RadiologyVLM architecture
│   └── train.py             # Training script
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
3. **Label Sanitization**: Robust handling of uncertain labels (-1 → 0)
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
