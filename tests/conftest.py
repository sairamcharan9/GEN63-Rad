"""Shared fixtures: a tiny random model and made-up images.

The tests run the project's real entry points (train.train(), the FastAPI app and
inference_test.run_evaluation()). Only from_pretrained() is redirected, so that the
two public model ids resolve to tiny random models built here. Nothing is downloaded
and no number produced here says anything about model quality.
"""
import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import numpy as np
import pandas as pd
import pytest
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]
os.chdir(ROOT)  # web_app.main mounts "web_app/static" relative to the working directory

LLM_ID = "microsoft/BioGPT-Large"
VISION_ID = "google/siglip-base-patch16-224"
LABELS = [
    'Enlarged Cardiomediastinum', 'Cardiomegaly', 'Lung Opacity', 'Lung Lesion', 'Edema',
    'Consolidation', 'Pneumonia', 'Atelectasis', 'Pneumothorax', 'Pleural Effusion',
    'Pleural Other', 'Fracture', 'Support Devices', 'No Finding',
]
LABEL_FILE = "chexbert_labels/report_fixed.json"


def _build_tiny_models(folder):
    from transformers import (BioGptConfig, BioGptForCausalLM, BioGptTokenizer,
                              SiglipImageProcessor, SiglipVisionConfig, SiglipVisionModel)
    torch.manual_seed(0)
    llm, vision = folder / "llm", folder / "vision"
    llm.mkdir(parents=True)
    chars = [chr(c) for c in range(33, 127)]
    vocab = ["<s>", "<pad>", "</s>", "<unk>"] + chars + [c + "</w>" for c in chars]
    (llm / "v.json").write_text(json.dumps({t: i for i, t in enumerate(vocab)}))
    (llm / "m.txt").write_text("")
    BioGptTokenizer(str(llm / "v.json"), str(llm / "m.txt")).save_pretrained(llm)
    BioGptForCausalLM(BioGptConfig(
        vocab_size=len(vocab), hidden_size=32, num_hidden_layers=2, num_attention_heads=4,
        intermediate_size=64, max_position_embeddings=700,
    )).save_pretrained(llm)
    SiglipVisionModel(SiglipVisionConfig(
        hidden_size=16, intermediate_size=32, num_hidden_layers=1, num_attention_heads=2,
        image_size=224, patch_size=56,
    )).save_pretrained(vision)
    # Same settings as google/siglip-base-patch16-224: bicubic, mean and std 0.5.
    SiglipImageProcessor(size={"height": 224, "width": 224}).save_pretrained(vision)
    return {LLM_ID: str(llm), VISION_ID: str(vision)}


@pytest.fixture(scope="session", autouse=True)
def tiny_models(tmp_path_factory):
    import nltk
    import nltk.translate.meteor_score as meteor
    from transformers import (AutoImageProcessor, AutoModelForCausalLM, AutoTokenizer,
                              SiglipVisionModel)
    paths = _build_tiny_models(tmp_path_factory.mktemp("hub"))
    patch = pytest.MonkeyPatch()
    for cls in (AutoImageProcessor, AutoModelForCausalLM, AutoTokenizer, SiglipVisionModel):
        original = cls.from_pretrained
        patch.setattr(cls, "from_pretrained",
                      lambda name, *a, _f=original, **k: _f(paths.get(str(name), name), *a, **k))
    # METEOR needs a WordNet download; it is not what these tests are about.
    patch.setattr(nltk, "download", lambda *a, **k: True)
    patch.setattr(meteor, "meteor_score", lambda *a, **k: 0.0)
    yield paths
    patch.undo()


def write_image(path, seed):
    path.parent.mkdir(parents=True, exist_ok=True)
    noise = np.random.default_rng(seed).integers(0, 256, (12, 10, 3), dtype=np.uint8)
    # Not square and not 224 px, so that resizing matters.
    Image.fromarray(noise).resize((260, 300), Image.BICUBIC).save(path)


def make_project(folder, n_train=8, n_valid=24):
    """Lay out images, report CSV and CheXbert label file the way the README describes."""
    rows, labels = [], []
    for split, count, first in (("train", n_train, 1), ("valid", n_valid, 1001)):
        for i in range(count):
            patient = f"patient{first + i:05d}"
            rel = f"{split}/{patient}/study1/view1_frontal.jpg"
            write_image(folder / "PNG_filtered" / rel.replace(".jpg", ".png"), first + i)
            rows.append({"path_to_image": rel, "deid_patient_id": patient, "split": split,
                         "frontal_lateral": "Frontal",
                         "section_findings": "Heart is large." if i % 2 else "Lungs are clear.",
                         "section_impression": "None."})
            label = {"path_to_image": rel, **{name: None for name in LABELS}}
            if split == "train":
                label["Cardiomegaly"] = 1.0 if i < 2 else 0.0   # 2 positive, 6 negative
                label["Edema"] = -1.0                           # always unsure
                label["Pneumonia"] = [1.0, -1.0, -1.0, 0.0][i] if i < 4 else None  # 1 pos, 5 neg
            else:
                # The only positives come after image 20.
                label["Cardiomegaly"] = 1.0 if i >= 21 else 0.0
                label["Atelectasis"] = 1.0 if i % 2 else 0.0
                label["Edema"] = -1.0 if i < 4 else float(i % 2)
                label["Fracture"] = 0.0                         # one class only
            labels.append(label)
    pd.DataFrame(rows).to_csv(folder / "df_chexpert_plus_240401.csv", index=False)
    write_labels(folder, labels)
    return folder


def write_labels(folder, labels):
    path = folder / LABEL_FILE
    path.parent.mkdir(exist_ok=True)
    path.write_text("\n".join(json.dumps(row) for row in labels))


def run_training(folder, *extra):
    """Run the real train.train() in `folder`; return the model and every batch it saw."""
    import train as train_module
    patch = pytest.MonkeyPatch()
    seen = SimpleNamespace(folder=folder, model=None, batches=[], losses=[], training=True)
    try:
        patch.chdir(folder)
        patch.setattr(sys, "argv", ["train.py", "--epochs", "1", "--batch_size", "2", *extra])
        original = train_module.RadiologyVLM

        class Recording(original):
            def __init__(self, *a, **k):
                super().__init__(*a, **k)
                seen.model = self

            def forward(self, *a, **k):
                if seen.training:
                    seen.batches.append({key: v.detach().clone() for key, v in k.items()
                                         if isinstance(v, torch.Tensor)})
                outputs = super().forward(*a, **k)
                if seen.training:
                    seen.losses.append(outputs.loss.item())
                return outputs

        patch.setattr(train_module, "RadiologyVLM", Recording)
        torch.manual_seed(1)
        train_module.train()
    finally:
        patch.undo()
    seen.training = False
    seen.model.eval()
    return seen


@pytest.fixture(scope="session")
def trained(tmp_path_factory):
    return run_training(make_project(tmp_path_factory.mktemp("project")))


@pytest.fixture
def web(monkeypatch):
    """The web app module with no model loaded and no route to the cloud."""
    import web_app.main as main
    for name in ("model", "tokenizer", "image_processor", "current_model_name"):
        monkeypatch.setattr(main, name, None)
    monkeypatch.setattr(main, "list_gcs_checkpoints", lambda: [])
    return main


def raw_checkpoint(trained):
    return sorted((trained.folder / "results").glob("checkpoint-*"))[-1]


def upload(client, path):
    with open(path, "rb") as f:
        response = client.post("/predict", files={"file": ("x.png", f, "image/png")})
    assert response.status_code == 200, response.text
    return {c["label"]: c["score"] for c in response.json()["classifications"]}


def true_scores(trained, path):
    """Scores of the model still in memory after training."""
    from transformers import AutoImageProcessor
    pixels = AutoImageProcessor.from_pretrained(VISION_ID)(
        images=Image.open(path).convert("RGB"), return_tensors="pt").pixel_values
    probs = torch.sigmoid(trained.model.predict_class(pixels))[0].tolist()
    return dict(zip(LABELS, probs))
