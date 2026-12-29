"""Run the baseline and the condition path once from training to measures, on a CPU, and print what comes out.

    python tests/smoke_conditions.py

SYNTHETIC: a tiny random language model, a tiny random encoder and noise images. It proves that the code runs. No
number it prints says anything about chest X-rays.
"""
import contextlib
import io
import json
import sys
import tempfile
from pathlib import Path

import conftest as c
import pytest
import torch
from test_conditions import condition_project


def main():
    with tempfile.TemporaryDirectory(prefix="gen63_smoke_", ignore_cleanup_errors=True) as folder:
        run(Path(folder))


def run(folder):
    paths = c._build_tiny_models(folder / "hub")
    from transformers import AutoImageProcessor, AutoModelForCausalLM, AutoTokenizer, SiglipVisionModel
    patch = pytest.MonkeyPatch()
    for cls in (AutoImageProcessor, AutoModelForCausalLM, AutoTokenizer, SiglipVisionModel):
        original = cls.from_pretrained
        patch.setattr(cls, "from_pretrained", lambda name, *a, _f=original, **k: _f(paths.get(str(name), name), *a, **k))
    import nltk
    import nltk.translate.meteor_score as meteor
    patch.setattr(nltk, "download", lambda *a, **k: True)
    patch.setattr(meteor, "meteor_score", lambda *a, **k: 0.0)
    print("SYNTHETIC smoke run: random tiny models, noise images. Not a result.\n")
    for mode in ("none", "matched"):
        project = condition_project(folder / mode)
        extra = [] if mode == "none" else ["--conditions", mode, "--condition_file", "fitted.json"]
        with contextlib.redirect_stdout(io.StringIO()):
            done = c.run_training(project, *extra)
        batch, tokenizer = done.batches[-1], done.model.tokenizer
        print(f"== --conditions {mode}")
        print("trained weights per part:", done.model.trainable_counts())
        print("loss per batch:", [round(x, 3) for x in done.losses])
        for row, labels in zip(batch["input_ids"], batch["labels"]):
            scored = tokenizer.decode(row[labels != -100], skip_special_tokens=True).replace(" ", "")
            print("decoder input:", repr(tokenizer.decode(row, skip_special_tokens=True).replace(" ", "")), "| scored:", repr(scored))
        with torch.no_grad():
            text = done.model.write_report(torch.zeros(1, 3, 224, 224), max_new_tokens=12, num_beams=1)[0]
        print("a report (random words):", repr(text))
        print("saved condition settings:", (project / "final_model/conditions.json").exists(), "\n")
    import measure_conditions
    patch.chdir(folder / "matched")
    patch.setattr(sys, "argv", ["measure", "--condition_file", "fitted.json", "--samples", "2", "--min_positive", "1",
                                "--max_new_tokens", "8"])
    with contextlib.redirect_stdout(io.StringIO()):
        measure_conditions.main()
    result = json.loads((folder / "matched/measured/measures.json").read_text())
    print("== measure_conditions.py on the matched model")
    print("inputs written:", len(json.loads((folder / "matched/measured/reports.jsonl").read_text().splitlines()[0])["reports"]),
          "for", result["images"], "images; measures:", ", ".join(result))
    patch.undo()


if __name__ == "__main__":
    main()
