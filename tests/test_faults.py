"""One test per fault. The hill-climbing score is the number of these nine that pass."""
import json
import math

import pandas as pd
import pytest
import torch
import torch.nn.functional as F
from fastapi.testclient import TestClient

from conftest import (LABEL_FILE, LABELS, LLM_ID, make_project, raw_checkpoint,
                      run_training, true_scores, upload)

METRICS_LOG = "results/val_metrics.jsonl"


def valid_image(trained):
    return next((trained.folder / "PNG_filtered/valid").rglob("*.png"))


def make_chexlocalize(folder, count=3):
    """The layout inference_test.py and /evaluate read."""
    from conftest import write_image
    root = folder / "chexlocalize/chexlocalize/CheXpert"
    rows = []
    for i in range(count):
        rel = f"test/patient{i + 1:05d}/study1/view1_frontal.jpg"
        write_image(root / rel, 500 + i)
        rows.append({"Path": rel, **{name: float(i % 2) for name in LABELS}})
    pd.DataFrame(rows).to_csv(root / "test_labels.csv", index=False)
    return root


def run_inference_script(monkeypatch, folder):
    """Run inference_test.run_evaluation() and return (model, pixels, logits) of its first batch."""
    import inference_test
    calls = []
    original = inference_test.RadiologyVLM.predict_class

    def spy(self, pixels):
        logits = original(self, pixels)
        calls.append((self, pixels, logits))
        return logits

    loader = inference_test.DataLoader
    monkeypatch.setattr(inference_test.RadiologyVLM, "predict_class", spy)
    monkeypatch.setattr(inference_test, "DataLoader",
                        lambda *a, **k: loader(*a, **{**k, "num_workers": 0}))
    monkeypatch.chdir(folder)
    inference_test.run_evaluation()
    return calls[0]


def test_1_score_layer_is_saved_and_loaded(trained, web, monkeypatch):
    image = valid_image(trained)
    expected = true_scores(trained, image)
    monkeypatch.chdir(trained.folder)
    for _ in range(2):  # two separate loads
        web.model = None
        with TestClient(web.app) as client:  # startup loads ./final_model
            assert upload(client, image) == expected

    make_chexlocalize(trained.folder)
    _, pixels, logits = run_inference_script(monkeypatch, trained.folder)
    assert torch.equal(logits, trained.model.predict_class(pixels))

    score_layer = trained.folder / "final_model/classifier.pt"
    kept = score_layer.read_bytes()
    score_layer.unlink()
    try:
        web.model = None
        with pytest.raises(Exception, match="classifier"):
            web.load_model_from_path("final_model", "broken")
        with pytest.raises(Exception, match="classifier"):
            run_inference_script(monkeypatch, trained.folder)
    finally:
        score_layer.write_bytes(kept)


def test_2_web_app_loads_raw_training_checkpoint(trained, web, monkeypatch, tmp_path):
    checkpoint = raw_checkpoint(trained)
    assert (checkpoint / "pytorch_model.bin").exists()
    image = valid_image(trained)
    monkeypatch.chdir(tmp_path)  # no final_model here
    monkeypatch.setattr(web, "download_checkpoint_from_gcs", lambda name: str(checkpoint))
    with TestClient(web.app) as client:
        response = client.post(f"/load-model/{checkpoint.name}")
        assert response.status_code == 200, response.text
        assert upload(client, image) == true_scores(trained, image)

    # The text side (LoRA, bridge, attention) must match as well.
    batch = trained.batches[0]
    inputs = {k: batch[k] for k in ("pixel_values", "input_ids", "attention_mask")}
    with torch.no_grad():
        assert torch.equal(web.model(**inputs).logits, trained.model(**inputs).logits)


def test_3_attention_is_saved_and_used_for_every_new_word(trained, web, monkeypatch):
    monkeypatch.chdir(trained.folder)
    web.load_model_from_path("final_model", "final_model")
    for name, value in trained.model.cross_modal_attn.state_dict().items():
        assert torch.equal(web.model.cross_modal_attn.state_dict()[name], value), name

    # The random bridge hardly reacts to the image; amplify it so a wrong image would show.
    web.model.projector[2].weight.data *= 100

    prompt = web.tokenizer("Generate Findings:", return_tensors="pt").input_ids
    pixels = trained.batches[0]["pixel_values"]
    prompts = prompt.repeat(len(pixels), 1)
    plain = dict(max_new_tokens=6, min_new_tokens=6, no_repeat_ngram_size=0,
                 repetition_penalty=1.0, return_dict_in_generate=True)

    def full_pass(new_ids, rows):
        ids = torch.cat([prompts[rows], new_ids], dim=1)
        with torch.no_grad():
            logits = web.model(pixels[rows], ids, torch.ones_like(ids)).logits
        return logits[:, -new_ids.shape[1] - 1:-1]

    rows = torch.arange(len(pixels))
    greedy = web.model.generate(pixels, prompts, num_beams=1, output_logits=True, **plain)
    stepwise = torch.stack(greedy.logits, dim=1)
    torch.testing.assert_close(stepwise, full_pass(greedy.sequences, rows), atol=1e-4, rtol=1e-4)

    # Beam search must pair every beam with its own image.
    beams = web.model.generate(pixels, prompts, num_beams=3, num_return_sequences=3,
                               length_penalty=0.0, output_scores=True, **plain)
    rows = rows.repeat_interleave(3)
    logits = full_pass(beams.sequences, rows)
    picked = F.log_softmax(logits, -1).gather(2, beams.sequences[:, :, None]).sum((1, 2))
    torch.testing.assert_close(beams.sequences_scores, picked, atol=1e-3, rtol=1e-3)
    other_image = full_pass(beams.sequences, rows.flip(0))
    wrong = F.log_softmax(other_image, -1).gather(2, beams.sequences[:, :, None]).sum((1, 2))
    assert (wrong - picked).abs().min() > 0.01, "the check could not notice a wrong image"


def test_4_training_and_web_app_see_equal_pixels(web, monkeypatch, tmp_path):
    folder = make_project(tmp_path, n_train=2, n_valid=2)
    seen = run_training(folder)
    in_training = torch.cat([b["pixel_values"] for b in seen.batches])

    monkeypatch.chdir(folder)
    in_web_app = []
    with TestClient(web.app) as client:
        original = web.model.predict_class
        monkeypatch.setattr(web.model, "predict_class",
                            lambda pixels: in_web_app.append(pixels) or original(pixels))
        for path in (folder / "PNG_filtered/train").rglob("*.png"):
            upload(client, path)
    assert len(in_web_app) == len(in_training) == 2
    for pixels in in_web_app:
        assert any(torch.equal(pixels[0], other) for other in in_training)


def test_5_padding_is_not_scored_but_end_token_is(trained):
    from data import CheXpertPlusDataset
    from transformers import AutoTokenizer
    end = trained.model.tokenizer.eos_token_id
    for batch in trained.batches:
        for ids, mask, labels in zip(batch["input_ids"], batch["attention_mask"], batch["labels"]):
            length = int(mask.sum())
            assert (labels[mask == 0] == -100).all()
            assert ids[length - 1] == end and labels[length - 1] == end
            assert ids[length - 2] != end

    # What stands in the padding must not change any part of the loss.
    # Batches are cut to their longest report, so add padding by hand.
    batch = {k: v.clone() for k, v in trained.batches[0].items()}
    for key, value in (("input_ids", end), ("attention_mask", 0), ("labels", -100)):
        batch[key] = F.pad(batch[key], (0, 5), value=value)
    with torch.no_grad():
        before = trained.model(**batch).loss
        batch["input_ids"][batch["attention_mask"] == 0] = 7
        after = trained.model(**batch).loss
    torch.testing.assert_close(before, after)

    # A report that is cut off has no real end, so it must not be taught one.
    root = trained.folder
    args = dict(csv_path=root / "df_chexpert_plus_240401.csv", image_root=root / "PNG_filtered",
                tokenizer=AutoTokenizer.from_pretrained(LLM_ID), split="train",
                labels_path=root / LABEL_FILE)
    short = CheXpertPlusDataset(max_length=10, **args)[0]
    assert short["attention_mask"].all() and len(short["labels"]) == 10
    assert short["labels"][-1] != end


def test_6_full_validation_set_is_scored_per_label(trained):
    log = trained.folder / METRICS_LOG
    assert log.exists(), "no saved validation log"
    entry = json.loads(log.read_text().splitlines()[-1])
    assert entry["num_images"] == 24
    assert set(entry["per_label"]) == set(LABELS)

    cardiomegaly = entry["per_label"]["Cardiomegaly"]
    assert (cardiomegaly["positive"], cardiomegaly["negative"]) == (3, 21)
    fracture = entry["per_label"]["Fracture"]
    assert fracture["auc"] is None and (fracture["positive"], fracture["negative"]) == (0, 24)
    assert "Fracture" in entry["undefined_auc"] and "Cardiomegaly" not in entry["undefined_auc"]

    # Recompute one AUC by its definition: the share of positive/negative pairs in order.
    rows = [json.loads(line) for line in (trained.folder / LABEL_FILE).read_text().splitlines()]
    scores = {0.0: [], 1.0: []}
    for row in rows:
        if row["path_to_image"].startswith("valid"):
            path = trained.folder / "PNG_filtered" / row["path_to_image"].replace(".jpg", ".png")
            scores[row["Cardiomegaly"]].append(true_scores(trained, path)["Cardiomegaly"])
    pairs = [(p > n) + 0.5 * (p == n) for p in scores[1.0] for n in scores[0.0]]
    assert cardiomegaly["auc"] == pytest.approx(sum(pairs) / len(pairs), abs=0.02)

    defined = [v["auc"] for v in entry["per_label"].values() if v["auc"] is not None]
    assert defined and entry["macro_auc"] == pytest.approx(sum(defined) / len(defined), abs=1e-6)


def test_7_missing_label_file_stops_the_run(tmp_path, monkeypatch):
    import train as train_module
    folder = make_project(tmp_path, n_train=2, n_valid=2)
    (folder / LABEL_FILE).unlink()
    built = []
    monkeypatch.setattr(train_module, "RadiologyVLM",
                        lambda *a, **k: built.append(1) or pytest.fail("went on without labels"))
    with pytest.raises((FileNotFoundError, ValueError), match="report_fixed.json"):
        run_training_only(train_module, folder, monkeypatch)
    assert not built


def run_training_only(train_module, folder, monkeypatch):
    monkeypatch.chdir(folder)
    monkeypatch.setattr("sys.argv", ["train.py", "--batch_size", "2"])
    train_module.train()


def test_8_unsure_labels_are_masked_and_classes_weighted(trained):
    model = trained.model
    index = LABELS.index
    # Weights worked out by hand from the 8 training rows in conftest.make_project:
    #   Cardiomegaly 2 positive, 6 negative            -> 6 / 2 = 3
    #   Pneumonia    1 positive, 5 negative, 2 unsure  -> 5 / 1 = 5
    #   Edema        only unsure, Fracture no positive -> 1 (no weight can be derived)
    weights = getattr(model, "pos_weight", None)
    assert weights is not None, "no class weights"
    got = {name: weights[index(name)].item() for name in LABELS}
    assert got == {**{name: 1.0 for name in LABELS}, "Cardiomegaly": 3.0, "Pneumonia": 5.0}

    # Edema is unsure in every training row, so it must not pull on the score layer.
    batch = {k: v.clone() for k, v in trained.batches[0].items()}
    model.zero_grad()
    model(**batch).loss.backward()
    grad = model.classifier.weight.grad.abs().sum(dim=1)
    model.zero_grad()
    assert grad[index("Edema")] == 0
    assert grad[index("Cardiomegaly")] > 0 and grad[index("Fracture")] > 0

    # The class loss equals the formula written out term by term.
    targets = torch.full((2, 14), float("nan"))
    targets[0, index("Cardiomegaly")] = 1.0
    targets[1, index("Cardiomegaly")] = 0.0
    targets[1, index("Pneumonia")] = 1.0
    inputs = {k: batch[k] for k in ("pixel_values", "input_ids", "attention_mask")}
    with torch.no_grad():
        logits = model.predict_class(batch["pixel_values"]).tolist()
        loss = model(**inputs, class_labels=targets).loss.item() / model.class_loss_weight

    def log_sigmoid(x):
        return -math.log(1 + math.exp(-x))

    c, p = index("Cardiomegaly"), index("Pneumonia")
    by_hand = (-3 * log_sigmoid(logits[0][c]) - log_sigmoid(-logits[1][c])
               - 5 * log_sigmoid(logits[1][p])) / 3
    assert loss == pytest.approx(by_hand, rel=1e-4)


def test_9_auc_every_epoch_and_best_checkpoint(tmp_path, web, monkeypatch):
    folder = make_project(tmp_path)
    run_training(folder, "--epochs", "2")
    log = folder / METRICS_LOG
    assert log.exists(), "validation AUC is not tracked"
    entries = [json.loads(line) for line in log.read_text().splitlines()]
    assert [e["epoch"] for e in entries] == [1, 2]
    assert all(isinstance(e["macro_auc"], float) for e in entries)

    # The kept checkpoint scores the validation set exactly as the best epoch did.
    best = max(entries, key=lambda e: e["macro_auc"])
    assert (folder / "results/best_model/classifier.pt").exists()
    monkeypatch.chdir(folder)
    web.load_model_from_path("results/best_model", "best")
    from data import CheXpertPlusDataset
    from metrics import classification_report
    data = CheXpertPlusDataset("df_chexpert_plus_240401.csv", "PNG_filtered", web.tokenizer,
                               split="valid", labels_path=LABEL_FILE)
    items = [data[i] for i in range(len(data))]
    scores = torch.sigmoid(web.model.predict_class(torch.stack([i["pixel_values"] for i in items])))
    report = classification_report(torch.stack([i["class_labels"] for i in items]).numpy(),
                                   scores.numpy(), LABELS)
    assert report["macro_auc"] == pytest.approx(best["macro_auc"], abs=0.02)
    # final_model, which the web app opens by default, is that same best epoch.
    for name in ("classifier.pt", "projector.pt", "cross_modal_attn.pt"):
        a = torch.load(folder / "results/best_model" / name, weights_only=True)
        b = torch.load(folder / "final_model" / name, weights_only=True)
        assert all(torch.equal(a[k], b[k]) for k in a)

    # With the best epoch in the middle, neither the first nor the last may be kept.
    import train as train_module
    score, forced = train_module.score_dataset, iter([0.6, 0.9, 0.7])
    monkeypatch.setattr(train_module, "score_dataset",
                        lambda *a, **k: {**score(*a, **k), "macro_auc": next(forced)})
    run_training(folder, "--epochs", "3")
    epochs = sorted((folder / "results").glob("checkpoint-*"), key=lambda p: int(p.name[11:]))
    second, third = [torch.load(p / "pytorch_model.bin", weights_only=True)["classifier.weight"]
                     for p in epochs[-2:]]
    assert not torch.equal(second, third)
    for name in ("results/best_model", "final_model"):
        kept = torch.load(folder / name / "classifier.pt", weights_only=True)["weight"]
        assert torch.equal(kept, second), name
