"""What a long GPU run needs: no wasted padding, a rate for the score layer, resuming, a time estimate."""
import json
import random
import shutil

import pytest
import torch
import torch.nn.functional as F

from conftest import make_project, run_training


def test_padding_is_cut_and_the_loss_stays_the_same(trained):
    end = trained.model.tokenizer.eos_token_id
    for batch in trained.batches:
        longest = int(batch["attention_mask"].sum(dim=1).max())
        assert batch["input_ids"].shape[1] == batch["labels"].shape[1] == longest < 512
        full = dict(batch)
        for key, value in (("input_ids", end), ("attention_mask", 0), ("labels", -100)):
            full[key] = F.pad(batch[key], (0, 512 - longest), value=value)
        with torch.no_grad():
            torch.testing.assert_close(trained.model(**batch).loss, trained.model(**full).loss)


@pytest.fixture
def trainers(monkeypatch):
    """Every trainer that train.train() makes."""
    import train as train_module
    made, original = [], train_module.RadiologyTrainer.__init__

    def init(self, *a, **k):
        original(self, *a, **k)
        made.append(self)
    monkeypatch.setattr(train_module.RadiologyTrainer, "__init__", init)
    return made


def test_score_layer_has_its_own_learning_rate(tmp_path, trainers):
    seen = run_training(make_project(tmp_path, n_train=2, n_valid=2),
                        "--learning_rate", "1e-4", "--classifier_learning_rate", "5e-3")
    text, score = trainers[0].optimizer.param_groups
    assert (text["initial_lr"], score["initial_lr"]) == (1e-4, 5e-3)
    assert (text["weight_decay"], score["weight_decay"]) == (0.0, 0.1)
    assert {id(p) for p in score["params"]} == {id(p) for p in seen.model.classifier.parameters()}
    trainable = [p for p in seen.model.parameters() if p.requires_grad]
    assert len(text["params"]) + len(score["params"]) == len(trainable)


def test_a_stopped_run_goes_on_as_if_nothing_happened(tmp_path, monkeypatch):
    import train as train_module
    options = ("--epochs", "3", "--text_eval_limit", "1", "--backup_dir", "backup", "--resume")

    def run(folder):
        random.seed(3)
        return run_training(folder, *options)

    for name in "ab":
        (tmp_path / name).mkdir()
    whole, stopped = (make_project(tmp_path / name, n_valid=24) for name in "ab")
    expected = run(whole)

    score, calls = train_module.score_dataset, []

    def lose_the_session(*a, **k):
        calls.append(1)
        if len(calls) == 3:
            raise KeyboardInterrupt
        return score(*a, **k)

    with monkeypatch.context() as m:
        m.setattr(train_module, "score_dataset", lose_the_session)
        with pytest.raises(KeyboardInterrupt):
            run(stopped)
    # A new session has the backup only, and its newest copy was cut off.
    shutil.rmtree(stopped / "results")
    backups = sorted((stopped / "backup").iterdir(), key=lambda p: int(p.name[7:]))
    assert len(backups) == 2 and not list((stopped / "backup").rglob("pytorch_model.bin"))
    (backups[-1] / "optimizer.pt").write_bytes(b"cut off")
    resumed = run(stopped)

    assert len(resumed.batches) == 2 * len(expected.batches) // 3  # epochs 2 and 3 only
    logs = [[json.loads(line) for line in (f / "results/val_metrics.jsonl").read_text().splitlines()]
            for f in (whole, stopped)]
    assert logs[0] == logs[1] and [e["epoch"] for e in logs[1]] == [1, 2, 3]
    for name in ("classifier.pt", "projector.pt", "cross_modal_attn.pt"):
        a, b = [torch.load(f / "final_model" / name, weights_only=True) for f in (whole, stopped)]
        for key in a:
            torch.testing.assert_close(a[key], b[key], msg=f"{name} {key}")
    assert (stopped / "results/best_model/classifier.pt").exists()

    with pytest.raises(ValueError, match="other settings"):
        run_training(stopped, *options, "--epochs", "4")


def test_timing_prints_an_estimate_and_saves_nothing(tmp_path, capsys):
    folder = make_project(tmp_path, n_valid=2)
    run_training(folder, "--epochs", "5", "--time_steps", "3")
    # 8 images, 2 per batch, 2 batches per update: 2 updates in each of 5 epochs
    assert "over 2 updates. 10 updates take about" in capsys.readouterr().out
    assert not (folder / "final_model").exists()
    assert not list(folder.glob("results/checkpoint-*"))
