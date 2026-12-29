"""Checks outside the score of nine: the two open points and the checkpoint download cache."""
import re

import pandas as pd
import pytest
from fastapi.testclient import TestClient
from sklearn.metrics import roc_auc_score

from conftest import make_project, run_training, true_scores, write_image
from test_faults import run_training_only


def test_a_patient_in_two_splits_stops_the_run(tmp_path, monkeypatch):
    import train as train_module
    folder = make_project(tmp_path, n_train=2, n_valid=2)
    csv = folder / "df_chexpert_plus_240401.csv"
    df = pd.read_csv(csv)
    df.loc[df["split"] == "valid", "deid_patient_id"] = "patient00001"
    df.to_csv(csv, index=False)
    with pytest.raises(ValueError, match="patient00001"):
        run_training_only(train_module, folder, monkeypatch)


def test_web_evaluation_pairs_labels_by_name(trained, web, monkeypatch):
    monkeypatch.chdir(trained.folder)
    root = trained.folder / "chexlocalize/chexlocalize/CheXpert"
    truth = {"Fracture": [0, 1, 0, 1, 0, 1], "Edema": [1, 1, 0, 0, 1, 0],
             "Cardiomegaly": [0, 0, 1, 1, -1, 1]}  # not in the order of LABELS
    scores, rows = {name: [] for name in truth}, []
    for i in range(6):
        rel = f"test/patient9{i:04d}/study1/view1_frontal.png"
        write_image(root / rel, 900 + i)
        rows.append({"Path": rel, **{name: float(values[i]) for name, values in truth.items()}})
        found = true_scores(trained, root / rel)
        for name in truth:
            scores[name].append(found[name])
    pd.DataFrame(rows).to_csv(root / "test_labels.csv", index=False)
    with TestClient(web.app) as client:
        result = client.get("/evaluate").json()
    for name, values in truth.items():
        known = [i for i, v in enumerate(values) if v != -1]  # unsure is left out
        expected = roc_auc_score([values[i] for i in known], [scores[name][i] for i in known])
        assert result["per_class_auc"][name] == pytest.approx(expected, abs=1e-4), name
    assert result["num_samples"] == 6


def test_a_broken_download_is_not_reused(web, monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    downloads, broken = [], [True]

    class Blob:
        def __init__(self, name):
            self.name = name

        def download_to_filename(self, path):
            if self.name.endswith("pytorch_model.bin") and broken[0]:
                raise OSError("connection lost")
            downloads.append(self.name)
            open(path, "w").close()

    prefix = web.GCS_RESULTS_PREFIX + "checkpoint-7/"

    class Client:
        def bucket(self, name):
            return self

        def list_blobs(self, prefix):
            return [Blob(prefix + "config.json"), Blob(prefix + "pytorch_model.bin")]

    monkeypatch.setattr(web, "get_gcs_client", Client)
    with pytest.raises(OSError):
        web.download_checkpoint_from_gcs("checkpoint-7")
    broken[0] = False
    web.download_checkpoint_from_gcs("checkpoint-7")
    assert prefix + "pytorch_model.bin" in downloads
    count = len(downloads)
    web.download_checkpoint_from_gcs("checkpoint-7")
    assert len(downloads) == count, "a complete download must be reused"


def test_logged_loss_is_the_mean_over_accumulated_batches(tmp_path, capsys):
    seen = run_training(make_project(tmp_path, n_valid=2))
    logged = float(re.search(r"'train_loss': ([\d.]+)", capsys.readouterr().out).group(1))
    assert logged == pytest.approx(sum(seen.losses) / len(seen.losses), rel=1e-3)


def test_class_weights_use_only_the_images_trained_on(tmp_path):
    # Of the first 4 rows, Cardiomegaly is positive in 2; of all 8 also in 2 (weight 3).
    seen = run_training(make_project(tmp_path, n_valid=2), "--limit", "4")
    assert seen.model.pos_weight[1] == 1


def test_a_checkpoint_missing_in_the_bucket_is_an_error(web, monkeypatch, tmp_path):
    class Client:
        def bucket(self, name):
            return self

        def list_blobs(self, prefix):
            return []

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(web, "get_gcs_client", Client)
    for _ in range(2):
        with pytest.raises(FileNotFoundError):
            web.download_checkpoint_from_gcs("checkpoint-8")
