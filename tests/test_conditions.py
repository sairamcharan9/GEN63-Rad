"""Conditions as decoder input, the errors put into them, and the measures. Tiny random model, made-up data."""
import json
import os

import numpy as np
import pytest
import torch

from conftest import LABELS, LLM_ID, VISION_ID, make_project, run_training

import condition_tests as ct
from conditions import (MODES, ConditionInput, ErrorRates, best_thresholds, cuts_for_share, flip, load_cross_fitted,
                        prompt_ids, save_cross_fitted, to_text)

NAMES = ["Edema", "Fracture", "Atelectasis", "No Finding"]


def some_rates():
    return ErrorRates(NAMES, [0.1, 0.4, 0.2, 0.3], [0.5, 0.2, 0.3, 0.1], [100, 20, 50, 400], [900, 980, 950, 600])


def test_rates_are_measured_per_finding_and_unsure_labels_do_not_count():
    labels = np.array([[1, 0], [1, 0], [0, 1], [np.nan, 0]])
    decisions = np.array([[1, 1], [0, 0], [0, 1], [1, 0]])
    rates = ErrorRates.measure(["a", "b"], labels, decisions)
    assert rates.positives.tolist() == [2, 1] and rates.negatives.tolist() == [1, 3]
    assert np.allclose(rates.fpr, [0.5 / 2, 1.5 / 4]) and np.allclose(rates.miss, [1.5 / 3, 0.5 / 2])


def test_uniform_errors_keep_the_expected_number_of_errors():
    matched, uniform = some_rates(), some_rates().uniform()
    use = slice(0, 3)  # "No Finding" is never listed
    for a, b in ((matched.fpr * matched.negatives, uniform.fpr * uniform.negatives),
                 (matched.miss * matched.positives, uniform.miss * uniform.positives)):
        assert np.isclose(a[use].sum(), b[use].sum())
    assert len(set(uniform.fpr[use])) == 1


def test_permuted_rates_are_the_same_pairs_on_other_findings():
    matched = some_rates()
    for seed in range(5):
        moved = matched.permuted(seed)
        pairs = lambda r: sorted(zip(r.fpr[:3], r.miss[:3]))
        assert pairs(moved) == pairs(matched)
        assert (moved.fpr[:3] != matched.fpr[:3]).all() and moved.fpr[3] == matched.fpr[3]


def test_flips_happen_at_the_asked_rates_and_never_for_unsure_labels():
    rates, rng = some_rates(), np.random.default_rng(0)
    absent, present = flip(np.zeros((20000, 4)), rates, rng), flip(np.ones((20000, 4)), rates, rng)
    assert np.allclose(absent.mean(0), rates.fpr, atol=0.015)
    assert np.allclose(1 - present.mean(0), rates.miss, atol=0.015)
    assert not flip(np.full((100, 4), np.nan), rates, rng).any()


def test_deserved_gain_is_the_log_odds_a_perfect_reader_would_learn():
    rates, rng = some_rates(), np.random.default_rng(1)
    y = (rng.random((400000, 4)) < 0.3).astype(float)
    listed = flip(y, rates, rng)
    odds = lambda p: np.log(p / (1 - p))
    learned = [odds(y[listed[:, c] == 1, c].mean()) - odds(y[listed[:, c] == 0, c].mean()) for c in range(4)]
    assert np.allclose(learned, rates.deserved_gain(), atol=0.08)


def test_each_mode_lists_what_it_says():
    labels, decisions = [1, 0, np.nan, 0], {"img": [0, 1, 0, 1]}
    make = lambda mode, **k: ConditionInput(mode, NAMES, some_rates(), decisions, **k)
    assert make("none").text("img", labels) is None
    assert make("true").text("img", labels) == "Conditions: Edema."
    assert make("predicted").text("img", labels) == "Conditions: Fracture."  # "No Finding" is not a condition
    assert to_text([0, 0, 0, 1], NAMES) == "Conditions: none."
    with pytest.raises(KeyError):
        make("predicted").text("other", labels)
    for mode in ("uniform", "matched", "permuted"):
        source = make(mode, dropout=0.3, seed=5)
        assert [source.text(str(i), labels) for i in range(50)] == [make(mode, dropout=0.3, seed=5).text(str(i), labels) for i in range(50)]
        withheld = np.mean([source.text(str(i), labels) is None for i in range(2000)])
        assert abs(withheld - 0.3) < 0.04
    with pytest.raises(ValueError):
        ConditionInput("matched", NAMES)
    with pytest.raises(ValueError):
        ConditionInput("matched", NAMES[::-1], some_rates())


def test_thresholds_take_the_best_f1_and_skip_rare_findings():
    y = np.array([[1, 1], [1, 0], [0, 0], [0, 0]], float)
    s = np.array([[.9, .1], [.6, .2], [.6, .3], [.1, .4]])
    cuts = best_thresholds(y, s, min_positive=2)
    assert cuts[0] == .6 and np.isinf(cuts[1])


def test_model_cuts_list_each_finding_as_often_as_the_cross_fitted_classifier():
    scores = np.random.default_rng(0).random((1000, 4)) * [1, .1, 1, 1] + [0, .8, 0, 0]  # the second layer scores high
    cuts = cuts_for_share(scores, [0.2, 0.3, 0, 1])
    assert np.allclose([(scores[:, c] >= cuts[c]).mean() for c in (0, 1, 3)], [0.2, 0.3, 1]) and cuts[2] is None


def test_measures_on_a_worked_example():
    truth = np.array([[0], [0], [0], [1], [1], [np.nan]])
    listed = np.array([[1], [1], [0], [1], [0], [1]])
    written, withheld = np.array([[1], [1], [0], [1], [0], [1]]), np.array([[1], [0], [0], [0], [0], [0]])
    got = ct.following(written, withheld, listed, truth)
    assert (got["wrong_listed"], got["wrong_written"], got["wrong_caused"], got["copied_also_without"]) == (2, 1, .5, .5)
    assert np.isclose(ct.overshoot(written, truth, listed), 1 - 1 / 3)
    assert ct.finding_f1(written, truth, ["Edema"], 1)["micro_f1"] == 0.4  # 1 hit, 3 written, 2 true
    assert np.isclose(ct.text_gain([.5], [.25], 10 ** 6)[0], np.log(3), atol=1e-4)
    mixed = ct.shuffled(np.arange(10)[:, None])
    assert sorted(mixed[:, 0]) == list(range(10)) and (mixed[:, 0] != np.arange(10)).all()
    assert ct.force(listed, 0, 0).sum() == 0 and listed.sum() == 4


def test_three_seeds_can_never_be_significant_and_six_can():
    assert ct.sign_flip_p([1, 1, 1]) == 0.25
    assert ct.sign_flip_p([1, 1, 1, 1, 1, 1]) == 2 / 64
    assert ct.sign_flip_p([1, -1, 1, -1]) == 1


def test_keyword_labels_read_negation():
    names = LABELS
    found = lambda text: [n for n, on in zip(names, ct.keyword_labels(text, names)) if on]
    assert found("There is no pneumothorax or pleural effusion. Lungs are clear.") == ["No Finding"]
    assert found("Moderate cardiomegaly. No edema. Small left pleural effusion.") == ["Cardiomegaly", "Pleural Effusion"]
    assert found("Heart size is normal. Healed rib fractures are present.") == ["Fracture"]


def condition_project(folder):
    """The made-up project of the other tests, plus cross-fitted decisions that list Edema on every image."""
    make_project(folder)
    rows = [json.loads(line) for line in open(folder / "chexbert_labels/report_fixed.json")]
    decisions = {r["path_to_image"]: [int(n == "Edema") for n in LABELS] for r in rows}
    rates = ErrorRates(LABELS, [0.3] * 14, [0.3] * 14, [5] * 14, [5] * 14)
    save_cross_fitted(folder / "fitted.json", LABELS, [0.5] * 14, rates, decisions, "made up")
    return folder


@pytest.fixture(scope="module")
def conditioned(tmp_path_factory):
    return run_training(condition_project(tmp_path_factory.mktemp("conditions")), "--conditions", "predicted",
                        "--condition_file", "fitted.json", "--condition_dropout", "0")


def test_baseline_is_the_default_and_gets_no_condition(trained):
    assert trained.model.condition_config is None and MODES[0] == "none"
    tokenizer = trained.model.tokenizer
    for batch in trained.batches:
        assert "Conditions" not in "".join(tokenizer.batch_decode(batch["input_ids"]))
        assert torch.equal(batch["labels"] != -100, batch["attention_mask"] == 1)
    assert not (trained.folder / "final_model/conditions.json").exists()
    with pytest.raises(ValueError):
        trained.model.write_report(torch.zeros(1, 3, 224, 224), listed=[[0] * 14])


def test_the_decoder_is_told_the_condition_but_not_scored_on_it(conditioned):
    tokenizer = conditioned.model.tokenizer
    length = prompt_ids(tokenizer, "x", "Conditions: Edema.")[1]
    batch = conditioned.batches[0]
    told = tokenizer.decode(batch["input_ids"][0, :length], skip_special_tokens=True).replace(" ", "")
    assert told.startswith("Conditions:Edema.")
    assert (batch["labels"][:, :length] == -100).all()
    assert (batch["labels"][:, length:] != -100).equal(batch["attention_mask"][:, length:] == 1)


def test_a_condition_changes_the_text_loss(conditioned):
    model, batch = conditioned.model, dict(conditioned.batches[0])
    length = prompt_ids(model.tokenizer, "x", "Conditions: Edema.")[1]
    other = batch["input_ids"].clone()
    other[:, length // 2] = 50
    with torch.no_grad():
        a = model(**batch).loss
        b = model(**{**batch, "input_ids": other}).loss
    assert a != b  # tiny for a random model; without a path from condition to text it would be exactly equal


@pytest.mark.parametrize("folder", ["final_model", "raw"])
def test_a_loaded_model_still_uses_its_conditions(conditioned, folder, monkeypatch):
    path = conditioned.folder / folder
    if folder == "raw":
        path = sorted((conditioned.folder / "results").glob("checkpoint-*"))[-1]
    model = type(conditioned.model).__mro__[1].from_checkpoint(str(path), LLM_ID, VISION_ID)
    assert model.condition_config == conditioned.model.condition_config
    pixels, seen = torch.randn(2, 3, 224, 224), []
    listed = model.predict_conditions(pixels)
    assert [LABELS[i] for i in listed[0].nonzero()[:, 0]] == ["Edema"]
    monkeypatch.setattr(model, "generate", lambda p, input_ids, **k: seen.append(model.tokenizer.decode(
        input_ids[0], skip_special_tokens=True).replace(" ", "")) or input_ids)
    model.write_report(pixels[:1])
    model.write_report(pixels[:1], listed=None)
    model.write_report(pixels[:1], listed=ct.force(listed[:1].numpy(), LABELS.index("Fracture"), 1).tolist())
    assert [s.split("Generate")[0].strip() for s in seen] == ["Conditions:Edema.", "", "Conditions:Edema,Fracture."]


def test_the_image_reaches_the_decoder(conditioned):
    """Stock BioGPT has no cross-attention and ignores image features silently. This model puts them into the input."""
    model, batch = conditioned.model, conditioned.batches[0]
    with torch.no_grad():
        right, swapped = (model(**{**batch, "class_labels": None, "pixel_values": p}).logits[:, -5:]
                          for p in (batch["pixel_values"], batch["pixel_values"].flip(0)))
    assert not torch.equal(right, swapped)


def test_reports_written_together_equal_reports_written_alone(conditioned):
    model, pixels = conditioned.model, torch.randn(4, 3, 224, 224)
    listed = np.zeros((4, 14), int)
    listed[1, 4] = listed[3, 11] = 1
    options = dict(listed=listed.tolist(), max_new_tokens=8, num_beams=1)
    alone = [model.write_report(pixels[i:i + 1], **{**options, "listed": listed[i:i + 1].tolist()})[0] for i in range(4)]
    assert model.write_report(pixels, **options) == alone
    drawn = model.write_report(pixels, listed=listed.tolist(), max_new_tokens=8, samples=3)
    assert [len(d) for d in drawn] == [3] * 4 and len(set(sum(drawn, []))) > 1


def test_measuring_runs_on_a_trained_model_and_refuses_the_baseline(conditioned, trained, monkeypatch):
    import sys
    import measure_conditions
    arguments = ["measure", "--condition_file", "fitted.json", "--samples", "2", "--max_new_tokens", "4"]
    monkeypatch.setattr(sys, "argv", arguments)
    monkeypatch.chdir(conditioned.folder)
    measure_conditions.main()
    result = json.loads((conditioned.folder / "measured/measures.json").read_text())
    assert result["images"] == 24 and set(result["following"]) == {"predicted", "injected", "shuffled", "true"}
    monkeypatch.chdir(trained.folder)
    with pytest.raises(SystemExit):
        measure_conditions.main()


def test_trust_per_finding_is_read_from_forced_conditions():
    import measure_conditions
    names, rates, n = NAMES, some_rates(), 4000
    truth = np.zeros((n, 4))
    truth[: n // 4, :3] = 1
    share = {k: np.full((n, 4), 0.2) for k in ("predicted", "withheld", "true", "injected", "shuffled", "blank", "swapped")}
    odds = 0.2 / 0.8
    for c in range(3):  # a decoder that trusts each finding exactly as much as it deserves
        p = odds * np.exp(rates.deserved_gain()[c])
        share[f"on:{names[c]}"], share[f"off:{names[c]}"] = np.full((n, 4), 0.2), np.full((n, 4), 0.2)
        share[f"on:{names[c]}"][:, c] = p / (1 + p)
    sources = {k: truth.astype(int) for k in ("predicted", "true", "injected", "shuffled")}
    out = measure_conditions.measures(share, sources, truth, names, [0, 1, 2], rates, np.arange(n), 5)
    assert np.isclose(out["slope"], 1, atol=0.01)
    assert out["trust"]["Edema"]["others_moved"] == 0


def test_a_part_that_would_not_be_trained_stops_the_run(conditioned):
    model = conditioned.model
    assert min(model.trainable_counts().values()) > 0
    model.classifier.requires_grad_(False)
    try:
        with pytest.raises(RuntimeError, match="classifier"):
            model.trainable_counts()
    finally:
        model.classifier.requires_grad_(True)


def test_conditions_without_a_file_are_refused(tmp_path):
    with pytest.raises(SystemExit):
        run_training(make_project(tmp_path), "--conditions", "matched")


def test_saved_decisions_come_back_unchanged(tmp_path):
    save_cross_fitted(tmp_path / "f.json", NAMES, [0.5, np.inf, 0.1, 0.2], some_rates(), {"a": [1, 0, 0, 1]}, "s")
    back = load_cross_fitted(tmp_path / "f.json")
    assert back["thresholds"] == [0.5, None, 0.1, 0.2] and back["decisions"] == {"a": [1, 0, 0, 1]}
    assert np.allclose(back["rates"].deserved_gain(), some_rates().deserved_gain())
