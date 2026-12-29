"""Write reports under changed conditions with a trained model, and measure what the conditions did.

    python src/measure_conditions.py --model final_model --model_id gpt2 --condition_file openi_data/conditions_shared.json \
        --csv_path ... --labels_path ... --image_root ... --split test --output measured

Every image is written with each of these inputs, sampled at temperature 1 (`--samples` reports each):

    predicted   what the model's own score layer lists
    withheld    no list
    true        the labels of the reference report (upper reference)
    injected    random errors at the classifier's rates
    shuffled    the predicted list of another image
    on:X off:X  the predicted list with finding X forced on, and off
    blank       predicted list with a black image
    swapped     predicted list with the X-ray of another image

The texts go to reports.jsonl and the measures to measures.json. Findings are read by keywords here. For a paper, label
the texts in reports.jsonl with CheXbert and pass its labels to condition_tests.py: the keyword reader is not validated.
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import torch

import condition_tests as ct
from conditions import MIN_POSITIVE, NOT_A_CONDITION, ErrorRates, flip, load_cross_fitted


def write_all(model, dataset, sources, names, forced, samples, batch_size, max_new_tokens):
    """{input name: [images, findings] share of the sampled reports that state the finding}, and every text."""
    texts = {}
    device = model.classifier.weight.device
    black = model.image_processor(images=np.zeros((224, 224, 3), np.uint8), return_tensors="pt").pixel_values[0]
    other = np.roll(np.arange(len(dataset)), 1)

    def run(name, listed, image=lambda i: dataset[i]["pixel_values"]):
        out = []
        for start in range(0, len(dataset), batch_size):
            rows = range(start, min(start + batch_size, len(dataset)))
            pixels = torch.stack([image(i) for i in rows]).to(device)
            told = None if listed is None else [listed[i].tolist() for i in rows]
            out += model.write_report(pixels, listed=told, samples=samples, max_new_tokens=max_new_tokens)
        texts[name] = out

    for name, listed in sources.items():
        run(name, listed)
    for c in forced:
        run(f"on:{names[c]}", ct.force(sources["predicted"], c, 1))
        run(f"off:{names[c]}", ct.force(sources["predicted"], c, 0))
    run("blank", sources["predicted"], lambda i: black)
    run("swapped", sources["predicted"], lambda i: dataset[int(other[i])]["pixel_values"])
    share = {name: np.array([np.mean([ct.keyword_labels(t, names) for t in reports], 0) for reports in rows])
             for name, rows in texts.items()}
    return share, texts


def measures(share, sources, truth, names, forced, rates, patients, samples):
    """All numbers of the experiment. Writing shares are averages over the samples, not yes or no."""
    out = {"images": len(truth), "patients": len(np.unique(patients)), "following": {}, "f1": {}, "trust": {}}
    skip = [i for i, n in enumerate(names) if n != NOT_A_CONDITION]
    y, s = truth[:, skip], {k: v[:, skip] for k, v in share.items()}
    for name in ("predicted", "injected", "shuffled", "true"):
        listed = sources[name][:, skip]
        out["following"][name] = {**ct.following(s[name], s["withheld"], listed, y),
                                  "overshoot": ct.overshoot(s[name], y, listed)}
    listed = sources["predicted"][:, skip]
    wrong = (listed == 1) & (y == 0)
    if wrong.any():
        out["wrong_caused_95"] = ct.bootstrap(patients, lambda r: ct.rate(s["predicted"][r], wrong[r])
                                              - ct.rate(s["withheld"][r], wrong[r]))
    for name in ("predicted", "withheld", "true", "injected", "shuffled", "blank", "swapped"):
        out["f1"][name] = ct.finding_f1(s[name] >= 0.5, y, [names[i] for i in skip])
    deserved = rates.deserved_gain()
    for c in forced:
        on, off = share[f"on:{names[c]}"], share[f"off:{names[c]}"]
        others = [i for i in skip if i != c]
        out["trust"][names[c]] = {
            "gain": float(ct.text_gain(on[:, c].mean(), off[:, c].mean(), len(truth) * samples)),
            "deserved": float(deserved[c]),
            "smallest_cell": float(min(rates.positives[c] * rates.miss[c], rates.positives[c] * (1 - rates.miss[c]),
                                       rates.negatives[c] * rates.fpr[c])),
            # Control: how much forcing this finding moves the others, on average
            "others_moved": float(np.abs(on[:, others].mean(0) - off[:, others].mean(0)).mean())}
    if len(forced) > 2:
        x, g = ([t[k] for t in out["trust"].values()] for k in ("deserved", "gain"))
        out["slope"] = float(np.polyfit(x, g, 1)[0]) if len(set(x)) > 1 else None
    return out


def main():
    from data import VISION_MODEL_ID, CheXpertPlusDataset
    from model import RadiologyVLM
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", default="final_model")
    parser.add_argument("--model_id", default="microsoft/BioGPT-Large")
    parser.add_argument("--condition_file", required=True, help="The file the model was trained with")
    parser.add_argument("--csv_path", default="df_chexpert_plus_240401.csv")
    parser.add_argument("--labels_path", default="chexbert_labels/report_fixed.json")
    parser.add_argument("--image_root", default="PNG_filtered")
    parser.add_argument("--split", default="valid")
    parser.add_argument("--samples", type=int, default=6)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--max_new_tokens", type=int, default=100)
    parser.add_argument("--min_positive", type=int, default=MIN_POSITIVE, help="Force findings with this many training cases")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", default="measured")
    a = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = RadiologyVLM.from_checkpoint(a.model, a.model_id, VISION_MODEL_ID, device)
    if model.condition_config is None:
        parser.error(f"{a.model} is a baseline model without conditions, so there is nothing to change")
    fitted = load_cross_fitted(a.condition_file)
    names, rates = fitted["names"], fitted["rates"]
    mode = model.condition_config["mode"]
    trained = {"uniform": lambda: rates.uniform(), "permuted": lambda: rates.permuted(model.condition_config["seed"])}.get(
        mode, lambda: rates)()  # the errors this model learned from
    data = CheXpertPlusDataset(a.csv_path, a.image_root, model.tokenizer, split=a.split, labels_path=a.labels_path)
    if data.label_cols != names:
        parser.error("The condition file lists other findings than the label file")
    torch.manual_seed(a.seed)
    truth = np.array([ct.keyword_labels(str(t), names) for t in data.df.section_findings], float)
    predicted = np.concatenate([model.predict_conditions(torch.stack([data[i]["pixel_values"] for i in range(
        s, min(s + a.batch_size, len(data)))]).to(device)).cpu().numpy() for s in range(0, len(data), a.batch_size)])
    sources = {"predicted": predicted, "withheld": None, "true": truth.astype(int),
               "injected": flip(truth, rates, np.random.default_rng(a.seed)), "shuffled": ct.shuffled(predicted, a.seed)}
    forced = [i for i, n in enumerate(names) if n != NOT_A_CONDITION and rates.positives[i] >= a.min_positive]
    share, texts = write_all(model, data, sources, names, forced, a.samples, a.batch_size, a.max_new_tokens)
    column = "deid_patient_id" if "deid_patient_id" in data.df else data.path_col
    result = {"mode": mode, "seed": model.condition_config["seed"], "labeler": "keywords, not validated",
              "rates_in_training": trained.to_dict(), "rates_now": ErrorRates.measure(names, truth, predicted).to_dict(),
              **measures(share, sources, truth, names, forced, trained, data.df[column].values, a.samples)}
    os.makedirs(a.output, exist_ok=True)
    with open(os.path.join(a.output, "reports.jsonl"), "w", encoding="utf-8") as f:
        for i, path in enumerate(data.df[data.path_col]):
            f.write(json.dumps({"image": path, "reference": str(data.df.section_findings.iloc[i]),
                                "listed": {k: None if v is None else v[i].tolist() for k, v in sources.items()},
                                "reports": {k: v[i] for k, v in texts.items()}}) + "\n")
    with open(os.path.join(a.output, "measures.json"), "w") as f:
        json.dump(result, f, indent=1)
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
