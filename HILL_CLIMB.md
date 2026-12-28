# Hill climb: nine faults

The score is the number of tests in `tests/test_faults.py` that pass, one per fault.
Run it with `python -m pytest tests`. The tests use a tiny random model and made-up
images, so a pass proves that the code works and says nothing about model quality.

A change is kept only if the score rises and nothing that passed before fails.

**Starting score: 0 of 9.** Each test failed on the original code for the reason its fault describes.

**Test corrected before round 5.** The recorder in `conftest.py` kept storing batches after training
had ended, so test 5 read calls that other tests had made. It now records only during training. No
assertion changed. Measured again on the original code: still 0 of 9, for the same reasons.

| Round | Fault | Change | Before | After | Kept | Why |
|---|---|---|---|---|---|---|
| 1 | 1. Score layer lost | `save_components()` writes `classifier.pt`; web app and `inference_test.py` share one loader that stops if a part is missing | 0 | 1 | yes | Both routes give exactly the trained scores |
| 2 | 2. Raw checkpoint ignored | The loader reads `pytorch_model.bin` with LoRA on, all keys required; the download cache no longer looks for `projector.pt` | 1 | 2 | yes | `/predict` gives the trained scores, and the text output is equal too |
| 3 | 3. Image-text attention lost | Save and load `cross_modal_attn.pt`; a hook in `generate()` applies the attention to every new word | 2 | 3 | yes | Word-by-word output equals the full pass, for greedy and beam search |
| 4 | 4. Images scaled differently | `data.py` uses the SigLIP processor by default, so no caller can forget it | 3 | 4 | yes | Training and web app get bit-equal pixels |
| 5 | 5. Padding in the text loss | Add an end token, set padding labels to -100, and leave padding out of the contrastive text average too | 4 | 5 | yes | Changing the padding no longer changes the loss |
| 6 | 7. Missing label file only warned | Raise an error before the CSV is read; also when a label column is missing | 5 | 6 | yes | The run stops before the model is built |
| 7 | 6. AUC from 20 images | New `src/metrics.py`: AUC and counts per label on the full validation set, undefined labels listed; saved to `val_metrics.jsonl`. `--limit` no longer shortens validation | 6 | 7 | yes | One single-class label no longer hides the AUC of the others |
| 8 | 8. Unsure labels, no class weights | Unsure and unmatched labels are masked; `pos_weight` = negatives / positives of the images trained on; blank stays negative | 7 | 8 | yes | Masked labels give zero gradient; weights equal the hand-worked 3 and 5 |
| 9 | 9. Training not tracked | A callback logs the validation AUC after every epoch and keeps the best one in `best_model/`; `final_model/` is that best epoch | 8 | 9 | yes | A two-epoch run writes both, and the kept model repeats its logged AUC |
