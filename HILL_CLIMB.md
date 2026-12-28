# Hill climb: nine faults

The score is the number of tests in `tests/test_faults.py` that pass, one per fault.
Run it with `python -m pytest tests`. The tests use a tiny random model and made-up
images, so a pass proves that the code works and says nothing about model quality.

A change is kept only if the score rises and nothing that passed before fails.

**Starting score: 0 of 9.** Each test failed on the original code for the reason its fault describes.

| Round | Fault | Change | Before | After | Kept | Why |
|---|---|---|---|---|---|---|
