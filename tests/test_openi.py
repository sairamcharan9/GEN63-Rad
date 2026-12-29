"""The Open-i preparation: labels from the human tags, and patients kept apart."""
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'openi'))
import prepare


def test_tags_become_labels():
    row = prepare.label_row('Cardiomegaly;Airspace Disease;Thickening',
                            'Cardiomegaly/mild;Airspace Disease/lung;Thickening/pleura/apex')
    positive = {k for k, v in row.items() if v == 1}
    assert positive == {'Cardiomegaly', 'Lung Opacity', 'Pleural Other'}
    assert row['Consolidation'] == row['Pneumonia'] == -1  # airspace disease leaves them open
    assert row['No Finding'] == 0
    assert prepare.label_row('normal', 'normal')['No Finding'] == 1
    assert prepare.label_row('No Indexing', 'No Indexing') is None


def test_label_names_are_the_ones_the_model_uses():
    from data import CheXpertPlusDataset
    import inspect
    source = inspect.getsource(CheXpertPlusDataset)
    assert len(prepare.POSITIVE) == 14
    assert all(f"'{name}'" in source for name in prepare.POSITIVE)


def test_a_patient_is_in_one_split_only():
    uids = list(range(100)) * 2
    split = prepare.split_patients(uids)
    counts = pd.Series(split).value_counts().to_dict()
    assert counts == {'train': 70, 'valid': 10, 'test': 20}
    assert split == prepare.split_patients(uids[::-1])
