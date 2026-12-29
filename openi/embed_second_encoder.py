"""Mean features of the Open-i X-rays from a second frozen encoder, on a CPU.

    python openi/embed_second_encoder.py

The hypothesis compares condition errors of a classifier that shares the decoder's encoder (SigLIP) with
errors of one that does not. This makes the features of the second one, in the format of run_classifier.py.
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(os.path.dirname(HERE), 'openi_data')
os.environ.setdefault('HF_HOME', os.path.join(ROOT, 'hf'))

import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from transformers import AutoImageProcessor, AutoModel

SECOND_ENCODER = 'facebook/dinov2-base'


class Images(Dataset):
    def __init__(self, paths, processor):
        self.paths, self.processor = paths, processor

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        image = Image.open(os.path.join(ROOT, self.paths[i])).convert('RGB').resize((224, 224), Image.BICUBIC)
        return self.processor(images=image, do_resize=False, do_center_crop=False,
                              return_tensors='pt').pixel_values[0]


def main():
    torch.set_num_threads(int(os.environ.get('THREADS', 10)))
    processor = AutoImageProcessor.from_pretrained(SECOND_ENCODER, use_fast=False)
    encoder = AutoModel.from_pretrained(SECOND_ENCODER).eval()
    for split in ('test', 'valid', 'train'):
        target = os.path.join(ROOT, f'embeddings2_{split}.pt')
        paths = torch.load(os.path.join(ROOT, f'embeddings_{split}.pt'), weights_only=True)['paths']
        if os.path.exists(target) and torch.load(target, weights_only=True)['paths'] == paths:
            continue
        out = []
        with torch.inference_mode():
            for i, pixels in enumerate(DataLoader(Images(paths, processor), batch_size=32)):
                out.append(encoder(pixel_values=pixels).last_hidden_state[:, 1:].mean(dim=1))
                if i % 5 == 0:
                    print(split, i * 32, 'of', len(paths), flush=True)
        torch.save({'x': torch.cat(out).clone(), 'paths': paths, 'encoder': SECOND_ENCODER}, target)


if __name__ == '__main__':
    sys.exit(main())
