# Automatic Speech Recognition with Wav2Vec 2.0

**Author: Jaewon Mun**

This repository contains code for fine-tuning `facebook/wav2vec2-base` on a 1-hour LibriSpeech dataset using CTC loss.

Two experiments were conducted:

* Learning rate comparison
* SpecAugment intensity comparison

## Results

### Learning Rate

| Learning Rate | test-clean WER | test-other WER |
| ------------- | -------------: | -------------: |
| `1e-4`        |         1.0001 |         1.0000 |
| `3e-5`        |         0.3664 |         0.4491 |
| `5e-5`        |     **0.2175** |     **0.3108** |

### SpecAugment

| `mask_time_prob` | test-clean WER | test-other WER |
| ---------------- | -------------: | -------------: |
| `0`              |         0.2338 |         0.3555 |
| `0.05`           |     **0.2090** |     **0.3038** |
| `0.1`            |         0.2144 |         0.3072 |

The best configuration was:

```text
learning_rate = 5e-5
mask_time_prob = 0.05
```

## Files

```text
wav2vec_finetuning.py
wav2vec_inference.py
evaluate_wer.py
sample_util.py
outputs/
```

## Run

```bash
python wav2vec_finetuning.py
python wav2vec_inference.py
python evaluate_wer.py
```
