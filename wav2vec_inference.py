# pylint: disable=import-error, no-member
from __future__ import (
    absolute_import,
    division,
    print_function,
    unicode_literals
)

__author__ = "Chanwoo Kim(chanwcom@gmail.com)"

# Standard imports
import os

# Third-party imports
import numpy as np
import torch
from transformers import pipeline

# Custom imports
import sample_util

sample_util = sample_util


# Dataset directory
db_top_dir = "/home/jaewon/Desktop/automatic_speech"

test_clean_top_dir = os.path.join(db_top_dir, "test-clean")
test_other_top_dir = os.path.join(db_top_dir, "test-other")


# TODO Complete the following parts:
test_clean_dataset = sample_util.make_dataset(test_clean_top_dir)
test_other_dataset = sample_util.make_dataset(test_other_top_dir)

# Change this path to the checkpoint that you want to evaluate.
model_path = (
    "/home/jaewon/Desktop/automatic_speech/"
    "output_specaug_0/checkpoint-2000"
)

# Use GPU 0 when CUDA is available. Otherwise, use CPU.
device = 0 if torch.cuda.is_available() else -1

transcriber = pipeline(
    task="automatic-speech-recognition",
    model=model_path,
    tokenizer=sample_util.processor.tokenizer,
    feature_extractor=sample_util.processor.feature_extractor,
    device=device
)
# End of TODO


def write_results(dataset, transcriber, output_file):
    """Run ASR inference and write reference/hypothesis pairs.

    Args:
        dataset: WebDataset yielding dictionaries containing
            'input_values' and 'labels'.
        transcriber: Hugging Face automatic speech recognition pipeline.
        output_file: Path of the output text file.
    """
    sampling_rate = sample_util.processor.feature_extractor.sampling_rate

    with open(output_file, "w", encoding="utf-8") as f:
        for data in dataset:
            ref = sample_util.processor.batch_decode(
                [data["labels"]],
                group_tokens=False
            )[0]

            hyp = transcriber(data["input_values"])["text"]

            f.write(f"REF: {ref}\n")
            f.write(f"HYP: {hyp}\n\n")


# Write test-clean results.
write_results(
    test_clean_dataset,
    transcriber,
    "test_clean_result_spec_0.txt"
)

# Write test-other results.
write_results(
    test_other_dataset,
    transcriber,
    "test_other_result_spec_0.txt"
)
