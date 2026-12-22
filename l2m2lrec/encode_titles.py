"""Extract Qwen3-VL title features in contiguous item-ID order."""

import argparse
import csv
import html
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from .prepare_data import DATASETS


def echo_tokens(ids, attention, pad_id):
    sequences = [row[mask.bool()] for row, mask in zip(ids, attention)]
    width = 2 * max(map(len, sequences))
    repeated = ids.new_full((len(ids), width), pad_id)
    mask = attention.new_zeros((len(ids), width))
    second_copy = mask.bool()
    for row, tokens in enumerate(sequences):
        n = len(tokens)
        repeated[row, : 2 * n] = tokens.repeat(2)
        mask[row, : 2 * n] = 1
        second_copy[row, n : 2 * n] = True
    return repeated, mask, second_copy


@torch.inference_mode()
def encode(catalog, output, model_ref, batch_size, device):
    from transformers import AutoTokenizer, Qwen3VLForConditionalGeneration

    with catalog.open(encoding="utf-8-sig", newline="") as stream:
        rows = sorted(csv.DictReader(stream), key=lambda row: int(row["itemID"]))
    if [int(row["itemID"]) for row in rows] != list(range(len(rows))) or not rows:
        raise ValueError("Expected a nonempty catalog with contiguous item IDs")
    titles = ["Product: " + " ".join(html.unescape(row["title"]).split()) for row in rows]
    tokenizer = AutoTokenizer.from_pretrained(model_ref)
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    model = (
        Qwen3VLForConditionalGeneration.from_pretrained(
            model_ref,
            dtype=dtype,
            attn_implementation="sdpa",
        )
        .to(device)
        .eval()
    )
    embeddings = np.empty((len(titles), model.config.text_config.hidden_size), dtype=np.float16)
    for start in range(0, len(titles), batch_size):
        batch = titles[start : start + batch_size]
        enc = tokenizer(batch, padding=True, truncation=True, max_length=160, return_tensors="pt")
        ids, mask, second = echo_tokens(enc["input_ids"], enc["attention_mask"], tokenizer.pad_token_id)
        hidden = model.model.language_model(
            input_ids=ids.to(device),
            attention_mask=mask.to(device),
            use_cache=False,
            return_dict=True,
        ).last_hidden_state.float()
        weights = second.to(device).unsqueeze(-1)
        pooled = (hidden * weights).sum(dim=1) / weights.sum(dim=1)
        embeddings[start : start + len(batch)] = F.normalize(pooled, dim=1).cpu().numpy()
        if (start + len(batch)) % 512 == 0 or start + len(batch) == len(titles):
            print(f"Encoded {start + len(batch)}/{len(titles)} titles", flush=True)
    np.save(output, embeddings)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=DATASETS, required=True)
    parser.add_argument("--data-root", type=Path, default=Path("data"))
    parser.add_argument("--model", default="Qwen/Qwen3-VL-4B-Instruct")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    directory = args.data_root / args.dataset
    encode(
        directory / "catalog.csv",
        directory / "title_features.npy",
        args.model,
        args.batch_size,
        torch.device(args.device),
    )


if __name__ == "__main__":
    main()
