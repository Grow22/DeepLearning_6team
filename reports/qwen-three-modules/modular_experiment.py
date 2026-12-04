"""Train and evaluate the three-module experiment on Colab Tesla T4."""

import argparse
from collections import Counter, defaultdict
import csv
import gc
import json
import logging
import math
from pathlib import Path
import sqlite3
import subprocess
import sys

from baseline import (
    atomic_write, cached_download, digest, evaluate, prepare, read_csv, write_json,
)

MODELS = {
    "image": ("yermandy/GenD_CLIP_L_14", "891ce014a0308386c4d7d25b3dcf436a22db5504"),
    "text": ("microsoft/deberta-v3-base", "8ccc9b6f36199bec6961081d44eb72fb3f7353f3"),
    "alignment": ("Salesforce/blip-itm-base-coco", "bed8ad38cb2d04a5a4bdf2d071b3c3c0a4aa724c"),
}
GEND_REVISION = "387a42266dd385fbe8f7626c5d3aa03eea3bfaab"
FIELDS = {"image": "is_ai", "text": "text_fake", "alignment": "is_mismatch"}
BATCH = {"image": 16, "text": 32, "alignment": 16}
ALIGNMENT_IMAGE_COLUMN = "image_path"
REUSABLE_SCORES = "reused_scores.sqlite"
SEED = 42
LOG = logging.getLogger("three_modules")


def write_rows(path, rows):
    def write(handle):
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    atomic_write(path, write)


def gpu():
    import torch

    if not torch.cuda.is_available() or "T4" not in torch.cuda.get_device_name(0):
        raise RuntimeError("Select a Colab T4 GPU runtime before executing the experiment.")
    assert torch.tensor([2], dtype=torch.float16, device="cuda").square().item() == 4
    return torch


def score_key(module, row):
    if module == "image":
        return row["normalized_path"]
    text = digest(row["text"].encode())
    return text if module == "text" else f"{row[ALIGNMENT_IMAGE_COLUMN]}:{text}"


def reference_rows(module, rows):
    if module == "alignment":
        return [row for row in rows if row["type"] in {"TT", "TT_x"}]
    field = "image_row" if module == "image" else "text_row"
    unique = {(row["split"], row[field]): row for row in rows}
    return list(unique.values())


def choose_threshold(labels_scores):
    """Maximize balanced accuracy, break ties by lower false positives."""
    buckets = defaultdict(Counter)
    for label, value in labels_scores:
        if label not in (0, 1) or not math.isfinite(value) or not 0 <= value <= 1:
            raise ValueError("Invalid calibration score or label")
        buckets[value][label] += 1
    positives = sum(b[1] for b in buckets.values())
    negatives = sum(b[0] for b in buckets.values())
    if not positives or not negatives:
        raise ValueError("Calibration requires both classes")
    # Compare integer numerators over the common denominator 2 P N.
    best = (positives * negatives, 0, -abs(1.000001 - 0.5))
    threshold = 1.000001
    tp = fp = 0
    for value, counts in sorted(buckets.items(), reverse=True):
        tp += counts[1]
        fp += counts[0]
        candidate = (tp * negatives + (negatives - fp) * positives, -fp, -abs(value - 0.5))
        if candidate > best:
            best, threshold = candidate, value
    return threshold


def database(path, fingerprint):
    conn = sqlite3.connect(path, timeout=30)
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA synchronous=FULL")
    with conn:
        conn.execute("CREATE TABLE IF NOT EXISTS metadata (key TEXT PRIMARY KEY, value TEXT NOT NULL)")
        conn.execute("""CREATE TABLE IF NOT EXISTS scores (
            module TEXT, stage TEXT, key TEXT, score REAL NOT NULL,
            PRIMARY KEY (module, stage, key))""")
        conn.execute("INSERT OR IGNORE INTO metadata VALUES ('fingerprint', ?)", (fingerprint,))
        if conn.execute("SELECT value FROM metadata WHERE key='fingerprint'").fetchone() != (fingerprint,):
            raise ValueError("Checkpoint does not match the experiment code or configuration")
    return conn


def get_scores(conn, module, stage):
    return dict(conn.execute("SELECT key, score FROM scores WHERE module=? AND stage=?", (module, stage)))


def reuse_image_text_scores(conn, path, samples, manifest_sha256):
    if not path.is_file():
        return None

    with sqlite3.connect(f"file:{path}?mode=ro&immutable=1", uri=True) as source:
        metadata = dict(source.execute("SELECT key, value FROM metadata"))
        if metadata["manifest_sha256"] != manifest_sha256:
            raise ValueError("The reused scores come from a different dataset manifest")
        records = source.execute("SELECT module, stage, key, score FROM scores").fetchall()

    expected = {
        (module, stage, score_key(module, row))
        for module in ("image", "text")
        for stage, rows in samples.items()
        for row in (reference_rows(module, rows) if stage == "validation" else rows)
    }
    if (len(records) != len(expected) or {tuple(row[:3]) for row in records} != expected
            or any(not math.isfinite(value) or not 0 <= value <= 1 for *_, value in records)):
        raise ValueError("The reused GenD and DeBERTa scores do not exactly cover this dataset")

    with conn:
        conn.executemany("INSERT OR IGNORE INTO scores VALUES (?, ?, ?, ?)", records)
    for module in ("image", "text"):
        for stage in samples:
            expected_values = {key: value for owner, split, key, value in records
                               if (owner, split) == (module, stage)}
            if get_scores(conn, module, stage) != expected_values:
                raise ValueError(f"Existing scores disagree with the reusable scores for {module}/{stage}")
    LOG.info("Reused %s GenD and DeBERTa scores from %s", len(records), metadata["fingerprint"])
    return {"modules": ["image", "text"], "source_fingerprint": metadata["fingerprint"],
            "score_count": len(records)}


def validate_alignment_paths(data, samples):
    for rows in samples.values():
        for row in rows:
            path = Path(row[ALIGNMENT_IMAGE_COLUMN])
            if (path.parent != Path("images") / row["split"] or path.stem != row["image_row"]
                    or not (data / path).is_file()):
                raise ValueError(f"Missing or incorrect original photo for {row['item_id']}")


def fill_scores(conn, module, stage, rows, predict=None):
    unique = {score_key(module, row): row for row in rows}
    scores = get_scores(conn, module, stage)
    if not scores.keys() <= unique.keys():
        raise ValueError(f"Checkpoint contains unknown keys for {module}/{stage}")
    pending = [(key, row) for key, row in unique.items() if key not in scores]
    for start in range(0, len(pending), BATCH[module]):
        batch = pending[start:start + BATCH[module]]
        values = predict([row for _, row in batch])
        if len(values) != len(batch) or any(not math.isfinite(v) or not 0 <= v <= 1 for v in values):
            raise ValueError(f"Invalid scores on {module}/{stage} batch {start}")
        records = [(module, stage, key, value) for (key, _), value in zip(batch, values, strict=True)]
        for offset in range(0, len(records), 10):
            with conn:
                conn.executemany("INSERT INTO scores VALUES (?, ?, ?, ?)", records[offset:offset + 10])
        scores.update((key, value) for (key, _), value in zip(batch, values, strict=True))
        if start % (BATCH[module] * 10) == 0 or len(scores) == len(unique):
            LOG.info("%s %s %s/%s unique scores", module, stage, len(scores), len(unique))
    return scores


def load_rgb(path):
    from PIL import Image

    with Image.open(path) as image:
        return image.convert("RGB")


def image_model(root, data, torch):
    from safetensors.torch import load_file
    from huggingface_hub import hf_hub_download

    repo = root / "GenD"
    if not (repo / ".git").exists():
        subprocess.run(["git", "clone", "-q", "https://github.com/yermandy/GenD.git", str(repo)],
                       check=True)
    subprocess.run(["git", "-C", str(repo), "checkout", "-q", "--detach", GEND_REVISION], check=True)
    sys.path.insert(0, str(repo))
    from src.hf.modeling_gend import GenD, GenDConfig

    model_id, revision = MODELS["image"]
    cfg = GenDConfig.from_pretrained(model_id, revision=revision)
    with torch.device("cpu"):
        model = GenD(cfg)
    model.load_state_dict(load_file(hf_hub_download(model_id, "model.safetensors", revision=revision),
                                    device="cpu"), strict=True)
    model = model.to("cuda", dtype=torch.float16).eval()

    @torch.inference_mode()
    def predict(rows):
        images = [model.feature_extractor.preprocess(load_rgb(data / row["normalized_path"])) for row in rows]
        inputs = torch.stack(images).to("cuda", dtype=torch.float16)
        return model(inputs).float().softmax(-1)[:, 1].tolist()

    return predict


def train_data(dataset):
    import pyarrow.parquet as pq

    snapshot = cached_download(dataset["id"], dataset["revision"], "dataset",
                               [f"data/{dataset['train_split']}-*.parquet"])
    captions, labels = [], []
    for path in sorted((snapshot / "data").glob(f"{dataset['train_split']}-*.parquet")):
        table = pq.read_table(path, columns=["text", "label"])
        captions.extend(table["text"].to_pylist())
        labels.extend(table["label"].to_pylist())
    if Counter(labels) != {0: 5000, 1: 5000} or not all(text.strip() for text in captions):
        raise ValueError("Unexpected upstream train split")
    return captions, labels


def complete_training_checkpoints(root):
    required = ("trainer_state.json", "adapter_model.safetensors", "adapter_config.json",
                "optimizer.pt", "scheduler.pt", "rng_state.pth")
    return sorted((path for path in root.glob("checkpoint-*")
                   if path.name.removeprefix("checkpoint-").isdigit() and
                   all((path / name).is_file() and (path / name).stat().st_size for name in required)),
                  key=lambda path: int(path.name.split("-")[-1]))


def text_model(root, dataset, torch):
    from peft import LoraConfig, PeftModel, TaskType, get_peft_model
    from transformers import (
        AutoModelForSequenceClassification, AutoTokenizer, DataCollatorWithPadding,
        Trainer, TrainingArguments, set_seed,
    )

    model_id, revision = MODELS["text"]
    train_root = root / "training"
    train_root.mkdir(exist_ok=True)
    adapter = train_root / "adapter"
    set_seed(SEED)
    tokenizer = AutoTokenizer.from_pretrained(model_id, revision=revision, use_fast=False)
    model = AutoModelForSequenceClassification.from_pretrained(model_id, revision=revision, num_labels=2)
    if adapter.is_dir():
        model = PeftModel.from_pretrained(model, adapter)
    else:
        captions, labels = train_data(dataset)
        encoded = tokenizer(captions, max_length=128, truncation=True)

        class Captions(torch.utils.data.Dataset):
            def __len__(self):
                return len(labels)

            def __getitem__(self, index):
                return {**{key: values[index] for key, values in encoded.items()}, "labels": labels[index]}

        model = get_peft_model(model, LoraConfig(
            task_type=TaskType.SEQ_CLS, r=8, lora_alpha=16, lora_dropout=0.05,
            target_modules=["query_proj", "value_proj"], modules_to_save=["pooler", "classifier"],
        ))
        args = TrainingArguments(
            output_dir=str(train_root), seed=SEED, data_seed=SEED, fp16=True,
            num_train_epochs=2, per_device_train_batch_size=16, learning_rate=2e-4,
            save_strategy="steps", save_steps=50, save_total_limit=3, logging_steps=25,
            report_to="none", dataloader_num_workers=0,
        )
        trainer = Trainer(model=model, args=args, train_dataset=Captions(),
                          data_collator=DataCollatorWithPadding(tokenizer))
        checkpoints = complete_training_checkpoints(train_root)
        latest = str(checkpoints[-1]) if checkpoints else None
        LOG.info("DeBERTa training resume point %s", latest or "initial weights")
        trainer.train(resume_from_checkpoint=latest)
        temporary = train_root / "adapter.tmp"
        model.save_pretrained(temporary)
        temporary.replace(adapter)
        del trainer

    # Trainer initializes and trains in FP32 with autocast. Keep inference in the same precision mode.
    model = model.to("cuda").eval()

    @torch.inference_mode()
    def predict(rows):
        inputs = tokenizer([row["text"] for row in rows], padding=True, truncation=True,
                           max_length=128, return_tensors="pt").to("cuda")
        with torch.autocast("cuda", dtype=torch.float16):
            logits = model(**inputs).logits
        return logits.float().softmax(-1)[:, 1].tolist()

    return predict


def alignment_model(data, torch):
    from transformers import AutoProcessor, BlipForImageTextRetrieval

    model_id, revision = MODELS["alignment"]
    processor = AutoProcessor.from_pretrained(model_id, revision=revision)
    model = BlipForImageTextRetrieval.from_pretrained(
        model_id, revision=revision, dtype=torch.float16,
    ).to("cuda").eval()

    @torch.inference_mode()
    def predict(rows):
        inputs = processor(
            images=[load_rgb(data / row[ALIGNMENT_IMAGE_COLUMN]) for row in rows],
            text=[row["text"] for row in rows], padding=True, truncation=True,
            max_length=128, return_tensors="pt",
        ).to("cuda")
        inputs["pixel_values"] = inputs["pixel_values"].half()
        logits = model(**inputs, use_itm_head=True).itm_score
        return logits.float().softmax(-1)[:, 0].tolist()

    return predict


def ground_truth(row, column):
    return "FALSE" if row[column] == "1" else "TRUE"


def evaluation_rows(rows, column, decisions):
    return [
        {"item_id": row["item_id"], "split": row["split"], "type": row["type"],
         "ground_truth": ground_truth(row, column) if column else row["label"],
         "prediction": "FALSE" if flag else "TRUE", "status": "ok", "inference_seconds": 0}
        for row, flag in zip(rows, decisions, strict=True)
    ]


def module_metrics(module, rows, scores, threshold):
    reference = reference_rows(module, rows)
    flags = [scores[score_key(module, row)] >= threshold for row in reference]
    return evaluate_cached(evaluation_rows(reference, FIELDS[module], flags))


def evaluate_cached(rows):
    result = evaluate(rows)
    groups = [result["overall"], result["always_false_baseline"],
              *result["by_category"].values(), *result["by_split"].values()]
    for group in groups:
        group.pop("average_inference_seconds")
    return result


def reference_baseline(rows, path):
    records = read_csv(path)
    saved = {row["item_id"]: row for row in records}
    if set(saved) != {row["item_id"] for row in rows} or len(records) != len(saved) or len(rows) != 6250:
        raise ValueError("The saved Qwen baseline does not cover the fixed test set")
    aligned = [saved[row["item_id"]] for row in rows]
    for item, prediction in zip(rows, aligned, strict=True):
        if (item["label"], item["type"], item["split"]) != (
                prediction["ground_truth"], prediction["type"], prediction["split"]):
            raise ValueError(f"Qwen baseline metadata mismatch for {item['item_id']}")
    return aligned


def evaluate_test(root, rows, scores, thresholds, baseline_rows):
    export = []
    for row, qwen in zip(rows, baseline_rows, strict=True):
        values = {module: scores[module][score_key(module, row)] for module in FIELDS}
        flagged = {module: values[module] >= thresholds[module] for module in FIELDS}
        export.append({
            **{key: row[key] for key in ("item_id", "split", "type", "image_row", "text_row", "is_ai",
                                        "text_fake", "is_mismatch")},
            "ground_truth": row["label"], "qwen_prediction": qwen["prediction"],
            "alignment_image_path": row[ALIGNMENT_IMAGE_COLUMN],
            **{f"{module}_score": values[module] for module in FIELDS},
            **{f"{module}_flag": int(flagged[module]) for module in FIELDS},
            "first_rejecting_module": next((module for module in FIELDS if flagged[module]), ""),
            "prediction": "FALSE" if any(flagged.values()) else "TRUE",
        })
    variants = {"Qwen FP16": evaluate(baseline_rows)}
    for name, included in (
        ("All modules", tuple(FIELDS)),
        *((f"Without {module}", tuple(key for key in FIELDS if key != module)) for module in FIELDS),
    ):
        flags = [any(row[f"{module}_flag"] for module in included) for row in export]
        variants[name] = evaluate_cached(evaluation_rows(rows, None, flags))
    write_rows(root / "predictions.csv", export)
    return {
        "variants": variants,
        "test_modules": {module: module_metrics(module, rows, scores[module], thresholds[module])
                         for module in FIELDS},
        "tt_first_rejection": dict(Counter(row["first_rejecting_module"] or "passed"
                                           for row in export if row["ground_truth"] == "TRUE")),
    }


def main():
    import fcntl
    from importlib.metadata import version

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("/content/qwen_modular_original"))
    parser.add_argument("--inputs", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--stage", choices=("validation", "test", "all"), default="all")
    args = parser.parse_args()
    root = args.root.resolve()
    root.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    with (root / "run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        torch = gpu()
        packages = {name: version(name) for name in ("transformers", "peft", "accelerate", "pyarrow")}
        environment = {"gpu": torch.cuda.get_device_name(), "torch": torch.__version__,
                       "cuda": torch.version.cuda, "python": list(sys.version_info[:3]), "packages": packages}
        config = json.loads((args.inputs / "config.json").read_bytes())
        input_files = (Path(__file__), args.inputs / "baseline.py", args.inputs / "config.json",
                       args.inputs / "baseline_predictions.csv", args.inputs / "modular_requirements.txt")
        reused_scores = args.inputs / REUSABLE_SCORES
        if reused_scores.is_file():
            input_files += (reused_scores,)
        fingerprint = digest(b"".join(path.read_bytes() for path in input_files) +
                             json.dumps(environment, sort_keys=True).encode())
        write_json(root / "environment.json", environment)
        conn = database(root / "checkpoint.sqlite", fingerprint)
        try:
            run(root, args, conn, config["dataset"], torch, fingerprint)
        finally:
            conn.close()


def run(root, args, conn, dataset, torch, fingerprint):
    data, samples = prepare(root, dataset)
    validate_alignment_paths(data, samples)
    reused_scores = reuse_image_text_scores(conn, args.inputs / REUSABLE_SCORES, samples,
                                            dataset["manifest_sha256"])
    baseline_rows = reference_baseline(samples["test"], args.inputs / "baseline_predictions.csv")
    factories = {"image": lambda: image_model(root, data, torch),
                 "text": lambda: text_model(root, dataset, torch),
                 "alignment": lambda: alignment_model(data, torch)}
    phases = ("validation", "test") if args.stage == "all" else (args.stage,)
    thresholds_path = root / "thresholds.json"

    for stage in phases:
        if stage == "test":
            calibration = json.loads(thresholds_path.read_text())
            if calibration["fingerprint"] != fingerprint:
                raise ValueError("Validation thresholds do not match this runtime")
            if (root / "metrics.json").is_file():
                LOG.info("All outputs already exist")
                return

        scores = {}
        for module, factory in factories.items():
            rows = samples[stage]
            if stage == "validation":
                rows = reference_rows(module, rows)
            expected = {score_key(module, row) for row in rows}
            saved = get_scores(conn, module, stage)
            if expected == saved.keys():
                scores[module] = saved
                continue
            LOG.info("Starting %s %s", module, stage)
            predict = factory()
            pending = [row for row in rows if score_key(module, row) not in saved]
            for limit in ((1, 10, 100) if stage == "validation" else ()):
                if len(saved) >= limit:
                    continue
                smoke = list({score_key(module, row): row for row in pending}.values())[:limit - len(saved)]
                if not smoke:
                    break
                subset = [row for row in rows if score_key(module, row) in saved] + smoke
                saved = fill_scores(conn, module, stage, subset, predict)
                LOG.info("%s %s smoke checkpoint %s", module, stage, len(saved))
                pending = [row for row in pending if score_key(module, row) not in saved]
            scores[module] = fill_scores(conn, module, stage, rows, predict)
            del predict
            gc.collect()
            torch.cuda.empty_cache()
        if stage == "validation":
            thresholds = {}
            for module, field in FIELDS.items():
                pairs = [(int(row[field]), scores[module][score_key(module, row)])
                         for row in reference_rows(module, samples["validation"])]
                thresholds[module] = choose_threshold(pairs)
            calibration = {
                "fingerprint": fingerprint, "selection": "balanced accuracy, then lower FPR",
                "alignment_image_column": ALIGNMENT_IMAGE_COLUMN,
                "reused_scores": reused_scores,
                "thresholds": thresholds,
                "validation_modules": {
                    module: module_metrics(module, samples["validation"], scores[module], thresholds[module])
                    for module in FIELDS
                },
            }
            write_json(thresholds_path, calibration)
            LOG.info("Validation complete. Thresholds frozen: %s", thresholds)
        else:
            metrics = evaluate_test(root, samples["test"], scores, calibration["thresholds"], baseline_rows)
            write_json(root / "metrics.json", {**metrics, "calibration": calibration, "models": MODELS,
                                               "gend_code_revision": GEND_REVISION})
            LOG.info("Test complete on %s fixed items", len(samples["test"]))


if __name__ == "__main__":
    main()
