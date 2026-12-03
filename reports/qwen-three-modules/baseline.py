"""Run the frozen zero-shot Qwen3-VL baseline on the existing Colab GPU."""

import argparse
from collections import Counter, defaultdict
from copy import deepcopy
import csv
from datetime import datetime, timezone
import hashlib
import io
from importlib.metadata import version
import json
import logging
import os
from pathlib import Path
import platform
import random
import sqlite3
import subprocess
import sys
import time
import unicodedata

LABELS = ("TRUE", "FALSE", "INVALID")
CATEGORIES = ("TT", "TT_x", "TF", "FT", "FF")
FIELDS = (
    "item_id", "split", "type", "image_row", "text_row", "is_ai", "text_fake",
    "is_mismatch", "ground_truth", "prediction", "raw_output", "status", "error",
    "inference_seconds", "batch_size",
)
LOG = logging.getLogger("baseline")


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def digest(data):
    return hashlib.sha256(data).hexdigest()


def atomic_write(path, write):
    temp = path.with_suffix(path.suffix + ".tmp")
    with temp.open("w", encoding="utf-8", newline="") as handle:
        write(handle)
        handle.flush()
        os.fsync(handle.fileno())
    temp.replace(path)


def write_json(path, value):
    atomic_write(path, lambda handle: json.dump(value, handle, indent=2, ensure_ascii=False))


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def write_csv(path, rows):
    def write(handle):
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    atomic_write(path, write)


def cached_download(repo, revision, repo_type=None, patterns=None):
    from huggingface_hub import snapshot_download

    options = dict(revision=revision, repo_type=repo_type, allow_patterns=patterns, max_workers=4)
    for attempt in range(3):
        try:
            return Path(snapshot_download(repo, **options))
        except Exception:
            if attempt == 2:
                raise
            LOG.exception("Download attempt %d failed", attempt + 1)
            time.sleep(5 * (attempt + 1))


def prepare(root, dataset):
    repo = root / "source"
    if not (repo / ".git").exists():
        subprocess.run(["git", "clone", "-q", dataset["repository"], str(repo)], check=True)
    revision = subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD"], text=True).strip()
    if revision != dataset["commit"]:
        subprocess.run(["git", "-C", str(repo), "checkout", "--detach", dataset["commit"]], check=True)

    table_root = repo / "data_preparation" / "ai_photos"
    manifest = table_root / "unified_pairs.csv"
    if digest(manifest.read_bytes()) != dataset["manifest_sha256"]:
        raise ValueError("Fixed pair manifest SHA-256 mismatch")
    meta = json.loads((table_root / "unified_pairs.meta.json").read_text())
    if (meta["dataset"], meta["revision"]) != (dataset["id"], dataset["revision"]):
        raise ValueError("Pair metadata disagrees with the configured dataset revision")

    data = root / "data"
    if not (root / "data.ready").exists():
        command = [
            sys.executable, "-u", str(table_root / "prepare_ai_photos.py"), "--normalize",
            "--splits", dataset["validation_split"], *dataset["test_splits"], "--out", str(data),
        ]
        with (root / "prepare.log").open("a", encoding="utf-8") as output:
            subprocess.run(command, stdout=output, stderr=subprocess.STDOUT, check=True)
        (root / "data.ready").touch()

    pairs = {row["item_id"]: row for row in read_csv(manifest)}
    samples = {}
    for group, filename in (("validation", "unified_val.csv"), ("test", "unified_test.csv")):
        rows = read_csv(data / filename)
        categories = Counter(row["type"] for row in rows)
        if dict(categories) != meta["counts"][group] or len({row["item_id"] for row in rows}) != len(rows):
            raise ValueError(f"{group}: invalid sample count or duplicate ID")
        for row in rows:
            pair = pairs[row["item_id"]]
            for field in ("split", "type", "label", "is_ai", "text_fake", "is_mismatch"):
                if row[field] != pair[field]:
                    raise ValueError(f"{row['item_id']}: manifest mismatch for {field}")
            if row["label"] != ("TRUE" if row["type"] == "TT" else "FALSE"):
                raise ValueError(f"{row['item_id']}: inconsistent category label")
            row.update(image_row=pair["image_row"], text_row=pair["text_row"])
            expected_image = f"normalized/{pair['split']}/{pair['image_row']}.jpg"
            if row[dataset["image_column"]] != expected_image or not (data / expected_image).is_file():
                raise ValueError(f"{row['item_id']}: missing or incorrect normalized image")
            if not row[dataset["text_column"]].strip():
                raise ValueError(f"{row['item_id']}: empty text")
        samples[group] = rows

    if {row["split"] for row in samples["test"]} != set(dataset["test_splits"]) or {
        row["split"] for row in samples["validation"]
    } != {dataset["validation_split"]}:
        raise ValueError("Unexpected split membership")
    if {row["item_id"] for row in samples["validation"]} & {row["item_id"] for row in samples["test"]}:
        raise ValueError("Validation and test share item IDs")
    if sum(map(len, samples.values())) != len(pairs):
        raise ValueError("Prepared IDs do not cover the fixed pair manifest")
    return data, samples


def text_digest(value):
    normalized = " ".join(unicodedata.normalize("NFKC", value).casefold().split())
    return digest(normalized.encode("utf-8"))


def audit_dataset(root, data, samples, dataset, seed):
    from PIL import Image
    import pyarrow.parquet as pq

    hashes = {}
    raw_hashes = {}
    for group, rows in samples.items():
        image_hashes = {
            path: digest((data / path).read_bytes())
            for path in {row["normalized_path"] for row in rows}
        }
        raw_hashes[group] = {
            digest((data / path).read_bytes()) for path in {row["image_path"] for row in rows}
        }
        hashes[group] = {
            row["item_id"]: (image_hashes[row["normalized_path"]], text_digest(row["text"]))
            for row in rows
        }
    test_images, test_texts = map(set, zip(*hashes["test"].values()))
    val_images, val_texts = map(set, zip(*hashes["validation"].values()))
    train_snapshot = cached_download(
        dataset["id"], dataset["revision"], "dataset", [f"data/{dataset['train_split']}-*.parquet"]
    )
    train_texts, train_raw_images, train_model_images = set(), set(), set()
    source_counts = Counter()
    for path in sorted((train_snapshot / "data").glob(f"{dataset['train_split']}-*.parquet")):
        parquet = pq.ParquetFile(path)
        for batch in parquet.iter_batches(columns=["text", "label", "image"], batch_size=128):
            train_texts.update(text_digest(text) for text in batch.column("text").to_pylist())
            source_counts.update(batch.column("label").to_pylist())
            for raw in batch.column("image").field("bytes").to_pylist():
                train_raw_images.add(digest(raw))
                with Image.open(io.BytesIO(raw)) as image:
                    width, height = image.size
                    if min(width, height) >= 256:
                        left, top = (width - 256) // 2, (height - 256) // 2
                        normalized = io.BytesIO()
                        image.convert("RGB").crop((left, top, left + 256, top + 256)).save(
                            normalized, format="JPEG", quality=95
                        )
                        train_model_images.add(digest(normalized.getvalue()))
    if sum(source_counts.values()) != 10000:
        raise ValueError(f"Unexpected upstream training row count: {source_counts}")

    val_blocked = {
        item_id for item_id, (image, text) in hashes["validation"].items()
        if image in test_images or text in test_texts
    }
    # Keep all test items. Select validation smoke items from events with no exact test overlap.
    event_count = 1250
    blocked_events = {
        (row["split"], int(row[field]) % event_count)
        for row in samples["validation"] if row["item_id"] in val_blocked
        for field in ("image_row", "text_row")
    }
    rng = random.Random(seed)
    smoke = []
    candidates_by_category = {}
    for category in CATEGORIES:
        candidates = sorted(
            (row for row in samples["validation"] if row["type"] == category and
             all((row["split"], int(row[field]) % event_count) not in blocked_events
                 for field in ("image_row", "text_row"))),
            key=lambda row: row["item_id"],
        )
        candidates_by_category[category] = candidates
        smoke.extend(rng.sample(candidates, dataset["validation_smoke_per_category"]))
    rng.shuffle(smoke)
    smoke_ids = {row["item_id"] for row in smoke}
    additional = []
    for candidates in candidates_by_category.values():
        remaining = [row for row in candidates if row["item_id"] not in smoke_ids]
        count = dataset["validation_stability_per_category"] - dataset["validation_smoke_per_category"]
        additional.extend(rng.sample(remaining, count))
    rng.shuffle(additional)
    validation = smoke + additional

    distributions = {
        group: {
            "samples": len(rows),
            "labels": dict(Counter(row["label"] for row in rows)),
            "categories": dict(Counter(row["type"] for row in rows)),
            "splits": dict(Counter(row["split"] for row in rows)),
            "unique_images": len({x[0] for x in hashes[group].values()}),
            "unique_texts": len({x[1] for x in hashes[group].values()}),
        }
        for group, rows in samples.items()
    }
    test_label_conflicts = defaultdict(set)
    for row in samples["test"]:
        test_label_conflicts[hashes["test"][row["item_id"]]].add(row["label"])
    audit = {
        "unified": distributions,
        "upstream_train": {"row_counts_by_source_label": dict(source_counts), "used_for_training": False},
        "overlap": {
            "validation_test_unique_image_hashes": len(val_images & test_images),
            "validation_test_unique_text_hashes": len(val_texts & test_texts),
            "validation_test_unique_image_text_pairs": len(
                set(hashes["validation"].values()) & set(hashes["test"].values())
            ),
            "validation_items_with_exact_overlap": len(val_blocked),
            "validation_events_excluded_from_smoke_pool": len(blocked_events),
            "train_test_unique_original_image_hashes": len(train_raw_images & raw_hashes["test"]),
            "train_validation_unique_original_image_hashes": len(train_raw_images & raw_hashes["validation"]),
            "train_test_unique_model_image_hashes": len(train_model_images & test_images),
            "train_validation_unique_model_image_hashes": len(train_model_images & val_images),
            "train_test_unique_text_hashes": len(train_texts & test_texts),
            "train_validation_unique_text_hashes": len(train_texts & val_texts),
            "test_duplicate_image_text_rows": len(samples["test"]) - len(test_label_conflicts),
            "test_image_text_pairs_with_conflicting_labels": sum(
                len(labels) > 1 for labels in test_label_conflicts.values()
            ),
            "smoke_test_image_overlap": sum(hashes["validation"][r["item_id"]][0] in test_images for r in smoke),
            "smoke_test_text_overlap": sum(hashes["validation"][r["item_id"]][1] in test_texts for r in smoke),
            "stability_test_image_overlap": sum(hashes["validation"][r["item_id"]][0] in test_images for r in validation),
            "stability_test_text_overlap": sum(hashes["validation"][r["item_id"]][1] in test_texts for r in validation),
        },
        "smoke_ids": [row["item_id"] for row in smoke],
        "validation_stability_ids": [row["item_id"] for row in validation],
        "test_id_order_sha256": digest("\n".join(row["item_id"] for row in samples["test"]).encode()),
    }
    write_json(root / "dataset_audit.json", audit)
    LOG.info("Dataset audit complete: %s", json.dumps(audit, ensure_ascii=False))
    return validation


def load_model(root, config, resume):
    import torch
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration, set_seed

    model_config = config["model"]
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required. CPU inference is disabled.")
    device = torch.device(model_config["device"])
    torch.ones(1, device=device).add_(1).item()
    set_seed(config["seed"])
    free, total = torch.cuda.mem_get_info(device)
    environment = {
        "python": sys.version,
        "platform": platform.platform(),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version(),
        "gpu": torch.cuda.get_device_name(device),
        "gpu_capability": list(torch.cuda.get_device_capability(device)),
        "gpu_free_bytes_before_model": free,
        "gpu_total_bytes": total,
        "nvidia_smi": subprocess.check_output(["nvidia-smi"], text=True),
        "packages": {name: version(name) for name in (
            "transformers", "huggingface_hub", "torchvision", "Pillow", "pyarrow",
            "matplotlib", "numpy", "tokenizers", "safetensors", "hf-xet",
        )},
    }
    environment_path = root / "environment.json"
    if resume and environment_path.exists():
        previous = json.loads(environment_path.read_text())
        for field in ("python", "torch", "cuda", "cudnn", "gpu", "gpu_capability", "packages"):
            if previous[field] != environment[field]:
                raise ValueError(f"Resume environment mismatch for {field}")
    write_json(environment_path, environment)
    LOG.info("CUDA environment: %s", json.dumps(environment))
    checkpoint = cached_download(model_config["id"], model_config["revision"])
    processor = AutoProcessor.from_pretrained(checkpoint, local_files_only=True)
    processor.tokenizer.padding_side = "left"
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        checkpoint, dtype=getattr(torch, model_config["dtype"]),
        attn_implementation=model_config["attention"], local_files_only=True,
    ).to(device).eval()
    generation = deepcopy(model.generation_config)
    for key, value in config["generation"].items():
        setattr(generation, key, value)
    generation.temperature = None
    generation.top_p = None
    generation.top_k = None
    write_json(root / "model_config.json", {
        "architecture": model.config.to_dict(),
        "generation": generation.to_dict(),
        "image_processor": processor.image_processor.to_dict(),
        "padding_side": processor.tokenizer.padding_side,
    })
    LOG.info("Loaded %s on %s with %.3f GiB CUDA allocated",
             model_config["id"], device, torch.cuda.memory_allocated(device) / 2**30)
    return torch, model, processor, generation


def predict_batch(runtime, config, examples):
    from PIL import Image

    torch, model, processor, generation = runtime
    messages = []
    for image_path, text in examples:
        with Image.open(image_path) as image:
            messages.append([{
                "role": "user", "content": [
                    {"type": "image", "image": image.convert("RGB")},
                    {"type": "text", "text": config["prompt"].format(text=text)},
                ],
            }])
    with torch.inference_mode():
        inputs = processor.apply_chat_template(
            messages, tokenize=True, add_generation_prompt=True,
            return_dict=True, return_tensors="pt", padding=True,
        ).to(model.device)
        outputs = model.generate(**inputs, generation_config=generation, use_model_defaults=False)
        decoded = processor.batch_decode(
            outputs[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True,
            clean_up_tokenization_spaces=False,
        )
        torch.cuda.synchronize(model.device)
    if len(decoded) != len(examples):
        raise RuntimeError("Model did not return one response per example")
    return decoded


def infer(runtime, config, data, rows):
    started = time.perf_counter()
    try:
        predictions = predict_batch(runtime, config, [
            (data / row["normalized_path"], row["text"]) for row in rows
        ])
    except (RuntimeError, OSError, ValueError) as error:
        LOG.exception("Batch failed for item IDs %s", [row["item_id"] for row in rows])
        if isinstance(error, runtime[0].cuda.OutOfMemoryError):
            runtime[0].cuda.empty_cache()
        message = f"{type(error).__name__}: {error}"
    else:
        elapsed = (time.perf_counter() - started) / len(rows)
        for row, raw in zip(rows, predictions, strict=True):
            label = raw.strip().upper()
            valid = label in LABELS[:2]
            yield result_row(row, label if valid else "INVALID", raw,
                             "ok" if valid else "invalid_output", "", elapsed, len(rows))
        return

    if len(rows) == 1:
        yield result_row(rows[0], "INVALID", "", "inference_error", message,
                         time.perf_counter() - started, 1)
    else:
        middle = len(rows) // 2
        yield from infer(runtime, config, data, rows[:middle])
        yield from infer(runtime, config, data, rows[middle:])


def result_row(row, label, raw, status, error, seconds, batch):
    return {
        **{field: row[field] for field in FIELDS[:8]},
        "ground_truth": row["label"], "prediction": label, "raw_output": raw,
        "status": status, "error": error, "inference_seconds": round(seconds, 9), "batch_size": batch,
    }


def checkpoint(root, fingerprint):
    conn = sqlite3.connect(root / "checkpoint.sqlite", timeout=30)
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA synchronous=FULL")
    with conn:
        conn.execute("CREATE TABLE IF NOT EXISTS run (key TEXT PRIMARY KEY, value TEXT NOT NULL)")
        conn.execute("""CREATE TABLE IF NOT EXISTS predictions (
            stage TEXT, item_id TEXT, result TEXT NOT NULL, PRIMARY KEY (stage, item_id))""")
        expected = conn.execute("SELECT value FROM run WHERE key='fingerprint'").fetchone()
        if expected is not None and expected[0] != fingerprint:
            raise ValueError("Checkpoint configuration or code fingerprint mismatch")
        conn.execute("INSERT OR IGNORE INTO run VALUES ('fingerprint', ?)", (fingerprint,))
        conn.execute("INSERT OR IGNORE INTO run VALUES ('started_at', ?)", (utc_now(),))
    return conn


def load_predictions(conn, stage):
    return {row["item_id"]: row for row in (
        json.loads(result) for (result,) in
        conn.execute("SELECT result FROM predictions WHERE stage=?", (stage,))
    )}


def run_split(root, conn, stage, rows, runtime, config, data, validation_targets=()):
    results = load_predictions(conn, stage)
    if not set(results) <= {row["item_id"] for row in rows}:
        raise ValueError(f"{stage}: checkpoint contains out-of-split IDs")
    output = root / ("validation_predictions.csv" if stage == "validation" else "predictions.csv")
    batch_size = config["batch_size"]
    ranges = []
    previous = 0
    for target in (*validation_targets, len(rows)):
        ranges.extend((start, min(start + batch_size, target))
                      for start in range(previous, target, batch_size))
        previous = target
    pending_commit = []
    checkpoint_size = config["checkpoint_every_samples"]

    def commit(count):
        records = pending_commit[:count]
        with conn:
            conn.executemany("INSERT OR REPLACE INTO predictions VALUES (?, ?, ?)", [
                (stage, row["item_id"], json.dumps(row, ensure_ascii=False)) for row in records
            ])
        del pending_commit[:count]

    for batch_index, (start, end) in enumerate(ranges, 1):
        batch = rows[start:end]
        pending = [
            row for row in batch if row["item_id"] not in results or
            results[row["item_id"]]["status"] == "inference_error"
        ]
        if pending:
            # Recreate the original full batch on resume, while saving only pending IDs.
            pending_ids = {row["item_id"] for row in pending}
            computed = [row for row in infer(runtime, config, data, batch)
                        if row["item_id"] in pending_ids]
            results.update((row["item_id"], row) for row in computed)
            pending_commit.extend(computed)
            while len(pending_commit) >= checkpoint_size:
                commit(checkpoint_size)
            errors = [row["item_id"] for row in computed if row["status"] == "inference_error"]
            if len(errors) == len(computed):
                commit(len(pending_commit))
                write_csv(output, [results[row["item_id"]] for row in rows if row["item_id"] in results])
                raise RuntimeError(f"All items failed in one {stage} batch: {errors}")
        if end in validation_targets:
            if pending_commit:
                commit(len(pending_commit))
            prefix = [results[row["item_id"]] for row in rows[:end]]
            write_csv(output, prefix)
            stats = score(prefix)
            LOG.info("Validation %d samples: %s", end, json.dumps(stats))
            if end <= 10:
                LOG.info("Validation %d outputs: %s", end, json.dumps([
                    (row["item_id"], row["ground_truth"], row["raw_output"], row["status"])
                    for row in prefix
                ]))
            if any(row["status"] == "inference_error" for row in prefix) or not any(
                row["status"] == "ok" for row in prefix
            ):
                raise RuntimeError(f"Validation {end}: inference did not produce usable output")
            if stats["invalid_prediction_rate"]:
                LOG.warning("Validation %d invalid prediction rate: %.4f", end, stats["invalid_prediction_rate"])
        if batch_index == len(ranges):
            if pending_commit:
                commit(len(pending_commit))
        if (batch_index == len(ranges) or
                batch_index % config["export_every_batches"] == 0 and stage == "test"):
            saved = load_predictions(conn, stage)
            write_csv(output, [saved[row["item_id"]] for row in rows if row["item_id"] in saved])
            LOG.info("%s checkpoint: %d/%d predictions", stage, len(saved), len(rows))
    return [results[row["item_id"]] for row in rows]


def ratio(num, den):
    return num / den if den else None


def score(rows):
    cells = Counter((row["ground_truth"], row["prediction"]) for row in rows)
    tn, fp, invalid_true, fn, tp, invalid_false = (
        cells[actual, pred] for actual in LABELS[:2] for pred in LABELS
    )
    positive, negative = tp + fn + invalid_false, tn + fp + invalid_true
    recall, specificity = ratio(tp, positive), ratio(tn, negative)
    prec = ratio(tp, tp + fp)
    return {
        "n": len(rows),
        "label_counts": {"TRUE": negative, "FALSE": positive},
        "prediction_counts": {label: sum(cells[actual, label] for actual in LABELS[:2]) for label in LABELS},
        "accuracy": ratio(tp + tn, len(rows)),
        "precision": prec,
        "recall": recall,
        "f1": ratio(2 * tp, 2 * tp + fp + fn + invalid_false),
        "fpr": ratio(fp, negative),
        "fnr": ratio(fn, positive),
        "fake_news_miss_rate_including_invalid": ratio(fn + invalid_false, positive),
        "specificity": specificity,
        "balanced_accuracy": (recall + specificity) / 2 if positive and negative else None,
        "invalid_prediction_rate": ratio(invalid_true + invalid_false, len(rows)),
        "average_inference_seconds": ratio(sum(float(row["inference_seconds"]) for row in rows), len(rows)),
        "status_counts": dict(Counter(row["status"] for row in rows)),
        "confusion_matrix": {
            "ground_truth_order": list(LABELS[:2]), "prediction_order": list(LABELS),
            "counts": [[tn, fp, invalid_true], [fn, tp, invalid_false]],
            "binary_valid_predictions_counts": [[tn, fp], [fn, tp]],
        },
    }


def evaluate(rows):
    groups = {}
    for field in ("type", "split"):
        selected = defaultdict(list)
        for row in rows:
            selected[row[field]].append(row)
        groups[field] = {key: score(value) for key, value in sorted(selected.items())}
    return {
        "positive_label": "FALSE",
        "overall": score(rows),
        "by_category": groups["type"],
        "by_split": groups["split"],
        "always_false_baseline": score([
            {**row, "prediction": "FALSE", "status": "ok", "inference_seconds": 0} for row in rows
        ]),
    }


def plot_results(root, metrics):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    output = root / "figures"
    output.mkdir(exist_ok=True)
    matrix = metrics["overall"]["confusion_matrix"]["counts"]
    fig, ax = plt.subplots(figsize=(6.3, 3.8), layout="constrained")
    ax.imshow(matrix, cmap="Blues", vmin=0)
    high = max(map(max, matrix))
    for y, row in enumerate(matrix):
        for x, count in enumerate(row):
            ax.text(x, y, f"{count:,}", ha="center", va="center",
                    color="white" if count > high / 2 else "#132744", fontsize=13)
    ax.set_xticks(range(3), LABELS)
    ax.set_yticks(range(2), LABELS[:2])
    ax.set(xlabel="Predicted label", ylabel="Ground truth", title="Qwen3-VL test confusion matrix")
    fig.savefig(output / "confusion_matrix.png", dpi=180)
    plt.close(fig)

    categories = metrics["by_category"]
    fig, ax = plt.subplots(figsize=(7.3, 4), layout="constrained")
    bars = ax.bar(CATEGORIES, [categories[key]["accuracy"] * 100 for key in CATEGORIES],
                  color=["#235789", *["#c25a34"] * 4])
    ax.bar_label(bars, fmt="%.1f%%", padding=3)
    ax.set(ylim=(0, 110), ylabel="Accuracy (%)", xlabel="Benchmark category",
           title="Qwen3-VL accuracy by category")
    ax.set_yticks(range(0, 101, 20))
    ax.grid(axis="y", alpha=0.25)
    ax.set_axisbelow(True)
    fig.savefig(output / "category_performance.png", dpi=180)
    plt.close(fig)

    split_display = ("NYT / Midjourney", "BBC / DALL-E 3", "CNN / DALL-E 3", "BBC / SDXL", "CNN / SDXL")
    fig, ax = plt.subplots(figsize=(8.3, 4), layout="constrained")
    locations = range(len(split_display))
    by_split = list(metrics["by_split"].values())
    ax.bar([x - 0.18 for x in locations], [item["recall"] * 100 for item in by_split],
           0.36, label="FALSE recall", color="#c25a34")
    ax.bar([x + 0.18 for x in locations], [item["specificity"] * 100 for item in by_split],
           0.36, label="TRUE recall", color="#235789")
    ax.set_xticks(list(locations), split_display, rotation=16)
    ax.set(ylim=(0, 105), ylabel="Recall (%)", title="Recall by dataset split and label")
    ax.grid(axis="y", alpha=0.25)
    ax.set_axisbelow(True)
    ax.legend(loc="upper right")
    fig.savefig(output / "split_performance.png", dpi=180)
    plt.close(fig)


def main():
    import fcntl

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path(__file__).with_name("config.json"))
    parser.add_argument("--root", type=Path, default=Path("/content/qwen3vl_baseline"))
    parser.add_argument("--wait-for-smoke-review", action="store_true")
    args = parser.parse_args()
    root = args.root.resolve()
    root.mkdir(exist_ok=True, parents=True)
    lock = (root / "run.lock").open("w")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)sZ %(levelname)s %(message)s", handlers=[logging.StreamHandler()]
    )
    logging.Formatter.converter = time.gmtime
    config_bytes = args.config.read_bytes()
    config = json.loads(config_bytes)
    fingerprint = digest(config_bytes + Path(__file__).read_bytes())
    conn = checkpoint(root, fingerprint)
    try:
        data, samples = prepare(root, config["dataset"])
        validation_samples = audit_dataset(root, data, samples, config["dataset"], config["seed"])
        saved = load_predictions(conn, "test") or load_predictions(conn, "validation")
        test_results = load_predictions(conn, "test")
        needs_inference = len(test_results) < len(samples["test"]) or any(
            row["status"] == "inference_error" for row in test_results.values()
        )
        runtime = load_model(root, config, bool(saved)) if needs_inference else None
        validation_targets = (1, 10, 100)
        if len(validation_samples) != validation_targets[-1]:
            raise ValueError("Unexpected validation stability sample count")
        validation = run_split(
            root, conn, "validation", validation_samples, runtime, config, data, validation_targets
        )
        validation_metrics = {
            str(target): evaluate(validation[:target]) for target in validation_targets
        }
        write_json(root / "validation_metrics.json", validation_metrics)
        if validation_metrics["100"]["overall"]["prediction_counts"]["TRUE"] in (0, len(validation)):
            LOG.warning("Validation outputs collapsed to one label")

        approval = root / "smoke_review.json"
        if args.wait_for_smoke_review:
            expected_review = digest((root / "validation_predictions.csv").read_bytes())
            LOG.info("Waiting for validation review: summary SHA-256 %s", expected_review)
            while not (approval.exists() and json.loads(approval.read_text()).get("validation_sha256") == expected_review):
                time.sleep(2)

        with conn:
            conn.execute("INSERT OR IGNORE INTO run VALUES ('test_started_at', ?)", (utc_now(),))
        test = run_split(root, conn, "test", samples["test"], runtime, config, data)
        with conn:
            conn.execute("INSERT OR IGNORE INTO run VALUES ('test_finished_at', ?)", (utc_now(),))
        timing = dict(conn.execute("SELECT key, value FROM run"))
        test_started = datetime.fromisoformat(timing["test_started_at"])
        test_finished = datetime.fromisoformat(timing["test_finished_at"])
        started = datetime.fromisoformat(timing["started_at"])
        metrics = evaluate(test)
        metrics["timing"] = {
            "started_at_utc": timing["started_at"],
            "test_started_at_utc": timing["test_started_at"],
            "test_finished_at_utc": timing["test_finished_at"],
            "total_experiment_seconds": (test_finished - started).total_seconds(),
            "test_wall_seconds": (test_finished - test_started).total_seconds(),
            "test_inference_seconds": sum(row["inference_seconds"] for row in test),
        }
        metrics["validation_smoke"] = validation_metrics["10"]["overall"]
        metrics["validation_stability"] = validation_metrics["100"]["overall"]
        metrics["fingerprint_sha256"] = fingerprint
        plot_results(root, metrics)
        write_json(root / "metrics.json", metrics)
        LOG.info("Experiment complete: %s", json.dumps(metrics["overall"]))
    except Exception:
        LOG.exception("Experiment interrupted; committed prediction batches remain in the checkpoint")
        raise
    finally:
        conn.close()


if __name__ == "__main__":
    main()
