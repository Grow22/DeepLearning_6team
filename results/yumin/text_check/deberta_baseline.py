#!/usr/bin/env python3
"""검색 없이 글만 보고 "기사 글(사실) / 지어낸 글(거짓)"을 가르는 기준 모델 (DeBERTa-v3-base 미세조정).

데이터 (MiRAGeNews, 팀과 같은 revision)
  train      : 글 10,000개로 학습 (label 1 = GPT-4가 지어낸 글)
  validation : 글 2,500개로 임계값 한 번 정함 (정확도 최대)
  test       : cross_test.csv의 글, split마다 500개 (기사 250 + 지어낸 글 250) — 평가에만 사용

웹 검색은 쓰지 않는다. 글의 말투·내용만 보고 판정한다.

실행 (저장소 맨 위 폴더에서):
    python results/yumin/text_check/deberta_baseline.py
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "univfd"))
from evaluate import REPO_ROOT, TESTS, best_threshold, metrics  # noqa: E402

DATASET = "anson-huang/mirage-news"
REVISION = "b5a7e734850b4ec623ddee018a1d9e097fe248ef"


def load_split(split: str) -> pd.DataFrame:
    import pyarrow.parquet as pq
    from huggingface_hub import HfApi, hf_hub_download
    files = [f for f in HfApi().list_repo_files(DATASET, repo_type="dataset", revision=REVISION)
             if f.startswith(f"data/{split}-")]
    tables = [pq.read_table(hf_hub_download(DATASET, f, repo_type="dataset", revision=REVISION),
                            columns=["text", "label"]).to_pandas() for f in sorted(files)]
    return pd.concat(tables, ignore_index=True)


def test_texts(data: Path) -> pd.DataFrame:
    cross = pd.read_csv(data / "cross_test.csv")
    t = cross.drop_duplicates(["split", "text"])[["split", "text", "text_fake"]].rename(columns={"text_fake": "label"})
    return t.reset_index(drop=True)


def score(model, tok, texts: list[str], max_len: int, batch: int = 128) -> np.ndarray:
    model.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(texts), batch):
            enc = tok(texts[i:i + batch], truncation=True, max_length=max_len, padding=True, return_tensors="pt").to("cuda")
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = model(**enc).logits.float()
            out.append(torch.softmax(logits, -1)[:, 1].cpu())
    return torch.cat(out).numpy()


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="microsoft/deberta-v3-base")
    p.add_argument("--data", default=str(REPO_ROOT / "data" / "ai_photos"))
    p.add_argument("--out", default=str(HERE))
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--lr", type=float, default=2e-5)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--max_len", type=int, default=128)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    out = Path(args.out)
    train, val, test = load_split("train"), load_split("validation"), test_texts(Path(args.data))
    overlap = set(train.text) & set(test.text)
    print(f"train {len(train)} / validation {len(val)} / test {len(test)}개, train-test 겹치는 글 {len(overlap)}개")
    train = train[~train.text.isin(overlap)]

    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForSequenceClassification.from_pretrained(args.model, num_labels=2).cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    steps = args.epochs * ((len(train) + args.batch - 1) // args.batch)
    sched = get_linear_schedule_with_warmup(opt, int(0.06 * steps), steps)
    loader = DataLoader(list(zip(train.text, train.label)), batch_size=args.batch, shuffle=True,
                        generator=torch.Generator().manual_seed(args.seed))

    for epoch in range(args.epochs):
        model.train()
        started, total = time.time(), 0.0
        for texts, labels in loader:
            enc = tok(list(texts), truncation=True, max_length=args.max_len, padding=True, return_tensors="pt").to("cuda")
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = model(**enc, labels=labels.cuda()).loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step(); opt.zero_grad()
            total += loss.item()
        v = score(model, tok, val.text.tolist(), args.max_len)
        print(f"epoch {epoch + 1}: loss {total / len(loader):.4f}, validation "
              f"{metrics(val.label.to_numpy(), v, 0.5)} ({time.time() - started:.0f}초)", flush=True)

    val_s = score(model, tok, val.text.tolist(), args.max_len)
    t = best_threshold(val.label.to_numpy(), val_s)
    test["score"] = score(model, tok, test.text.tolist(), args.max_len)
    # 글마다 점수 (다른 방법과 합칠 때 씀)
    pd.concat([val.assign(split="validation", score=val_s)[["split", "text", "score"]],
               test[["split", "text", "score"]]]).to_csv(out / "scores_deberta.csv", index=False)
    rows = [{"split": "validation", **metrics(val.label.to_numpy(), val_s, t)}]
    for split in TESTS + ["test_all"]:
        d = test if split == "test_all" else test[test.split == split]
        rows.append({"split": split, **metrics(d.label.to_numpy(), d.score.to_numpy(), t)})
    res = pd.DataFrame(rows)
    res.to_csv(out / "metrics_deberta.csv", index=False, float_format="%.4f")
    (out / "thresholds_deberta.json").write_text(json.dumps({"deberta_tval": t}, indent=2), encoding="utf-8")

    cross = pd.read_csv(Path(args.data) / "cross_test.csv")[["item_id", "split", "text"]]
    preds = cross.merge(test[["split", "text", "score"]], on=["split", "text"])
    (preds.assign(pred=(preds.score >= t).astype(int), score=preds.score.round(6))
     [["item_id", "pred", "score"]].to_csv(out / "preds_deberta.csv", index=False))
    print(f"\n임계값 {t:.4f} (validation)\n", res.round(3).to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
