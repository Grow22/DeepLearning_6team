#!/usr/bin/env python3
"""② 글 판정 RAG (CPU 노트북용): Guardian 기사 검색 + Ollama의 Qwen3-8B가 읽고 판정한다.

wiki_rag.py(GPU, transformers)와 같은 검색·프롬프트·점수 방식을 쓰고, LLM만 Ollama로 바꿨다.
- 검색어 만들기 → Guardian 검색(wiki_rag.Guardian, 캐시 공유) → 근거 + 글로 판정
- 점수: 답의 첫 토큰이 "fake"일 확률 / ("fake" + "real")  (Ollama logprobs)
- 대상: 통일 평가 세트 test에서 종류(TT, TT_x, TF, FT, FF)마다 N문항씩 고른 부분 세트의 글
  Guardian 하루 500번 한도 때문에 부분 세트로 먼저 돌리고, 다음 날 --per-type을 늘리면 이어서 한다.
- 고른 문항 목록은 subset_items_<N>.csv로 저장한다 (모두 같은 문항으로 비교하려고).

실행 (저장소 맨 위 폴더에서, Ollama에 qwen3:8b가 있어야 함):
    python results/yumin/text_check/rag_ollama.py --per-type 60
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import pandas as pd
import requests

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[2]
sys.path.insert(0, str(HERE))
import wiki_rag  # noqa: E402  (Guardian, 프롬프트, SOURCES, parse 재사용)

OLLAMA = "http://localhost:11434/api/chat"
TYPES = ["TT", "TT_x", "TF", "FT", "FF"]


def chat(model: str, prompt: str, max_new: int, prefill: str = "", logprobs: bool = False) -> dict:
    msgs = [{"role": "user", "content": prompt}]
    if prefill:
        msgs.append({"role": "assistant", "content": prefill})
    body = {"model": model, "think": False, "stream": False, "messages": msgs,
            "options": {"num_predict": max_new, "temperature": 0, "num_ctx": 4096}}
    if logprobs:
        body.update(logprobs=True, top_logprobs=10)
    for attempt in range(3):
        try:
            r = requests.post(OLLAMA, json=body, timeout=900)
            r.raise_for_status()
            return r.json()
        except requests.RequestException:
            time.sleep(10 * (attempt + 1))
    raise SystemExit("Ollama에 연결하지 못했어요. Ollama가 켜져 있는지 확인해 주세요.")


def fake_score(resp: dict) -> float:
    """첫 토큰 후보 중 fake / (fake + real) 확률."""
    import math
    first = (resp.get("logprobs") or [{}])[0]
    p = {"fake": 0.0, "real": 0.0}
    for c in first.get("top_logprobs", []):
        t = c["token"].strip().lower()
        if t in p:
            p[t] += math.exp(c["logprob"])
    return p["fake"] / max(p["fake"] + p["real"], 1e-9) if (p["fake"] + p["real"]) > 0 else float("nan")


def pick_subset(per_type: int) -> pd.DataFrame:
    df = pd.read_csv(REPO_ROOT / "data" / "ai_photos" / "unified_test.csv")
    per_split = per_type // df["split"].nunique()
    parts = [g.sample(n=per_split, random_state=0) for _, g in df.groupby(["type", "split"])]
    return pd.concat(parts).sort_values("item_id").reset_index(drop=True)


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="qwen3:8b")
    p.add_argument("--per-type", type=int, default=60, help="종류마다 문항 수 (split마다 균등)")
    p.add_argument("--chars", type=int, default=800)
    args = p.parse_args()

    items = pick_subset(args.per_type)
    items[["item_id", "split", "type"]].to_csv(HERE / f"subset_items_{args.per_type}.csv", index=False)
    texts = items.drop_duplicates("text")[["split", "text", "text_fake"]]
    tag = f"{args.model.replace(':', '-')}_guardian_unifiedsub"
    path = HERE / f"raw_{tag}.jsonl"
    done = set()
    if path.exists():
        done = {json.loads(l)["text"] for l in path.read_text(encoding="utf-8").splitlines() if l.strip()}
    todo = [r for r in texts.itertuples() if r.text not in done]
    print(f"문항 {len(items)}개 (종류마다 {args.per_type}) · 글 {len(texts)}개 중 이미 {len(texts) - len(todo)}개, 이번에 {len(todo)}개",
          flush=True)

    guardian = wiki_rag.Guardian()
    ignore = "If the evidence is not about this same event, ignore it and judge from what you reliably know.\n"
    started = time.time()
    with path.open("a", encoding="utf-8") as f:
        for n, r in enumerate(todo, 1):
            q = chat(args.model, wiki_rag.GUARDIAN_QUERY_PROMPT.format(text=r.text), 24)["message"]["content"]
            q = q.strip().strip('"').splitlines()[0][:120] if q.strip() else r.text[:120]
            try:
                docs = guardian.search(q, r.text, chars=args.chars)
            except wiki_rag.GuardianDailyLimit:
                print("Guardian 하루 한도(500번)에 걸려서 멈춰요. 내일 다시 실행하면 이어서 해요.", flush=True)
                break
            ev = "".join(f"[{k + 1}] {d['title']}: {d['text']}\n" for k, d in enumerate(docs))
            ev = (f"Evidence from Guardian news articles (may be unrelated):\n{ev}\n{ignore}" if docs
                  else "Evidence from Guardian news articles: (nothing found)\n\n")
            prompt = wiki_rag.JUDGE_PROMPT.format(source=wiki_rag.SOURCES[r.split], evidence=ev, text=r.text)
            resp = chat(args.model, prompt, 100, wiki_rag.PREFILL, logprobs=True)
            ans = wiki_rag.PREFILL + resp["message"]["content"]
            res = {**wiki_rag.parse(ans), "score": fake_score(resp), "query": q, "sources": [d["title"] for d in docs]}
            f.write(json.dumps({"split": r.split, "text": r.text, "text_fake": int(r.text_fake), **res},
                               ensure_ascii=False) + "\n")
            f.flush()
            if n % 10 == 0 or n == len(todo):
                spent = time.time() - started
                print(f"[{n}/{len(todo)}] {spent / 60:.1f}분, 남은 시간 약 {spent / n * (len(todo) - n) / 60:.0f}분, "
                      f"Guardian {guardian.calls}번", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
