#!/usr/bin/env python3
"""② 글 판정 RAG v2: "사실 글을 거짓으로 오판"을 줄인 판정 (Guardian 검색 + Ollama Qwen3-8B, CPU).

v1(rag_ollama.py)에서 사실 글의 30%를 거짓으로 오판했다. 오판 사례를 보면 원인이 세 가지였다.
  1) 시점 착각: 2010년대 사진 설명을 "지금" 기준으로 판단 (예: "아사드 정권은 2024년에 무너졌으니 지지 시위는 거짓")
  2) "근거에 없음 = 거짓": Guardian 기사에 그 사건이 안 나오면 거짓으로 기울었다
  3) 점수 계산: 모델이 "unverifiable(확인 불가)"라고 답해도 점수는 fake / (fake + real)만 봐서 0.7~0.8이 나왔다
v2에서 바꾼 것
  - 프롬프트: 과거 사진 설명이라는 점, 근거에 없다는 이유만으로 거짓이라 하지 말 것, 핵심 사실이 근거/확실한 지식과
    "어긋날 때만" fake라고 할 것을 알려준다
  - 점수: fake / (fake + real + unverifiable)  → 확인 불가는 "거짓 아님" 쪽으로 센다
  - 검색: v1이 만든 검색어를 그대로 다시 쓴다 → Guardian 결과가 캐시에 있어서 추가 호출 없음 (test 부분 세트)
          val은 새로 검색한다 (하루 500번 한도에 걸리면 멈추고, 다음에 실행하면 이어서 한다)
주의: v2 프롬프트는 test 오판 사례를 보고 만들었다. 그래서 기준값은 val에서만 정하고, test는 확인용으로만 쓴다.

실행 (저장소 맨 위 폴더에서, Ollama에 qwen3:8b가 있어야 함):
    python results/yumin/text_check/rag_ollama_v2.py --set test --per-type 60   # v1과 같은 300문항
    python results/yumin/text_check/rag_ollama_v2.py --set val  --per-type 60   # 기준값 정할 val 부분 세트
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[2]
sys.path.insert(0, str(HERE))
import wiki_rag  # noqa: E402
from rag_ollama import chat, fake_score  # noqa: E402

JUDGE_V2 = """You are a fact-checker. The news text below is a photo caption ({source}) published some time between 2005 and 2024. Decide whether it describes a real event that was actually reported, or a fabricated story.
Fabricated texts are usually real stories with one or two key facts changed: the person, the action, the place, the number, or the outcome.

Rules:
- Judge the event at the time it happened, not by today's situation. Things that are no longer true today (a ruler who later fell, a war that later ended) can still be real past events.
- If the evidence does not mention the event, that alone is NOT a reason to call it fake. Most real events are simply not in the evidence.
- Answer "fake" only if a key fact clearly contradicts the evidence or what you reliably know, or the story is implausible.
- Answer "real" if the key facts are consistent with the evidence or with what you know.
- Otherwise answer "unverifiable".

{evidence}News text:
\"\"\"{text}\"\"\"

Reply with JSON only:
{{"verdict": "real" | "fake" | "unverifiable", "fake_prob": <0 to 1, probability the text is fabricated>, "reason": "<one sentence>"}}"""


def fake_score_v2(resp: dict) -> float:
    """첫 토큰 후보 중 fake / (fake + real + un…)."""
    first = (resp.get("logprobs") or [{}])[0]
    p = {"fake": 0.0, "real": 0.0, "un": 0.0}
    for c in first.get("top_logprobs", []):
        t = c["token"].strip().lower()
        if t in ("fake", "real"):
            p[t] += math.exp(c["logprob"])
        elif t and "unverifiable".startswith(t) and len(t) >= 2:
            p["un"] += math.exp(c["logprob"])
    tot = sum(p.values())
    return p["fake"] / tot if tot > 0 else float("nan")


def pick(set_name: str, per_type: int) -> pd.DataFrame:
    if set_name == "testfull":  # test 6,250문항 전체 (글은 split마다 겹치지 않게 한 번씩)
        return pd.read_csv(REPO_ROOT / "data" / "ai_photos" / "unified_test.csv").sort_values("item_id")
    if set_name == "test":
        keep = pd.read_csv(HERE / f"subset_items_{per_type}.csv")["item_id"]
        df = pd.read_csv(REPO_ROOT / "data" / "ai_photos" / "unified_test.csv")
        return df[df["item_id"].isin(keep)]
    df = pd.read_csv(REPO_ROOT / "data" / "ai_photos" / "unified_val.csv")
    items = pd.concat([g.sample(n=per_type, random_state=0) for _, g in df.groupby("type")])
    items = items.sort_values("item_id").reset_index(drop=True)
    items[["item_id", "split", "type"]].to_csv(HERE / f"subset_items_val_{per_type}.csv", index=False)
    return items


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="qwen3:8b")
    p.add_argument("--set", default="test", choices=["test", "val", "testfull"],
                   help="testfull: test 전체. 부분 세트(test)에서 이미 판정한 글은 건너뜀 (v1만)")
    p.add_argument("--per-type", type=int, default=60)
    p.add_argument("--chars", type=int, default=800)
    p.add_argument("--prompt", default="v2", choices=["v1", "v2"], help="v1 = rag_ollama.py와 같은 프롬프트·점수 (검색은 캐시 재사용)")
    args = p.parse_args()

    items = pick(args.set, args.per_type)
    texts = items.drop_duplicates("text")[["split", "text", "text_fake"]]
    mtag = args.model.replace(":", "-")
    old_q = {}
    v1 = HERE / f"raw_{mtag}_guardian_unifiedsub.jsonl"
    if v1.exists():
        old_q = {json.loads(l)["text"]: json.loads(l)["query"] for l in v1.read_text(encoding="utf-8").splitlines() if l.strip()}
    path = HERE / f"raw_{mtag}_guardian_{args.prompt}_{args.set}sub.jsonl"
    done = set()
    if path.exists():
        done = {json.loads(l)["text"] for l in path.read_text(encoding="utf-8").splitlines() if l.strip()}
    if args.set == "testfull" and args.prompt == "v1":
        done |= set(old_q)  # 부분 세트 v1 결과(raw_..._unifiedsub.jsonl)와 합쳐서 채점
    todo = [r for r in texts.itertuples() if r.text not in done]
    print(f"[{args.set}] 문항 {len(items)}개 · 글 {len(texts)}개 중 이미 {len(texts) - len(todo)}개, 이번에 {len(todo)}개", flush=True)

    guardian = wiki_rag.Guardian()
    started = time.time()
    with path.open("a", encoding="utf-8") as f:
        for n, r in enumerate(todo, 1):
            q = old_q.get(r.text)
            if q is None:
                q = chat(args.model, wiki_rag.GUARDIAN_QUERY_PROMPT.format(text=r.text), 24)["message"]["content"]
                q = q.strip().strip('"').splitlines()[0][:120] if q.strip() else r.text[:120]
            try:
                docs = guardian.search(q, r.text, chars=args.chars)
            except wiki_rag.GuardianDailyLimit:
                print("Guardian 하루 한도(500번)에 걸려서 멈춰요. 다음에 실행하면 이어서 해요.", flush=True)
                break
            ev = "".join(f"[{k + 1}] {d['title']}: {d['text']}\n" for k, d in enumerate(docs))
            if args.prompt == "v1":
                ignore = "If the evidence is not about this same event, ignore it and judge from what you reliably know.\n"
                ev = (f"Evidence from Guardian news articles (may be unrelated):\n{ev}\n{ignore}" if docs
                      else "Evidence from Guardian news articles: (nothing found)\n\n")
                prompt = wiki_rag.JUDGE_PROMPT.format(source=wiki_rag.SOURCES[r.split], evidence=ev, text=r.text)
            else:
                ev = (f"Evidence from Guardian news articles (may be about other events):\n{ev}\n" if docs
                      else "Evidence from Guardian news articles: (nothing found)\n\n")
                prompt = JUDGE_V2.format(source=wiki_rag.SOURCES[r.split], evidence=ev, text=r.text)
            resp = chat(args.model, prompt, 100, wiki_rag.PREFILL, logprobs=True)
            ans = wiki_rag.PREFILL + resp["message"]["content"]
            score = fake_score(resp) if args.prompt == "v1" else fake_score_v2(resp)
            res = {**wiki_rag.parse(ans), "score": score, "query": q, "sources": [d["title"] for d in docs]}
            f.write(json.dumps({"split": r.split, "text": r.text, "text_fake": int(r.text_fake), **res},
                               ensure_ascii=False) + "\n")
            f.flush()
            if n % 10 == 0 or n == len(todo):
                spent = time.time() - started
                print(f"[{n}/{len(todo)}] {spent / 60:.1f}분, 남은 시간 약 {spent / n * (len(todo) - n) / 60:.0f}분, "
                      f"Guardian 새 호출 {guardian.calls}번", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
