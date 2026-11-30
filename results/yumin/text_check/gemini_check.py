#!/usr/bin/env python3
"""Gemini로 뉴스 글이 사실인지 거짓인지 판정한다 (검색 사용 / 미사용 둘 다).

--search      : 구글 검색 결과를 근거로 판정 (RAG). 검색 없이 돌리면 모델 지식만으로 판정
정답 사이트 제외 : MiRAGeNews 데이터셋·논문·미러 페이지에는 정답이 그대로 있다. 그래서
                 1) 프롬프트에서 그런 사이트를 쓰지 말라고 하고, 검색어에 -site: 를 붙이게 하고
                 2) 실제로 쓴 검색 결과(groundingChunks)와 검색어를 확인해서 걸리면 다시 묻고 (최대 --retries번)
                 3) 그래도 걸리면 leaked=1로 표시하고 평가에서 뺀다 (몇 개인지 따로 보고)
                 Gemini API의 google_search 도구는 도메인 제외 옵션을 받지 않아서(400 오류) 이렇게 한다.
키           : 저장소 맨 위 .env 의 GEMINI_API_KEY. 요청 헤더(x-goog-api-key)로만 보내고 출력하지 않는다.
이어 하기      : 결과를 jsonl에 한 줄씩 쌓는다. 다시 실행하면 이미 한 글은 건너뛴다 (하루 한도 대비).

실행 (저장소 맨 위 폴더에서):
    python results/yumin/text_check/gemini_check.py --limit 20              # 검색 없이 20개
    python results/yumin/text_check/gemini_check.py --search --limit 20     # 검색 사용
    python results/yumin/text_check/gemini_check.py --search --report       # 지금까지 결과 채점
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[2]
sys.path.insert(0, str(HERE.parent / "univfd"))
from evaluate import TESTS, metrics  # noqa: E402

API = "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
# 정답이 그대로 있을 수 있는 곳: 데이터셋 저장소, 코드 저장소, 논문 페이지와 미러
LEAK_DOMAINS = ["huggingface.co", "hf.co", "hf-mirror.com", "github.com", "githubusercontent.com", "gitee.com",
                "arxiv.org", "alphaxiv.org", "aclanthology.org", "aclweb.org", "paperswithcode.com",
                "semanticscholar.org", "openreview.net", "researchgate.net", "kaggle.com", "modelscope.cn",
                "dagshub.com", "zenodo.org", "scholar.archive.org", "emergentmind.com", "huggingface.tw"]
LEAK_WORDS = ["mirage-news", "miragenews", "mirage news", "anson-huang", "mirage-txt", "mirage-img"]

PROMPT = """You are a fact-checker. Decide whether the following news text describes a real event that was actually reported, or a fabricated story.

News text ({source}):
\"\"\"{text}\"\"\"

Rules:
- {search_rule}
- Some texts are lightly edited versions of real stories with key facts changed (who, what, where, outcome). Check the key facts, not just the topic.
- If you cannot find enough evidence either way, say "unverifiable".

Reply with JSON only, no code fences:
{{"verdict": "real" | "fake" | "unverifiable", "fake_prob": <number 0 to 1, probability the text is fabricated>, "reason": "<one or two sentences>"}}"""

SEARCH_RULE = ("Search the web for evidence. Never use dataset, code-repository or research-paper pages "
               "(Hugging Face, GitHub, arXiv, ACL Anthology, Papers with Code, Kaggle, or anything about the "
               "\"MiRAGeNews\" dataset). Add these to every search query: "
               + " ".join(f"-site:{d}" for d in ["huggingface.co", "github.com", "arxiv.org", "aclanthology.org",
                                                 "paperswithcode.com", "kaggle.com"]) + " -MiRAGeNews")
NO_SEARCH_RULE = "Do not search; use only your own knowledge."
SOURCES = {"test1_nyt_mj": "New York Times style", "test2_bbc_dalle": "BBC style", "test3_cnn_dalle": "CNN style",
           "test4_bbc_sdxl": "BBC style", "test5_cnn_sdxl": "CNN style"}


def api_key() -> str:
    for line in (REPO_ROOT / ".env").read_text(encoding="utf-8").splitlines():
        if line.startswith("GEMINI_API_KEY="):
            return line.split("=", 1)[1].strip().strip('"').strip("'")
    raise SystemExit(".env에 GEMINI_API_KEY가 없어요.")


def leak_hits(grounding: dict) -> list[str]:
    seen = [c.get("web", {}).get("title", "") + " " + c.get("web", {}).get("uri", "")
            for c in grounding.get("groundingChunks", [])]
    seen += grounding.get("webSearchQueries", [])
    hits = []
    for s in seen:
        low = s.lower()
        # 검색어 안의 "-site:" 제외 문구는 걸리지 않게 지운다
        low = re.sub(r"-site:\S+|-miragenews", "", low)
        if any(d in low for d in LEAK_DOMAINS) or any(w in low for w in LEAK_WORDS):
            hits.append(s[:200])
    return hits


def parse(text: str) -> dict:
    m = re.search(r"\{.*\}", text, re.S)
    try:
        d = json.loads(m.group(0)) if m else {}
    except json.JSONDecodeError:
        d = {}
    verdict = str(d.get("verdict", "")).lower()
    try:
        prob = min(1.0, max(0.0, float(d.get("fake_prob"))))
    except (TypeError, ValueError):
        prob = np.nan
    return {"verdict": verdict if verdict in ("real", "fake", "unverifiable") else "parse_error",
            "fake_prob": prob, "reason": str(d.get("reason", text[:300]))}


class QuotaExhausted(Exception):
    pass


def ask(key: str, model: str, prompt: str, search: bool) -> dict:
    body = {"contents": [{"parts": [{"text": prompt}]}], "generationConfig": {"temperature": 0}}
    if search:
        body["tools"] = [{"google_search": {}}]
    req = urllib.request.Request(API.format(model=model), data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json", "x-goog-api-key": key})
    for attempt in range(5):
        try:
            return json.load(urllib.request.urlopen(req, timeout=180))
        except urllib.error.HTTPError as e:
            msg = e.read().decode(errors="replace")
            if e.code == 429:
                delay = re.search(r'"retryDelay":\s*"(\d+)s"', msg)
                if delay and int(delay.group(1)) <= 120:  # 분당 한도: 기다렸다 다시
                    time.sleep(int(delay.group(1)) + 1)
                    continue
                raise QuotaExhausted(msg[:300])
            if e.code >= 500:
                time.sleep(10 * (attempt + 1))
                continue
            raise SystemExit(f"HTTP {e.code}: {msg[:300]}")
        except (urllib.error.URLError, TimeoutError):
            time.sleep(10 * (attempt + 1))
    raise SystemExit("요청이 계속 실패해요.")


def check_one(key: str, args, split: str, text: str) -> dict:
    prompt = PROMPT.format(source=SOURCES[split], text=text,
                           search_rule=SEARCH_RULE if args.search else NO_SEARCH_RULE)
    for attempt in range(args.retries + 1):
        r = ask(key, args.model, prompt, args.search)
        cand = (r.get("candidates") or [{}])[0]
        answer = "".join(p.get("text", "") for p in cand.get("content", {}).get("parts", []))
        g = cand.get("groundingMetadata", {})
        hits = leak_hits(g) if args.search else []
        if not hits:
            break
    return {**parse(answer), "leaked": int(bool(hits)), "leak_hits": hits, "attempts": attempt + 1,
            "queries": g.get("webSearchQueries", []),
            "sources": [c.get("web", {}).get("title", "") for c in g.get("groundingChunks", [])],
            "tokens": r.get("usageMetadata", {}).get("totalTokenCount")}


def report(path: Path, texts: pd.DataFrame, tag: str, out: Path) -> None:
    rows = [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]
    res = texts.merge(pd.DataFrame(rows).drop(columns="split").drop_duplicates("text"), on="text")
    ok = res[(res.leaked == 0) & res.verdict.isin(["real", "fake", "unverifiable"])]
    print(f"결과 {len(res)}개 (정답 사이트 걸려서 뺀 것 {int(res.leaked.sum())}개, 형식 오류 "
          f"{int((res.verdict == 'parse_error').sum())}개), 판정 불가 {int((ok.verdict == 'unverifiable').sum())}개")
    table = []
    for split in TESTS + ["test_all"]:
        d = ok if split == "test_all" else ok[ok.split == split]
        if len(d) == 0:
            continue
        s = d.fake_prob.fillna(0.5).to_numpy()
        table.append({"split": split, **metrics(d.label.to_numpy(), s, 0.5),
                      "unverifiable": int((d.verdict == "unverifiable").sum())})
    t = pd.DataFrame(table)
    print(t.round(3).to_string(index=False))
    t.to_csv(out / f"metrics_{tag}.csv", index=False, float_format="%.4f")


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="gemini-3.8-flash")
    p.add_argument("--search", action="store_true")
    p.add_argument("--limit", type=int, default=None, help="이번에 새로 물어볼 글 수")
    p.add_argument("--retries", type=int, default=2, help="정답 사이트가 걸렸을 때 다시 묻는 횟수")
    p.add_argument("--rpm", type=float, default=8, help="분당 최대 요청 수")
    p.add_argument("--report", action="store_true", help="새로 묻지 않고 채점만")
    p.add_argument("--data", default=str(REPO_ROOT / "data" / "ai_photos"))
    p.add_argument("--out", default=str(HERE))
    args = p.parse_args()

    out = Path(args.out)
    tag = f"gemini_{'search' if args.search else 'nosearch'}_{args.model}"
    path = out / f"raw_{tag}.jsonl"
    cross = pd.read_csv(Path(args.data) / "cross_test.csv")
    texts = (cross.drop_duplicates(["split", "text"])[["split", "text", "text_fake"]]
             .rename(columns={"text_fake": "label"}))
    # 사건 순서가 몰리지 않게 섞되, 매번 같은 순서
    texts = texts.sample(frac=1, random_state=0).reset_index(drop=True)
    if args.report:
        report(path, texts, tag, out)
        return 0

    done = set()
    if path.exists():
        done = {json.loads(l)["text"] for l in path.read_text(encoding="utf-8").splitlines() if l.strip()}
    # 같은 글이 여러 split에 나오면 한 번만 묻는다 (BBC 글은 test2·test4에 같이 나옴)
    todo = [r for r in texts.drop_duplicates("text").itertuples() if r.text not in done][:args.limit]
    print(f"{tag}: 글 {texts.text.nunique()}개 중 이미 {len(done)}개, 이번에 {len(todo)}개", flush=True)
    key = api_key()
    with path.open("a", encoding="utf-8") as f:
        for i, r in enumerate(todo):
            started = time.time()
            try:
                res = check_one(key, args, r.split, r.text)
            except QuotaExhausted as e:
                print(f"하루 한도에 걸려서 멈춰요 ({i}개 함). 내일 다시 실행하면 이어서 해요.\n{e}", flush=True)
                break
            f.write(json.dumps({"split": r.split, "text": r.text, **res}, ensure_ascii=False) + "\n")
            f.flush()
            print(f"[{i + 1}/{len(todo)}] {r.split} 정답 {r.label} → {res['verdict']} ({res['fake_prob']}) "
                  f"leak {res['leaked']}", flush=True)
            time.sleep(max(0.0, 60 / args.rpm - (time.time() - started)))
    report(path, texts, tag, out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
