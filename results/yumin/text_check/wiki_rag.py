#!/usr/bin/env python3
"""작은 RAG: 위키백과 또는 Guardian 기사에서 근거를 찾고, 우리 GPU의 Llama-3.1-8B-Instruct가 읽고 판정한다 (전부 무료).

한 글마다
  1) Llama가 위키백과 검색어를 만든다 (3~6 단어)
  2) 위키백과 API로 검색해서 위쪽 문서 3개의 첫 부분(요약)을 가져온다
  3) Llama가 근거와 글을 같이 읽고 {"verdict": real|fake|unverifiable, "fake_prob": 0~1} 로 답한다
--retriever guardian 이면 2)를 Guardian 기사 검색으로 바꾼다 (키: .env 의 GUARDIAN_API_KEY, 헤더로만 보냄)
  - 검색어 단어를 모두 포함하는 기사(AND)를 관련도 순으로 3개 찾고, 없으면 앞 3단어로 한 번 더 찾는다
  - 기사 본문에서 글과 단어가 많이 겹치는 문장만 골라 근거로 쓴다
  - 하루 500번 한도라 검색 결과를 data/rag_cache/guardian.json 에 저장해 다시 쓴다 (본문 저작권 때문에 깃에 안 올림)
--no-retrieval 을 주면 2)를 건너뛰고 Llama 지식만으로 판정한다 (검색이 도움이 되는지 비교용)

정답 사이트 제외: 위키백과만 검색해서 데이터셋·논문 페이지는 원래 나오지 않는다.
                 그래도 문서 제목·내용에 MiRAGeNews 같은 말이 있으면 그 문서를 버린다.
점수          : 답의 첫 토큰이 "fake"일 확률 / ("fake" + "real"). 판정 기준 0.5
조정 방법      : 프롬프트·검색 설정은 --split validation 으로만 고르고, test는 마지막에 한 번 돌린다
이어 하기      : 결과를 jsonl에 쌓고, 다시 실행하면 이미 한 글은 건너뛴다.

실행 (저장소 맨 위 폴더에서, GPU 1):
    python results/yumin/text_check/wiki_rag.py --limit 40      # 작게 먼저
    python results/yumin/text_check/wiki_rag.py                 # 전체 (글 1,660개)
    python results/yumin/text_check/wiki_rag.py --no-retrieval  # 검색 없이 비교
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

import pandas as pd
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[2]
sys.path.insert(0, str(HERE))
from gemini_check import LEAK_WORDS, SOURCES, parse  # noqa: E402
sys.path.insert(0, str(HERE.parent / "univfd"))
from evaluate import TESTS, metrics  # noqa: E402

SOURCES = {**SOURCES, "validation": "New York Times style"}
PREFILL = '{"verdict": "'

WIKI = "https://en.wikipedia.org/w/api.php"
USER_AGENT = "DL6team-RAG/0.1 (student research project)"

GUARDIAN_QUERY_PROMPT = """Write a news-search query of 3 to 5 keywords for finding newspaper articles about the exact event in this news text. Use the most specific names: people, organisations, places, distinctive things. Do not use generic words like news, report, said. Output only the keywords separated by spaces.

News text: {text}"""

QUERY_PROMPT = """Write a short English Wikipedia search query (3 to 6 keywords) that would find background on the main event, people or place in this news text. Output only the query.

News text: {text}"""

JUDGE_PROMPT = """You are a fact-checker. Decide whether this news text ({source}) describes a real event that was actually reported, or a fabricated story.
Some fabricated texts are real stories with key facts changed (who, what, where, outcome), so check the key facts.

{evidence}News text:
\"\"\"{text}\"\"\"

Reply with JSON only:
{{"verdict": "real" | "fake" | "unverifiable", "fake_prob": <0 to 1, probability the text is fabricated>, "reason": "<one sentence>"}}"""

# --cot: 먼저 핵심 사실을 근거와 하나씩 비교하게 하고, 그다음 판정 단어의 확률을 점수로 쓴다
COT_PROMPT = """You are a careful fact-checker. Decide whether this news text ({source}) describes a real event that was actually reported, or a fabricated story.
Fabricated texts are usually real stories with one or two key facts changed: the person, the action, the place, the number, or the outcome (for example "executed" changed to "released"). The topic itself is often real.

{evidence}News text:
\"\"\"{text}\"\"\"

First, in at most four short sentences, list the key facts in the text and say whether each one matches, contradicts, or is not covered by the evidence and by what you reliably know. Then end with exactly one line:
Verdict: real   or   Verdict: fake"""


def wiki_search(query: str, k: int = 3, chars: int = 800) -> list[dict]:
    params = {"action": "query", "generator": "search", "gsrsearch": query, "gsrlimit": k, "prop": "extracts",
              "exintro": 1, "explaintext": 1, "format": "json", "formatversion": 2}
    req = urllib.request.Request(f"{WIKI}?{urllib.parse.urlencode(params)}", headers={"User-Agent": USER_AGENT})
    for attempt in range(4):
        try:
            pages = json.load(urllib.request.urlopen(req, timeout=30)).get("query", {}).get("pages", [])
            break
        except Exception:  # noqa: BLE001  (네트워크 오류는 잠깐 쉬고 다시)
            time.sleep(5 * (attempt + 1))
    else:
        return []
    docs = [{"title": p["title"], "text": (p.get("extract") or "")[:chars]} for p in sorted(pages, key=lambda p: p["index"])]
    return [d for d in docs if d["text"] and not any(w in (d["title"] + d["text"]).lower() for w in LEAK_WORDS)]


GUARDIAN = "https://content.guardianapis.com/search"
CACHE = REPO_ROOT / "data" / "rag_cache" / "guardian.json"
STOP = set("the a an of to in on for and or with at by from is was were are be been as that this it its his her their "
           "has have had will would said says after over into about than but not who which".split())


class GuardianDailyLimit(Exception):
    pass


def env_key(name: str) -> str:
    for line in (REPO_ROOT / ".env").read_text(encoding="utf-8").splitlines():
        if line.startswith(name + "="):
            return line.split("=", 1)[1].strip().strip('"').strip("'")
    raise SystemExit(f".env에 {name}가 없어요.")


def words(s: str) -> set[str]:
    return {w for w in re.findall(r"[a-z0-9']+", s.lower()) if w not in STOP and len(w) > 2}


class Guardian:
    def __init__(self):
        self.key = env_key("GUARDIAN_API_KEY")
        self.cache = json.loads(CACHE.read_text(encoding="utf-8")) if CACHE.exists() else {}
        self.calls = 0

    def _get(self, q: str) -> list[dict]:
        params = {"q": q, "page-size": 5, "order-by": "relevance", "show-fields": "bodyText", "type": "article"}
        ck = json.dumps(params, sort_keys=True)
        if ck in self.cache:
            return self.cache[ck]
        req = urllib.request.Request(f"{GUARDIAN}?{urllib.parse.urlencode(params)}",
                                     headers={"api-key": self.key, "User-Agent": USER_AGENT})
        for attempt in range(4):
            try:
                r = urllib.request.urlopen(req, timeout=30)
                break
            except urllib.error.HTTPError as e:
                if e.code == 429:
                    raise GuardianDailyLimit()
                time.sleep(5 * (attempt + 1))
            except Exception:  # noqa: BLE001
                time.sleep(5 * (attempt + 1))
        else:
            return []
        self.calls += 1
        if r.headers.get("X-RateLimit-Remaining-Day") == "0":
            print("Guardian 하루 한도를 다 썼어요.", flush=True)
        res = [{"title": x["webTitle"], "date": x["webPublicationDate"][:10],
                "body": x.get("fields", {}).get("bodyText", "")} for x in json.load(r)["response"]["results"]]
        self.cache[ck] = res
        CACHE.parent.mkdir(parents=True, exist_ok=True)
        CACHE.write_text(json.dumps(self.cache, ensure_ascii=False), encoding="utf-8")
        time.sleep(1.1)  # 분당 60번 한도
        return res

    def search(self, query: str, claim: str, chars: int = 800) -> list[dict]:
        terms = [w for w in re.findall(r"[A-Za-z0-9'-]+", query) if w.lower() not in STOP][:6]
        if not terms:
            return []
        arts = self._get(" AND ".join(terms))
        if not arts and len(terms) > 3:
            arts = self._get(" AND ".join(terms[:3]))
        cw = words(claim)
        docs = []
        for a in arts:
            if any(w in (a["title"] + a["body"]).lower() for w in LEAK_WORDS):
                continue
            # 글과 겹치는 단어가 적으면 다른 사건 기사로 보고 버린다
            if len(words(a["title"] + " " + a["body"]) & cw) < max(3, len(cw) // 3):
                continue
            sents = re.split(r"(?<=[.!?])\s+", a["body"])
            best = sorted(range(len(sents)), key=lambda i: -len(words(sents[i]) & cw))[:4]
            text = " ".join(sents[i] for i in sorted(best))[:chars]
            docs.append({"title": f"{a['title']} ({a['date']})", "text": text})
        return docs[:3]


class Llama:
    def __init__(self, name: str):
        self.tok = AutoTokenizer.from_pretrained(name, padding_side="left")
        if self.tok.pad_token is None:
            self.tok.pad_token = self.tok.eos_token
        self.model = AutoModelForCausalLM.from_pretrained(name, torch_dtype=torch.bfloat16).cuda().eval()
        self.ids = [self.tok.encode(w, add_special_tokens=False)[0] for w in ("fake", "real", "un")]
        self.space_ids = [self.tok.encode(w, add_special_tokens=False)[0] for w in (" fake", " real")]

    def next_word(self, prompts: list[str], assistant: list[str]) -> torch.Tensor:
        """대화 끝(assistant 답 뒤)에서 다음 단어가 " fake" / " real" 일 확률."""
        texts = [self.tok.apply_chat_template([{"role": "user", "content": p}], tokenize=False,
                                              add_generation_prompt=True, enable_thinking=False) + a for p, a in zip(prompts, assistant)]
        enc = self.tok(texts, return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
        with torch.no_grad():
            logits = self.model(**enc).logits[:, -1].float()
        return torch.softmax(logits, -1)[:, self.space_ids].cpu()

    def chat(self, prompts: list[str], max_new: int, prefill: str = "") -> tuple[list[str], torch.Tensor]:
        texts = [self.tok.apply_chat_template([{"role": "user", "content": p}], tokenize=False,
                                              add_generation_prompt=True, enable_thinking=False) + prefill for p in prompts]
        enc = self.tok(texts, return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
        with torch.no_grad():
            out = self.model.generate(**enc, max_new_tokens=max_new, do_sample=False, temperature=None, top_p=None,
                                      pad_token_id=self.tok.pad_token_id, return_dict_in_generate=True,
                                      output_scores=True)
        answers = [prefill + self.tok.decode(o[enc.input_ids.shape[1]:], skip_special_tokens=True).strip()
                   for o in out.sequences]
        return answers, torch.softmax(out.scores[0].float(), -1).cpu()  # 첫 토큰 확률


def report(path: Path, texts: pd.DataFrame, tag: str, out: Path) -> None:
    rows = [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]
    res = texts.merge(pd.DataFrame(rows).drop(columns="split").drop_duplicates("text"), on="text")
    print(f"결과 {len(res)}개, 판정 불가 {int((res.verdict == 'unverifiable').sum())}개, "
          f"근거 못 찾음 {int((res.sources.str.len() == 0).sum())}개")
    table = []
    for split in sorted(res.split.unique(), key=lambda x: (x not in TESTS, x)) + (["test_all"] if res.split.isin(TESTS).any() else []):
        d = res[res.split.isin(TESTS)] if split == "test_all" else res[res.split == split]
        table.append({"split": split, **metrics(d.label.to_numpy(), d.score.to_numpy(), 0.5),
                      "unverifiable": int((d.verdict == "unverifiable").sum())})
    t = pd.DataFrame(table)
    print(t.round(3).to_string(index=False))
    t.to_csv(out / f"metrics_{tag}.csv", index=False, float_format="%.4f")


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="meta-llama/Llama-3.1-8B-Instruct")
    p.add_argument("--no-retrieval", action="store_true")
    p.add_argument("--retriever", default="wiki", choices=["wiki", "guardian"])
    p.add_argument("--reuse-queries", default=None,
                   help="다른 실행의 raw jsonl에서 검색어를 가져와 씀 (같은 근거로 모델만 비교, 검색 한도 절약)")
    p.add_argument("--cot", action="store_true", help="사실을 먼저 비교하고 판정 (느리지만 더 꼼꼼)")
    p.add_argument("--chars", type=int, default=800, help="위키백과 문서마다 가져올 글자 수")
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--report", action="store_true")
    p.add_argument("--split", default="test", choices=["test", "validation"],
                   help="validation: 방법을 고르고 다듬을 때 / test: 마지막 평가")
    p.add_argument("--n", type=int, default=300, help="validation에서 쓸 글 수 (무작위, seed 0)")
    p.add_argument("--tag", default="", help="결과 파일 이름에 붙일 말 (설정 비교용)")
    p.add_argument("--data", default=str(REPO_ROOT / "data" / "ai_photos"))
    p.add_argument("--out", default=str(HERE))
    args = p.parse_args()

    out = Path(args.out)
    name = {"meta-llama/Llama-3.1-8B-Instruct": "llama8b"}.get(args.model, args.model.split("/")[-1].lower())
    tag = f"{name}_{'nosearch' if args.no_retrieval else args.retriever}{args.tag}_{args.split}"
    path = out / f"raw_{tag}.jsonl"
    if args.split == "test":
        cross = pd.read_csv(Path(args.data) / "cross_test.csv")
        texts = (cross.drop_duplicates(["split", "text"])[["split", "text", "text_fake"]]
                 .rename(columns={"text_fake": "label"}).sample(frac=1, random_state=0).reset_index(drop=True))
    else:
        from deberta_baseline import load_split
        texts = load_split("validation").sample(n=args.n, random_state=0).assign(split="validation")
        texts = texts[["split", "text", "label"]].reset_index(drop=True)
    if args.report:
        report(path, texts, tag, out)
        return 0

    done = set()
    if path.exists():
        done = {json.loads(l)["text"] for l in path.read_text(encoding="utf-8").splitlines() if l.strip()}
    todo = [r for r in texts.drop_duplicates("text").itertuples() if r.text not in done][:args.limit]
    print(f"{tag}: 글 {texts.text.nunique()}개 중 이미 {len(done)}개, 이번에 {len(todo)}개", flush=True)
    if not todo:
        report(path, texts, tag, out)
        return 0

    llm = Llama(args.model)
    guardian = Guardian() if args.retriever == "guardian" and not args.no_retrieval else None
    qprompt = GUARDIAN_QUERY_PROMPT if guardian else QUERY_PROMPT
    src_name = "Guardian news articles" if guardian else "Wikipedia"
    reuse = ({json.loads(l)["text"]: json.loads(l)["query"] for l in Path(args.reuse_queries).read_text(
        encoding="utf-8").splitlines() if l.strip()} if args.reuse_queries else None)
    ignore = ("If the evidence is not about this same event, ignore it and judge from what you reliably know.\n"
              if guardian else "")
    started = time.time()
    with path.open("a", encoding="utf-8") as f:
        for i in range(0, len(todo), args.batch):
            chunk = todo[i:i + args.batch]
            queries, evidence = [""] * len(chunk), [[] for _ in chunk]
            if not args.no_retrieval:
                if reuse:
                    queries = [reuse[r.text] for r in chunk]
                else:
                    queries = [q.strip().strip('"').splitlines()[0][:120] if q.strip() else r.text[:120] for q, r in
                               zip(llm.chat([qprompt.format(text=r.text) for r in chunk], 24)[0], chunk)]
                try:
                    evidence = [guardian.search(q, r.text, chars=args.chars) if guardian
                                else wiki_search(q, chars=args.chars) for q, r in zip(queries, chunk)]
                except GuardianDailyLimit:
                    print("Guardian 하루 한도(500번)에 걸려서 멈춰요. 내일 다시 실행하면 이어서 해요.", flush=True)
                    break
            prompts, evs = [], []
            for r, docs in zip(chunk, evidence):
                ev = "".join(f"[{k + 1}] {d['title']}: {d['text']}\n" for k, d in enumerate(docs))
                ev = f"Evidence from {src_name} (may be unrelated):\n{ev}\n" if not args.no_retrieval else ""
                if not args.no_retrieval and not docs:
                    ev = f"Evidence from {src_name}: (nothing found)\n\n"
                evs.append(ev)
                prompts.append(JUDGE_PROMPT.format(source=SOURCES[r.split], evidence=ev + (ignore if docs else ""),
                                                   text=r.text))
            if args.cot:
                prompts = [COT_PROMPT.format(source=SOURCES[r.split], text=r.text, evidence=ev)
                           for r, ev in zip(chunk, evs)]
                reasoning, _ = llm.chat(prompts, 220)
                heads = [re.split(r"Verdict:", a)[0].rstrip() + "\nVerdict:" for a in reasoning]
                probs = llm.next_word(prompts, heads)
                for r, q, docs, a, (pf, pr_) in zip(chunk, queries, evidence, reasoning, probs.tolist()):
                    sc = pf / max(pf + pr_, 1e-9)
                    res = {"verdict": "fake" if sc >= 0.5 else "real", "fake_prob": sc, "reason": a,
                           "score": sc, "leaked": 0, "query": q, "sources": [d["title"] for d in docs]}
                    f.write(json.dumps({"split": r.split, "text": r.text, **res}, ensure_ascii=False) + "\n")
                f.flush()
                print(f"[{min(i + args.batch, len(todo))}/{len(todo)}] {time.time() - started:.0f}초", flush=True)
                continue
            answers, first = llm.chat(prompts, 100, PREFILL)
            for r, q, docs, ans, pr in zip(chunk, queries, evidence, answers, first):
                # 점수: 첫 토큰이 "fake"일 확률 / ("fake" + "real") — 말로 쓴 fake_prob보다 촘촘해서 AUC에 유리
                p_fake, p_real, p_un = (float(pr[t]) for t in llm.ids)
                res = {**parse(ans), "score": p_fake / max(p_fake + p_real, 1e-9), "p_unverifiable": p_un,
                       "leaked": 0, "query": q, "sources": [d["title"] for d in docs]}
                f.write(json.dumps({"split": r.split, "text": r.text, **res}, ensure_ascii=False) + "\n")
            f.flush()
            n = min(i + args.batch, len(todo))
            print(f"[{n}/{len(todo)}] {time.time() - started:.0f}초", flush=True)
    report(path, texts, tag, out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
