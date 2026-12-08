"""2단계 글 사실 확인: Claude가 웹 검색으로 원래 기사를 찾아 글(사진 설명)이 사실인지 판정한다.

평가(통일 평가 세트 Exp 4, results/장성준/factcheck.py)와 같은 모델·지시문·검색 횟수를 쓴다
(지시문이 글자 하나까지 같은지는 tests/test_text.py에서 확인한다).
판정 규칙: 거짓일 확률(p_false)이 기준값(0.5) 이상이면 거짓.
화면에 보여 줄 근거 링크와 이유(한국어로 옮긴 것)를 함께 돌려준다. 번역은 화면 표시용이고 판정에는 쓰지 않는다.
"""
from __future__ import annotations

import json
import math
import re
import time

MODEL = "claude-haiku-5-5"
MAX_SEARCHES = 2
MAX_TURNS = 3
VERDICTS = ("TRUE", "FALSE", "INSUFFICIENT")
ANSWER_FORMAT = (
    "End your answer with exactly one line of JSON and nothing after it:\n"
    '{"verdict": "TRUE" | "FALSE" | "INSUFFICIENT", "p_false": <probability from 0 to 1 that the caption is '
    'false>, "reason": "<one short sentence about what you found>"}'
)
SYSTEM = (
    "You are a careful fact-checker for news photo captions.\n"
    "You will receive one caption. Decide whether what it states is factually accurate.\n\n"
    "How to check:\n"
    f"1. Use web search (at most {MAX_SEARCHES} searches) to find original news coverage of the event.\n"
    "2. Compare the caption's specific details with the sources: who, what action, where, when, numbers, "
    "and any added claims.\n"
    "3. TRUE: reliable sources confirm the event and the caption's key details.\n"
    "   FALSE: sources show the details are different (changed action, number, place, date or person, or "
    "invented claims), or the described event appears not to have happened.\n"
    "   INSUFFICIENT: you could not find enough evidence either way. Still give your best p_false.\n"
    "4. Judge only factual accuracy. Do not use writing style, or whether the text sounds machine-written, "
    "as evidence.\n\n"
    + ANSWER_FORMAT
)
TRANSLATE_SYSTEM = (
    "Translate the user's text into natural Korean for a news fact-checking demo shown to Korean students.\n"
    "Rules:\n"
    "- End every sentence in polite 해요체 (for example -해요, -했어요, -이에요, -예요). Never use 합니다체.\n"
    "- Write names of people, places and organizations in Hangul as Korean news does "
    "(Jimmy Carter → 지미 카터, Pyongyang → 평양, Reuters → 로이터).\n"
    "- Keep every number, date and score exactly, even if you think the source is wrong.\n"
    "- Put only the translation, as one paragraph, inside <ko></ko> tags."
)
ENGLISH_SYSTEM = (
    "Translate the user's news photo caption into natural English, as an English-language news caption would "
    "say it.\n"
    "Rules:\n"
    "- Keep every name, number, date and place exactly; do not add or drop facts, even if you think they are "
    "wrong.\n"
    "- Put only the translation, as one paragraph, inside <en></en> tags."
)
MAX_SOURCES = 3
LATIN_END = 0x0370   # 여기까지가 라틴 문자 (영어·유럽 언어의 악센트 글자 포함). 그리스 문자부터는 영어로 옮긴다.


def needs_english(caption: str) -> bool:
    """CLIP(3단계)은 영어 글로 배운 모델이라, 라틴 문자가 아닌 글자(한글 등)가 있으면 영어로 옮겨서 비교한다."""
    return any(ch.isalpha() and ord(ch) >= LATIN_END for ch in caption)


def is_false(p_false: float, threshold: float) -> bool:
    """평가 규칙: 거짓일 확률이 기준값 이상이면 거짓."""
    return p_false >= threshold


def _loose_json(chunk: str) -> dict | None:
    """이유 안에 따옴표가 그대로 들어가 JSON이 깨진 경우에도 판정·확률·이유를 꺼낸다."""
    verdict = re.search(r'"verdict"\s*:\s*"([A-Za-z_ ]+)"', chunk)
    p_false = re.search(r'"p_false"\s*:\s*"?(-?\d*\.?\d+)', chunk)
    if not (verdict and p_false):
        return None
    reason = re.search(r'"reason"\s*:\s*"(.*)"\s*\}', chunk, re.S)
    return {"verdict": verdict.group(1), "p_false": p_false.group(1), "reason": reason.group(1) if reason else ""}


def parse_verdict(answer: str) -> dict | None:
    """답의 마지막 JSON에서 판정, 거짓일 확률, 이유를 꺼낸다 (평가 코드와 같은 규칙). 없으면 None."""
    for m in reversed(list(re.finditer(r"\{[^{}]*\}", answer))):
        try:
            obj = json.loads(m.group(0))
        except ValueError:
            obj = _loose_json(m.group(0))
        try:
            verdict = str(obj.get("verdict", "")).strip().upper()
            p_false = float(obj.get("p_false"))
        except (ValueError, TypeError, AttributeError):
            continue
        if verdict in VERDICTS and math.isfinite(p_false):
            return {"verdict": verdict, "p_false": min(1.0, max(0.0, p_false)),
                    "reason": str(obj.get("reason", ""))[:500]}
    return None


TIMEOUT = 120   # 초. 시연 중 네트워크가 멈춰도 오래 붙잡혀 있지 않게 (라이브러리 기본은 10분)


class ClaudeFactChecker:
    def __init__(self, client=None, api_key: str | None = None, model: str = MODEL):
        if client is None:
            import anthropic
            kwargs = {"api_key": api_key} if api_key else {}
            client = anthropic.Anthropic(timeout=TIMEOUT, **kwargs)
        self.client, self.model = client, model

    def check(self, caption: str) -> dict:
        """글 하나를 확인한다 → verdict, p_false, reason, sources[{url,title}], queries, searches (실패하면 error)."""
        started = time.time()
        messages = [{"role": "user", "content": f"Caption: {caption}"}]
        answer, queries, cited, found, searches = [], [], [], [], 0
        for _ in range(MAX_TURNS):
            resp = self.client.messages.create(
                model=self.model, max_tokens=8000, system=SYSTEM, messages=messages,
                tools=[{"type": "web_search_20250305", "name": "web_search", "max_uses": MAX_SEARCHES}])
            tool = getattr(resp.usage, "server_tool_use", None)
            searches += (getattr(tool, "web_search_requests", 0) or 0) if tool else 0
            for block in resp.content:
                if block.type == "server_tool_use" and isinstance(block.input, dict):
                    queries.append(str(block.input.get("query", "")))
                elif block.type == "web_search_tool_result" and isinstance(block.content, list):
                    found += [{"url": r.url, "title": getattr(r, "title", "") or ""} for r in block.content[:5]]
                elif block.type == "text":
                    answer.append(block.text)
                    for c in block.citations or []:
                        if getattr(c, "url", None):
                            cited.append({"url": c.url, "title": getattr(c, "title", "") or ""})
            if resp.stop_reason != "pause_turn":
                break
            messages = messages + [{"role": "assistant", "content": resp.content}]
        sources, seen = [], set()
        for s in cited + found:
            if s["url"] not in seen:
                seen.add(s["url"])
                sources.append(s)
        rec = {"queries": queries, "searches": searches, "sources": sources[:MAX_SOURCES],
               "seconds": round(time.time() - started, 1)}
        parsed = parse_verdict("\n".join(answer))
        rec.update(parsed if parsed else {"error": "Claude의 답에서 판정을 읽지 못했어요."})
        return rec

    def translate(self, sentence: str) -> str:
        """화면 표시용 한국어 번역 (판정에는 쓰지 않는다). 실패하거나 잘리면 빈 문자열 → 화면은 영어 원문."""
        return self._tagged(TRANSLATE_SYSTEM, sentence, "ko")

    def to_english(self, caption: str) -> str:
        """3단계(CLIP)에 넣을 영어 글. 실패하거나 잘리면 빈 문자열."""
        return self._tagged(ENGLISH_SYSTEM, caption, "en")

    def _tagged(self, system: str, content: str, tag: str) -> str:
        """번역 한 번. Haiku 5.5는 답하기 전에 스스로 생각(thinking)을 해서 토큰을 넉넉히 준다.
        <tag> 안의 글만 쓴다 (다른 말이 섞여 나와도 쓰지 않게). 잘린 답도 쓰지 않는다."""
        resp = self.client.messages.create(model=self.model, max_tokens=2000, system=system,
                                           messages=[{"role": "user", "content": content}])
        if resp.stop_reason == "max_tokens":
            return ""
        answer = "".join(b.text for b in resp.content if b.type == "text")
        m = re.search(rf"<{tag}>(.*?)</{tag}>", answer, re.S)
        return " ".join(m.group(1).split()) if m else ""
