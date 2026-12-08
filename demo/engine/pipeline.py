"""판정 흐름과 모듈 끼우는 자리.

팀 실험 계획 PDF의 공통 아키텍처를 그대로 따른다.
    1단계 사진 진위 + 2단계 글 사실 (동시에 확인) → 둘 다 통과하면 3단계 맥락 → 최종 TRUE/FALSE
하나라도 걸리면 FALSE. 확인하지 못한 단계가 있으면(예: API 키 없음) TRUE라고 하지 않고 판정 보류(UNKNOWN).

어떤 모델을 쓸지와 기준값은 profiles/<이름>.json(프로필)에 적는다. 다른 팀원 모델로 바꾸려면
1) 아래 MODULES에 모듈 클래스(run(image, caption) → {"status", "score", "threshold", "detail"})를 등록하고
2) 그 이름과 validation에서 고른 기준값으로 프로필을 하나 더 만든 뒤 --profile로 고르면 된다.
"""
from __future__ import annotations

import base64
import io
import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FutureTimeout  # 3.10에서는 내장 TimeoutError와 다른 클래스
from pathlib import Path

STAGE_KEYS = ("photo", "text", "context")
STAGE_NUMBER = {"photo": 1, "text": 2, "context": 3}
STAGE_TITLES = {"photo": "AI 생성 이미지 탐지", "text": "텍스트 사실 검증", "context": "이미지–텍스트 정합성"}

# 화면에 보여 줄 짧은 오류 문구 (Claude API 오류 이름 → 문구). 부모 이름으로도 찾는다
# (예: APITimeoutError → APIConnectionError, OverloadedError(529) → InternalServerError).
API_ERRORS = {
    "AuthenticationError": "API 키가 맞지 않아요.",
    "PermissionDeniedError": "이 API 키로는 쓸 수 없어요.",
    "RateLimitError": "요청이 많아요. 잠시 뒤 다시 해 주세요.",
    "APIConnectionError": "인터넷 연결을 확인해 주세요.",
    "APITimeoutError": "인터넷 연결을 확인해 주세요.",
    "InternalServerError": "Claude 서버가 바빠요. 잠시 뒤 다시 해 주세요.",
}


class StageError(Exception):
    """화면에 그대로 보여 줄 문구를 담은 오류 (예: API 키가 없어요)."""


def error_message(exc: BaseException) -> str:
    """오류 → 화면용 짧은 문구. 모르는 오류는 이름과 내용을 200자까지."""
    if isinstance(exc, StageError):
        return str(exc)
    if "credit balance" in str(exc).lower():
        return "API 크레딧이 부족해요."
    for cls in type(exc).__mro__:
        if cls.__name__ in API_ERRORS:
            return API_ERRORS[cls.__name__]
    return f"{type(exc).__name__}: {exc}"[:200]


# ---------------------------------------------------------------------------
# 모듈 (프로필의 "module" 이름으로 고른다)
# ---------------------------------------------------------------------------
class _Lazy:
    """무거운 모델은 처음 쓸 때 한 번만 불러온다 (여러 요청이 동시에 와도 한 번)."""

    def __init__(self, factory):
        self.factory, self.value, self.lock = factory, None, threading.Lock()

    def get(self):
        with self.lock:
            if self.value is None:
                self.value = self.factory()
            return self.value


class CommForPhoto:
    """1단계: Community Forensics 384. 256×256 조각의 AI 점수가 기준값 이상이면 AI 생성 사진.

    crop: center(가운데, Exp 4) | texture(무늬가 가장 많은 곳, Exp 5). 프로필 photo.crop으로 정한다.
    """
    name = "Community Forensics 384"

    def __init__(self, threshold: float, crop: str = "center", **_):
        from engine import photo
        if crop not in ("center", "texture"):
            raise ValueError(f"photo.crop은 center 또는 texture예요: {crop}")
        self.photo, self.threshold, self.crop = photo, threshold, crop
        self.model = _Lazy(photo.CommForDetector)

    def warm_up(self):
        self.model.get()

    def run(self, image, caption):
        crop, box = self.photo.crop_for_model(image, self.crop)
        score = self.model.get().score_normalized(crop)
        return {"status": "flag" if score >= self.threshold else "pass", "score": score,
                "threshold": self.threshold, "detail": {"crop": crop, "box": box}}


class ClaudeText:
    """2단계: Claude Haiku 5.5 + 웹 검색. 거짓일 확률이 기준값 이상이면 거짓 글."""
    name = "Claude Haiku 5.5 + 웹 검색"

    def __init__(self, threshold: float, api_key: str | None = None, client=None, translate: bool = True, **_):
        from engine import text
        self.text, self.threshold, self.translate = text, threshold, translate
        self.checker = None
        if client is not None or api_key:
            self.checker = text.ClaudeFactChecker(client=client, api_key=api_key)

    def warm_up(self):
        pass

    def run(self, image, caption):
        if self.checker is None:
            raise StageError("API 키가 없어요.")
        rec = self.checker.check(caption)
        if "error" in rec:
            return {"status": "error", "threshold": self.threshold, "error": rec["error"]}
        detail = {k: rec[k] for k in ("verdict", "reason", "sources", "queries", "searches")}
        flagged = self.text.is_false(rec["p_false"], self.threshold)
        return {"status": "flag" if flagged else "pass", "score": rec["p_false"], "threshold": self.threshold,
                "detail": detail}

    def followup(self, result: dict) -> dict | None:
        """판정 뒤에 따로 보내는 화면용 정보: 판단 이유의 한국어 번역 (판정에는 쓰지 않는다)."""
        reason = (result.get("detail") or {}).get("reason")
        if not (self.translate and reason and self.checker):
            return None
        korean = self.checker.translate(reason)
        return {"reason_ko": korean} if korean else None


class ClipContext:
    """3단계: CLIP ViT-L/14. 원본 사진과 글의 코사인 유사도가 기준값보다 낮으면 다른 사건.

    CLIP은 영어 글로 배운 모델이다 (평가 세트도 모두 영어). 한국어처럼 영어가 아닌 글은 그대로 넣으면
    맞는 짝도 유사도가 낮게 나와 '다른 사건'으로 잘못 걸리므로, Claude로 영어로 옮긴 글로 비교한다.
    """
    name = "CLIP ViT-L/14"

    def __init__(self, threshold: float, api_key: str | None = None, client=None, **_):
        from engine import context, text
        self.context, self.text, self.threshold = context, text, threshold
        self.model = _Lazy(context.ClipMatcher)
        self.translator = None
        if client is not None or api_key:
            self.translator = text.ClaudeFactChecker(client=client, api_key=api_key)

    def warm_up(self):
        self.model.get()

    def english_caption(self, caption: str) -> str | None:
        """영어 글이면 None (그대로 쓴다). 아니면 영어로 옮긴 글. 못 옮기면 StageError."""
        if not self.text.needs_english(caption):
            return None
        if self.translator is None:
            raise StageError("API 키가 없어 캡션을 영어로 번역하지 못했어요.")
        english = self.translator.to_english(caption)
        if not english:
            raise StageError("캡션을 영어로 번역하지 못했어요.")
        return english

    def run(self, image, caption):
        cos = self.model.get().cosine(image, caption)
        return {"status": "flag" if self.context.is_mismatch(cos, self.threshold) else "pass", "score": cos,
                "threshold": self.threshold, "detail": {}}


MODULES = {
    "photo": {"commfor384": CommForPhoto},
    "text": {"claude_web_search": ClaudeText},
    "context": {"clip_vitl14": ClipContext},
}


# ---------------------------------------------------------------------------
# 프로필
# ---------------------------------------------------------------------------
def load_profile(path: Path) -> dict:
    profile = json.loads(Path(path).read_text(encoding="utf-8"))
    for key in STAGE_KEYS:
        stage = profile.get(key)
        if not isinstance(stage, dict) or "module" not in stage:
            raise ValueError(f"프로필 {path}에 {key} 단계(module)가 없어요.")
        if not isinstance(stage.get("threshold"), (int, float)) or isinstance(stage.get("threshold"), bool):
            raise ValueError(f"프로필 {path}의 {key} 기준값(threshold)이 숫자가 아니에요.")
    return profile


def build_stages(profile: dict, **options) -> dict:
    stages = {}
    for key in STAGE_KEYS:
        conf = profile[key]
        cls = MODULES[key].get(conf["module"])
        if cls is None:
            raise ValueError(f"{key} 단계에 없는 모듈이에요: {conf['module']} (가능: {', '.join(MODULES[key])})")
        stages[key] = cls(**{**conf, **options})
    return stages


# ---------------------------------------------------------------------------
# 판정 흐름
# ---------------------------------------------------------------------------
def final_verdict(results: dict) -> dict:
    """단계 결과 → 최종 판정. 걸린 단계(caught_by)와 확인하지 못한 단계(unchecked)를 함께 알려 준다."""
    caught = [STAGE_NUMBER[k] for k in STAGE_KEYS if results.get(k, {}).get("status") == "flag"]
    unchecked = [STAGE_NUMBER[k] for k in STAGE_KEYS if results.get(k, {}).get("status") == "error"]
    if caught:
        verdict = "FALSE"
    elif unchecked:
        verdict = "UNKNOWN"
    else:
        verdict = "TRUE"
    return {"verdict": verdict, "caught_by": caught, "unchecked": unchecked}


class Pipeline:
    def __init__(self, profile: dict, stages: dict | None = None, **options):
        self.profile = profile
        self.stages = stages if stages is not None else build_stages(profile, **options)

    def _event(self, key: str, out: dict, started: float) -> dict:
        return {"event": "stage", "stage": STAGE_NUMBER[key], "key": key, "title": STAGE_TITLES[key],
                "model": getattr(self.stages[key], "name", self.profile[key]["module"]),
                "seconds": round(time.time() - started, 2), **out}

    def _error(self, key: str, exc: BaseException) -> dict:
        """그 단계만 '확인 못 함'. 화면에는 짧은 문구, 자세한 내용은 error_detail (마우스를 올리면 보인다)."""
        return {"status": "error", "threshold": self.profile[key]["threshold"], "error": error_message(exc),
                "error_detail": f"{type(exc).__name__}: {exc}"[:500]}

    def _run(self, key: str, image, caption) -> dict:
        started = time.time()
        try:
            out = self.stages[key].run(image, caption)
        except Exception as exc:  # 모델 파일·네트워크 문제 등: 그 단계만 '확인 못 함'으로 두고 계속한다
            out = self._error(key, exc)
        return self._event(key, out, started)

    def _context(self, image, caption: str, english_job) -> dict:
        """3단계. 영어가 아닌 글은 미리 영어로 옮겨 둔 글로 비교한다. 못 옮기면 '확인 못 함' (잘못 걸지 않게)."""
        if english_job is None:
            return self._run("context", image, caption)
        started = time.time()
        try:
            english = english_job.result(timeout=180)
        except (FutureTimeout, TimeoutError):
            return self._event("context", self._error(
                "context", StageError("캡션 영어 번역이 너무 오래 걸렸어요.")), started)
        except Exception as exc:
            return self._event("context", self._error("context", exc), started)
        if english is None:
            return self._run("context", image, caption)
        event = self._run("context", image, english)
        return {**event, "detail": {**(event.get("detail") or {}), "caption_en": english}}

    def analyze(self, image, caption: str):
        """단계가 끝날 때마다 결과를 하나씩 내보낸다 (화면이 단계별로 바로 그릴 수 있게).

        3단계에 넣을 영어 글(영어가 아닌 글일 때만)은 1·2단계와 동시에 미리 옮겨 둔다.
        판정에 쓰지 않는 추가 정보(followup, 예: 판단 이유 번역)는 최종 판정 뒤에 update로 따로 보낸다.
        """
        started = time.time()
        results, extras = {}, []
        with ThreadPoolExecutor(max_workers=4) as pool:
            jobs = {key: pool.submit(self._run, key, image, caption) for key in ("photo", "text")}
            english = getattr(self.stages["context"], "english_caption", None)
            english_job = pool.submit(english, caption) if english else None
            for key in ("photo", "text"):
                results[key] = jobs[key].result()
                follow = getattr(self.stages[key], "followup", None)
                if follow and results[key]["status"] in ("pass", "flag"):
                    extras.append((key, pool.submit(follow, results[key])))
                yield results[key]
            if all(results[k]["status"] == "pass" for k in ("photo", "text")):
                results["context"] = self._context(image, caption, english_job)
            else:
                results["context"] = {"event": "stage", "stage": 3, "key": "context",
                                      "title": STAGE_TITLES["context"],
                                      "model": getattr(self.stages["context"], "name", ""), "status": "skip",
                                      "threshold": self.profile["context"]["threshold"], "seconds": 0}
            yield results["context"]
            yield {"event": "final", **final_verdict(results), "seconds": round(time.time() - started, 2)}
            for key, job in extras:
                try:
                    detail = job.result(timeout=60)
                except Exception:  # 화면용 정보라 실패해도 판정은 그대로
                    detail = None
                if detail:
                    yield {"event": "update", "stage": STAGE_NUMBER[key], "key": key, "detail": detail}

    def warm_up(self):
        for stage in self.stages.values():
            if hasattr(stage, "warm_up"):
                stage.warm_up()


def image_data_url(img, quality: int = 90) -> str:
    """PIL 사진 → 화면에 바로 넣을 수 있는 data URL (JPEG)."""
    buf = io.BytesIO()
    img.convert("RGB").save(buf, format="JPEG", quality=quality)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def jsonable(event: dict) -> dict:
    """단계 결과를 JSON으로 보낼 수 있게 바꾼다 (사진은 data URL로)."""
    detail = event.get("detail")
    if isinstance(detail, dict) and detail.get("crop") is not None and not isinstance(detail["crop"], str):
        event = {**event, "detail": {**detail, "crop": image_data_url(detail["crop"])}}
    return event
