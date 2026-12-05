"""판정 흐름 (팀 실험 계획 PDF의 공통 아키텍처)과 설정 파일(프로필).

사진(1단계)과 글(2단계)을 보고, 둘 다 통과할 때만 맥락(3단계)을 본다.
하나라도 걸리면 FALSE, 셋 다 통과하면 TRUE, 확인하지 못한 단계가 있으면 판정 보류(UNKNOWN).
"""
from __future__ import annotations

import json

import pytest

from conftest import DEMO
from engine import pipeline


class FakeStage:
    def __init__(self, status, score=0.1, threshold=0.5, error=None, raises=None, followup=None):
        self.status, self.score, self.threshold, self.error, self.raises = status, score, threshold, error, raises
        self.calls = 0
        if followup is not None:
            self.followup = followup

    def run(self, image, caption):
        self.calls += 1
        if self.raises:
            raise self.raises
        out = {"status": self.status, "score": self.score, "threshold": self.threshold, "verdict": self.status}
        if self.error:
            out["error"] = self.error
        return out


def run(photo, text, context):
    pipe = pipeline.Pipeline(PROFILE, stages={"photo": photo, "text": text, "context": context})
    return list(pipe.analyze(image=object(), caption="caption"))


PROFILE = {"id": "test", "name": "테스트", "photo": {"module": "x", "threshold": 0.5},
           "text": {"module": "y", "threshold": 0.5}, "context": {"module": "z", "threshold": 0.2}}


def stages(events):
    return {e["stage"]: e for e in events if e["event"] == "stage"}


def final(events):
    return next(e for e in events if e["event"] == "final")


def test_all_pass_is_true_and_events_arrive_in_order():
    events = run(FakeStage("pass"), FakeStage("pass"), FakeStage("pass"))
    assert [e["event"] for e in events] == ["stage", "stage", "stage", "final"]
    assert [e["stage"] for e in events[:3]] == [1, 2, 3]
    assert final(events)["verdict"] == "TRUE"


def test_photo_flag_is_false_and_context_is_skipped():
    context = FakeStage("pass")
    events = run(FakeStage("flag"), FakeStage("pass"), context)
    assert final(events)["verdict"] == "FALSE"
    assert final(events)["caught_by"] == [1]
    assert stages(events)[3]["status"] == "skip" and context.calls == 0


def test_text_flag_is_false():
    events = run(FakeStage("pass"), FakeStage("flag"), FakeStage("pass"))
    assert final(events)["verdict"] == "FALSE" and final(events)["caught_by"] == [2]


def test_both_flags_are_reported():
    events = run(FakeStage("flag"), FakeStage("flag"), FakeStage("pass"))
    assert final(events)["caught_by"] == [1, 2]


def test_context_mismatch_is_false():
    events = run(FakeStage("pass"), FakeStage("pass"), FakeStage("flag"))
    assert final(events)["verdict"] == "FALSE" and final(events)["caught_by"] == [3]


def test_unchecked_text_gives_unknown_not_true():
    context = FakeStage("pass")
    events = run(FakeStage("pass"), FakeStage("error", error="API 키가 없어요"), context)
    assert final(events)["verdict"] == "UNKNOWN"
    assert stages(events)[3]["status"] == "skip" and context.calls == 0


def test_flag_wins_over_unchecked_stage():
    events = run(FakeStage("flag"), FakeStage("error", error="네트워크 오류"), FakeStage("pass"))
    assert final(events)["verdict"] == "FALSE" and final(events)["caught_by"] == [1]


def test_stage_exception_becomes_error_and_pipeline_finishes():
    events = run(FakeStage("pass", raises=RuntimeError("모델 파일 없음")), FakeStage("pass"), FakeStage("pass"))
    assert stages(events)[1]["status"] == "error" and "모델 파일 없음" in stages(events)[1]["error"]
    assert final(events)["verdict"] == "UNKNOWN"


def test_stage_events_carry_profile_thresholds_and_titles():
    events = run(FakeStage("pass"), FakeStage("pass"), FakeStage("pass"))
    first = stages(events)[1]
    assert first["title"] == pipeline.STAGE_TITLES["photo"] and first["key"] == "photo"
    assert "seconds" in first


def test_load_profile_reads_thresholds(tmp_path):
    path = tmp_path / "p.json"
    path.write_text(json.dumps(PROFILE), encoding="utf-8")
    assert pipeline.load_profile(path)["context"]["threshold"] == 0.2


@pytest.mark.parametrize("broken", [
    {k: v for k, v in PROFILE.items() if k != "text"},
    {**PROFILE, "photo": {"module": "x"}},
    {**PROFILE, "context": {"module": "z", "threshold": "높음"}},
])
def test_load_profile_rejects_missing_or_bad_values(tmp_path, broken):
    path = tmp_path / "p.json"
    path.write_text(json.dumps(broken), encoding="utf-8")
    with pytest.raises(ValueError):
        pipeline.load_profile(path)


def test_shipped_exp4_profile_has_the_evaluated_thresholds():
    """평가 기준값: CommFor 0.000294998754 (정규화 validation), 글 0.5, CLIP 0.236 (통일 validation)."""
    p = pipeline.load_profile(DEMO / "profiles" / "exp4.json")
    assert p["photo"] == {**p["photo"], "module": "commfor384", "threshold": 0.000294998754}
    assert p["text"]["module"] == "claude_web_search" and p["text"]["threshold"] == 0.5
    assert p["context"]["module"] == "clip_vitl14" and p["context"]["threshold"] == 0.236
    assert set(pipeline.MODULES["photo"]) >= {"commfor384"}


def test_shipped_exp5_profile_uses_the_texture_crop_and_its_own_threshold():
    """Exp 5: 무늬 조각 기준값 0.000292246973937 (validation), 평가 파일의 Exp 5 칸, 나머지는 Exp 4와 같다."""
    p5 = pipeline.load_profile(DEMO / "profiles" / "exp5.json")
    p4 = pipeline.load_profile(DEMO / "profiles" / "exp4.json")
    assert p5["photo"]["crop"] == "texture" and p5["photo"]["threshold"] == 0.000292246973937
    assert p5["evaluation"] == {"photo_column": "image_commfor_texture", "final_column": "exp5"}
    assert p5["text"] == p4["text"] and p5["context"] == p4["context"]
    assert p5["metrics"]["false_f1"] > p4["metrics"]["false_f1"]


def test_app_starts_with_exp5_by_default():
    import inspect

    import app
    assert inspect.signature(app.create_app).parameters["profile"].default == "exp5"


def test_unknown_module_name_is_a_clear_error():
    with pytest.raises(ValueError, match="없는 모듈"):
        pipeline.build_stages({**PROFILE, "photo": {"module": "nope", "threshold": 0.5}})


def test_followup_detail_arrives_after_the_final_verdict():
    """2단계 이유 번역처럼 판정과 상관없는 추가 정보는 최종 판정을 막지 않고 뒤에 따로 보낸다."""
    text = FakeStage("pass", followup=lambda result: {"reason_ko": "번역"})
    events = run(FakeStage("pass"), text, FakeStage("pass"))
    assert [e["event"] for e in events] == ["stage", "stage", "stage", "final", "update"]
    assert events[-1] == {"event": "update", "stage": 2, "key": "text", "detail": {"reason_ko": "번역"}}


def test_failed_or_empty_followup_sends_nothing():
    def boom(result):
        raise RuntimeError("번역 실패")
    events = run(FakeStage("pass", followup=boom), FakeStage("pass", followup=lambda r: None), FakeStage("pass"))
    assert [e["event"] for e in events] == ["stage", "stage", "stage", "final"]


def test_followup_is_not_asked_for_unchecked_stage():
    asked = []
    text = FakeStage("error", error="API 키 없음", followup=lambda r: asked.append(r) or {"x": 1})
    events = run(FakeStage("pass"), text, FakeStage("pass"))
    assert asked == [] and events[-1]["event"] == "final"


def test_claude_text_stage_does_not_wait_for_translation():
    """ClaudeText.run은 판정만 하고, 번역은 followup에서 따로 한다."""
    class Checker:
        def check(self, caption):
            return {"verdict": "TRUE", "p_false": 0.1, "reason": "Confirmed.", "sources": [], "queries": [],
                    "searches": 1}

        def translate(self, sentence):
            return "확인됐어요."
    stage = pipeline.ClaudeText(threshold=0.5)
    stage.checker = Checker()
    result = stage.run(None, "caption")
    assert result["status"] == "pass" and "reason_ko" not in result["detail"]
    assert stage.followup(result) == {"reason_ko": "확인됐어요."}


def test_commfor_stage_crops_as_the_profile_says_and_reports_the_box():
    """프로필 photo.crop: 없으면 가운데(Exp 4), texture면 무늬가 가장 많은 곳(Exp 5). 고른 자리는 화면에 보낸다."""
    import types

    import numpy as np
    from PIL import Image

    class FakeModel:
        def score_normalized(self, img):
            assert img.size == (256, 256)
            return 0.9

    rgb = np.full((480, 900, 3), 120, dtype=np.uint8)
    rgb[200:456, 520:776] = np.random.default_rng(2).integers(0, 256, (256, 256, 3), dtype=np.uint8)
    for conf, mode in (({}, "center"), ({"crop": "texture"}, "texture")):
        stage = pipeline.build_stages({**PROFILE, "photo": {"module": "commfor384", "threshold": 0.5, **conf},
                                       "text": {"module": "claude_web_search", "threshold": 0.5},
                                       "context": {"module": "clip_vitl14", "threshold": 0.2}})["photo"]
        stage.model = types.SimpleNamespace(get=FakeModel)
        out = stage.run(Image.fromarray(rgb), "caption")
        assert out["status"] == "flag" and out["detail"]["box"]["mode"] == mode
        assert (out["detail"]["box"]["left"] == (900 - 256) // 2) == (mode == "center")
