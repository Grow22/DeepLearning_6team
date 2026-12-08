"""2단계 글 모듈: 평가와 같은 프롬프트·판정 규칙, 근거 링크 정리, 이어 받기(pause_turn)."""
from __future__ import annotations

import sys
from types import SimpleNamespace as NS

import pytest

from conftest import REPO
from engine import text


def test_system_prompt_is_exactly_the_evaluated_one():
    """평가(factcheck.py)와 글자 하나까지 같은 지시문을 써야 평가 성능이 그대로 적용된다."""
    sys.path.insert(0, str(REPO / "results" / "장성준"))
    import factcheck

    assert text.SYSTEM == factcheck.SYSTEM
    assert text.MODEL == factcheck.MODEL
    assert text.MAX_SEARCHES == factcheck.MAX_SEARCHES


def test_parse_verdict_reads_the_last_json_line():
    answer = 'I searched.\n{"verdict": "FALSE", "p_false": 0.9, "reason": "The date is wrong."}'
    assert text.parse_verdict(answer) == {"verdict": "FALSE", "p_false": 0.9, "reason": "The date is wrong."}


def test_parse_verdict_survives_quotes_inside_reason():
    answer = '{"verdict": "TRUE", "p_false": 0.05, "reason": "Sources say "Obama" spoke."}'
    got = text.parse_verdict(answer)
    assert got["verdict"] == "TRUE" and got["p_false"] == 0.05 and "Obama" in got["reason"]


def test_parse_verdict_returns_none_without_json():
    assert text.parse_verdict("no verdict here") is None


@pytest.mark.parametrize("p_false, flagged", [(0.5, True), (0.49, False), (0.97, True)])
def test_false_rule_is_p_false_at_least_threshold(p_false, flagged):
    assert text.is_false(p_false, 0.5) is flagged


def _usage(searches=1):
    return NS(input_tokens=100, output_tokens=50, cache_creation_input_tokens=0, cache_read_input_tokens=0,
              server_tool_use=NS(web_search_requests=searches))


def _response(content, stop="end_turn", searches=1):
    return NS(content=content, stop_reason=stop, usage=_usage(searches))


class FakeClient:
    def __init__(self, responses):
        self.responses, self.calls = list(responses), []
        self.messages = NS(create=self._create)

    def _create(self, **kwargs):
        self.calls.append(kwargs)
        return self.responses.pop(0)


def test_check_collects_verdict_sources_and_queries():
    results = [NS(url="https://bbc.com/a", title="BBC story"), NS(url="https://cnn.com/b", title="CNN story")]
    content = [
        NS(type="server_tool_use", input={"query": "protest Athens police"}),
        NS(type="web_search_tool_result", content=results),
        NS(type="text", text="The BBC confirms it.", citations=[NS(url="https://bbc.com/a", title="BBC story",
                                                                   cited_text="police protested")]),
        NS(type="text", text='{"verdict": "TRUE", "p_false": 0.1, "reason": "BBC confirms the protest."}',
           citations=None),
    ]
    client = FakeClient([_response(content)])
    got = text.ClaudeFactChecker(client=client).check("Police protested in Athens.")
    assert got["verdict"] == "TRUE" and got["p_false"] == 0.1 and got["reason"] == "BBC confirms the protest."
    assert got["queries"] == ["protest Athens police"] and got["searches"] == 1
    # 인용한 출처가 먼저, 그다음 검색 결과 (중복 없이)
    assert [s["url"] for s in got["sources"]] == ["https://bbc.com/a", "https://cnn.com/b"]
    call = client.calls[0]
    assert call["system"] == text.SYSTEM and call["model"] == text.MODEL
    assert call["tools"][0]["max_uses"] == text.MAX_SEARCHES
    assert call["messages"] == [{"role": "user", "content": "Caption: Police protested in Athens."}]


def test_check_continues_after_pause_turn():
    first = _response([NS(type="server_tool_use", input={"query": "q1"})], stop="pause_turn")
    second = _response([NS(type="text", text='{"verdict": "FALSE", "p_false": 0.8, "reason": "Wrong place."}',
                           citations=None)])
    client = FakeClient([first, second])
    got = text.ClaudeFactChecker(client=client).check("caption")
    assert got["verdict"] == "FALSE" and len(client.calls) == 2
    assert client.calls[1]["messages"][-1]["role"] == "assistant"


def test_check_reports_unreadable_answer_as_error():
    client = FakeClient([_response([NS(type="text", text="I am not sure.", citations=None)])])
    got = text.ClaudeFactChecker(client=client).check("caption")
    assert "error" in got and got.get("verdict") is None


def test_translate_returns_the_tagged_korean_text():
    client = FakeClient([_response([NS(type="thinking", thinking="..."),
                                    NS(type="text", text="번역이에요.\n<ko> BBC가 시위를 확인했어요. </ko>", citations=None)],
                                   searches=0)])
    assert text.ClaudeFactChecker(client=client).translate("BBC confirms the protest.") == "BBC가 시위를 확인했어요."
    call = client.calls[0]
    assert "tools" not in call and call["system"] == text.TRANSLATE_SYSTEM
    # 하이쿠 5.5는 답하기 전에 생각(thinking)을 하므로 토큰을 넉넉히 준다
    assert call["max_tokens"] >= 1500


def test_translate_gives_up_on_cut_off_answer():
    """토큰이 모자라 잘린 번역은 쓰지 않는다 (화면은 영어 원문을 보여 준다)."""
    cut = _response([NS(type="text", text="<ko>2010년 AP통신 사진에는 에이야", citations=None)], stop="max_tokens", searches=0)
    assert text.ClaudeFactChecker(client=FakeClient([cut])).translate("A long sentence.") == ""


def test_translate_ignores_answer_without_tags():
    """번역 말고 다른 말(메모·고민)이 섞이면 쓰지 않는다."""
    odd = _response([NS(type="text", text="Wait, let me fix that. 라파엘 나달은 졌어요.", citations=None)], searches=0)
    assert text.ClaudeFactChecker(client=FakeClient([odd])).translate("Nadal lost.") == ""


@pytest.mark.parametrize("caption, needed", [
    ("Rafael Nadal won the US Open final against Daniil Medvedev.", False),
    ("Pelé scored in São Paulo — “a classic”, 2–1.", False),
    ("라파엘 나달이 US 오픈 결승에서 우승했다.", True),
    ("Nadal 우승", True),
    ("Путин выступил в Москве", True),
    ("", False),
])
def test_needs_english_only_when_the_caption_has_non_latin_letters(caption, needed):
    """CLIP(3단계)은 영어 글로 배운 모델이라, 라틴 문자가 아닌 글자가 있으면 영어로 옮겨서 비교한다."""
    assert text.needs_english(caption) is needed


def test_to_english_returns_the_tagged_english_text():
    client = FakeClient([_response([NS(type="thinking", thinking="..."),
                                    NS(type="text", text="Sure.\n<en> Rafael Nadal won the final. </en>",
                                       citations=None)], searches=0)])
    got = text.ClaudeFactChecker(client=client).to_english("라파엘 나달이 결승에서 이겼다.")
    assert got == "Rafael Nadal won the final."
    call = client.calls[0]
    assert "tools" not in call and call["system"] == text.ENGLISH_SYSTEM and call["max_tokens"] >= 1500
    assert call["messages"] == [{"role": "user", "content": "라파엘 나달이 결승에서 이겼다."}]


@pytest.mark.parametrize("answer, stop", [
    ("<en>Rafael Nadal won the", "max_tokens"),
    ("Rafael Nadal won the final.", "end_turn"),
])
def test_to_english_gives_up_on_cut_off_or_untagged_answer(answer, stop):
    resp = _response([NS(type="text", text=answer, citations=None)], stop=stop, searches=0)
    assert text.ClaudeFactChecker(client=FakeClient([resp])).to_english("나달이 이겼다.") == ""


def test_live_client_gives_up_instead_of_hanging(monkeypatch):
    """시연 중 네트워크가 멈춰도 오래 붙잡혀 있지 않게 (라이브러리 기본은 10분)."""
    anthropic = pytest.importorskip("anthropic")
    seen = {}
    monkeypatch.setattr(anthropic, "Anthropic", lambda **kw: seen.update(kw) or object())
    text.ClaudeFactChecker(api_key="sk-ant-test")
    assert seen["api_key"] == "sk-ant-test" and 0 < seen["timeout"] <= 120
