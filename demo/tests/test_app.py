"""시연 서버: 설정·예시·사진 제공, 판별 결과를 단계별로 흘려보내기 (NDJSON)."""
from __future__ import annotations

import base64
import io
import json

import pytest
from fastapi.testclient import TestClient
from PIL import Image

import app as demo_app
from conftest import DEMO


class FakePipeline:
    """모델 없이 판정 흐름만 흉내 낸다."""

    def __init__(self):
        self.seen = []

    def analyze(self, image, caption):
        self.seen.append((image.size, caption))
        yield {"event": "stage", "stage": 1, "key": "photo", "status": "pass", "score": 0.0001, "threshold": 0.0003,
               "detail": {"crop": Image.new("RGB", (256, 256))}}
        yield {"event": "stage", "stage": 2, "key": "text", "status": "pass", "score": 0.1, "threshold": 0.5,
               "detail": {}}
        yield {"event": "stage", "stage": 3, "key": "context", "status": "pass", "score": 0.3, "threshold": 0.236}
        yield {"event": "final", "verdict": "TRUE", "caught_by": [], "unchecked": []}

    def warm_up(self):
        pass


def png_data_url(w=320, h=240) -> str:
    buf = io.BytesIO()
    Image.new("RGB", (w, h), "green").save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


@pytest.fixture
def pack(tmp_path):
    out = tmp_path / "demo" / "exp4"
    (out / "images").mkdir(parents=True)
    Image.new("RGB", (300, 200), "red").save(out / "images" / "ex-1.jpg")
    example = {"id": "ex-1", "kind": "TT", "caption": "A caption.", "image": "images/ex-1.jpg", "truth": "TRUE",
               "baseline": {"prediction": "FALSE"}, "result": [{"event": "final", "verdict": "TRUE"}]}
    (out / "examples.json").write_text(json.dumps({"profile": "exp4", "examples": [example]}), encoding="utf-8")
    return tmp_path


@pytest.fixture
def client(pack):
    fake = FakePipeline()
    application = demo_app.create_app(profile="exp4", data_dir=pack, pipeline=fake, api_key="test-key")
    c = TestClient(application)
    c.fake = fake
    return c


def read_events(resp):
    return [json.loads(line) for line in resp.text.splitlines() if line.strip()]


def test_index_page_is_served(client):
    resp = client.get("/")
    assert resp.status_code == 200 and "<html" in resp.text.lower()


def test_config_has_profile_baseline_and_readiness(client):
    conf = client.get("/api/config").json()
    assert conf["profile"]["id"] == "exp4" and conf["profile"]["context"]["threshold"] == 0.236
    assert conf["baseline"]["metrics"]["accuracy"] == pytest.approx(79.60)
    assert conf["live"]["api_key"] is True
    assert conf["examples"] == 1


def test_examples_and_their_photos(client):
    examples = client.get("/api/examples").json()["examples"]
    assert examples[0]["id"] == "ex-1" and examples[0]["image_url"].endswith("ex-1.jpg")
    assert client.get(examples[0]["image_url"]).status_code == 200


def test_example_photo_path_cannot_escape_the_pack(client):
    assert client.get("/pack/../../etc/passwd").status_code in (400, 404)
    assert client.get("/pack/%2e%2e/%2e%2e/secret.txt").status_code in (400, 404)


def test_missing_pack_gives_empty_list_with_hint(tmp_path):
    application = demo_app.create_app(profile="exp4", data_dir=tmp_path, pipeline=FakePipeline())
    body = TestClient(application).get("/api/examples").json()
    assert body["examples"] == [] and "prepare_examples" in body["hint"]


def test_analyze_streams_stages_then_final(client):
    resp = client.post("/api/analyze", json={"image": png_data_url(), "caption": "  A protest in Athens.  "})
    assert resp.status_code == 200 and resp.headers["content-type"].startswith("application/x-ndjson")
    events = read_events(resp)
    assert [e["event"] for e in events] == ["stage", "stage", "stage", "final"]
    assert events[0]["detail"]["crop"].startswith("data:image/jpeg;base64,")
    assert client.fake.seen == [((320, 240), "A protest in Athens.")]


def test_analyze_can_rerun_an_example_live(client):
    events = read_events(client.post("/api/analyze", json={"example_id": "ex-1"}))
    assert events[-1]["verdict"] == "TRUE"
    assert client.fake.seen == [((300, 200), "A caption.")]


@pytest.mark.parametrize("body, message", [
    ({"image": png_data_url(), "caption": "   "}, "캡션"),
    ({"image": "data:image/png;base64,not-an-image", "caption": "x"}, "사진"),
    ({"caption": "x"}, "사진"),
    ({"example_id": "nope"}, "예시"),
])
def test_analyze_rejects_bad_input_with_a_clear_message(client, body, message):
    resp = client.post("/api/analyze", json=body)
    assert resp.status_code == 400 and message in resp.json()["detail"]


def test_analyze_rejects_huge_caption(client):
    resp = client.post("/api/analyze", json={"image": png_data_url(), "caption": "a" * 3001})
    assert resp.status_code == 400


def test_profile_file_must_exist(tmp_path):
    with pytest.raises(SystemExit):
        demo_app.create_app(profile="없는프로필", data_dir=tmp_path, pipeline=FakePipeline())


def test_shipped_static_files_exist():
    for name in ("index.html", "app.css", "app.js", "fonts/WantedSansVariable.woff2"):
        assert (DEMO / "static" / name).exists(), name


@pytest.mark.parametrize("size, message", [((20, 20), "작아요"), ((2100, 100), "길쭉")])
def test_analyze_rejects_photos_the_models_cannot_use(client, size, message):
    """너무 작거나 길쭉한 사진은 모델에 넣기 전에 짧은 문구로 돌려보낸다 (자르기 전에 늘리면 메모리가 폭발한다)."""
    resp = client.post("/api/analyze", json={"image": png_data_url(*size), "caption": "x"})
    assert resp.status_code == 400 and message in resp.json()["detail"]
    assert client.fake.seen == []


def test_analyze_rejects_photos_with_too_many_pixels(client, monkeypatch):
    monkeypatch.setattr(demo_app, "MAX_PIXELS", 1000)
    resp = client.post("/api/analyze", json={"image": png_data_url(), "caption": "x"})
    assert resp.status_code == 400 and "커요" in resp.json()["detail"]


def test_read_key_ignores_bom_and_newline(tmp_path):
    """메모장에서 'UTF-8 (BOM)'으로 저장한 키 파일도 키만 읽는다 (BOM이 붙으면 API 인증이 실패한다)."""
    f = tmp_path / "key.txt"
    f.write_bytes("\ufeffsk-ant-test-123\r\n".encode("utf-8"))
    assert demo_app.read_key(str(f)) == "sk-ant-test-123"
