#!/usr/bin/env python3
"""시연용 뉴스 진위 판별기 (딥러닝 6팀).

사진과 글(사진 설명)을 넣으면 팀 공통 아키텍처대로 판정한다.
    1단계 사진 진위 + 2단계 글 사실 확인 → 둘 다 통과하면 3단계 사진–글 맥락 → 최종 TRUE/FALSE
화면에서 단계별 결과와 Baseline(Qwen) 비교를 보여 준다. 자세한 사용법은 demo/README.md.

실행 (저장소 맨 위 폴더에서):
    pip install -r demo/requirements.txt
    python demo/app.py                              # 브라우저가 열린다 (http://127.0.0.1:8765)
    python demo/app.py --key-file 키파일경로.txt      # API 키를 파일에서 읽기 (또는 ANTHROPIC_API_KEY)
    python demo/app.py --profile exp4               # 다른 판별 모델로 켜기 (기본 exp5, demo/profiles/<이름>.json)
"""
from __future__ import annotations

import argparse
import base64
import binascii
import io
import json
import os
import sys
import threading
import webbrowser
from pathlib import Path
from typing import Optional

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(0, str(HERE))

from fastapi import FastAPI, HTTPException  # noqa: E402
from fastapi.responses import FileResponse, StreamingResponse  # noqa: E402
from fastapi.staticfiles import StaticFiles  # noqa: E402
from PIL import Image, ImageOps, UnidentifiedImageError  # noqa: E402
from pydantic import BaseModel  # noqa: E402

from engine import pipeline as engine  # noqa: E402

STATIC = HERE / "static"
PROFILES = HERE / "profiles"
MAX_CAPTION = 3000
MAX_IMAGE_BYTES = 20 * 1024 * 1024
MIN_SIDE = 32              # 이보다 작으면 사진에 판별할 내용이 없다
MAX_RATIO = 20             # 1단계는 짧은 변을 256으로 늘린 뒤 자르는데, 너무 길쭉하면 늘린 사진이 너무 커진다
MAX_PIXELS = 50_000_000    # 1단계 무늬 찾기가 화소당 약 44바이트를 쓴다 (5,000만 화소 ≈ 2.2GB)
PACK_HINT = ("예시 묶음이 없어요. 받은 예시 묶음을 data/demo/ 에 풀거나, "
             "python demo/prepare_examples.py 로 만들어 주세요 (demo/README.md 참고).")


class AnalyzeRequest(BaseModel):
    image: Optional[str] = None       # data URL (data:image/...;base64,...)
    caption: Optional[str] = None
    example_id: Optional[str] = None  # 예시를 실시간으로 다시 돌릴 때


def decode_image(data_url: str | None) -> Image.Image:
    if not data_url:
        raise HTTPException(400, "사진을 넣어 주세요.")
    payload = data_url.split(",", 1)[1] if data_url.startswith("data:") else data_url
    if len(payload) * 3 // 4 > MAX_IMAGE_BYTES:
        raise HTTPException(400, "사진이 너무 커요 (20MB 이하로 넣어 주세요).")
    try:
        raw = base64.b64decode(payload, validate=False)
        with Image.open(io.BytesIO(raw)) as im:
            w, h = im.size
            if w * h > MAX_PIXELS:
                raise HTTPException(400, f"사진이 너무 커요 ({MAX_PIXELS // 10_000:,}만 화소 이하로 넣어 주세요).")
            im.load()
            image = ImageOps.exif_transpose(im).convert("RGB")
    except (binascii.Error, UnidentifiedImageError, Image.DecompressionBombError, OSError, ValueError):
        raise HTTPException(400, "사진을 읽지 못했어요. JPG나 PNG 사진을 넣어 주세요.")
    short, long = sorted(image.size)
    if short < MIN_SIDE:
        raise HTTPException(400, f"사진이 너무 작아요 ({MIN_SIDE}px 이상으로 넣어 주세요).")
    if long > MAX_RATIO * short:
        raise HTTPException(400, f"사진이 너무 길쭉해요 (가로세로 {MAX_RATIO}:1 이하로 넣어 주세요).")
    return image


def load_pack(data_dir: Path, profile_id: str) -> tuple[Path, list[dict]]:
    pack = Path(data_dir) / "demo" / profile_id
    path = pack / "examples.json"
    if not path.exists():
        return pack, []
    return pack, json.loads(path.read_text(encoding="utf-8")).get("examples", [])


def public_profile(profile: dict) -> dict:
    out = dict(profile)
    for key in engine.STAGE_KEYS:
        cls = engine.MODULES[key].get(profile[key]["module"])
        out[key] = {**profile[key], "model": getattr(cls, "name", profile[key]["module"])}
    return out


def create_app(profile: str = "exp5", data_dir: Path | None = None, pipeline=None, api_key: str | None = None,
               warm: bool = False) -> FastAPI:
    """pipeline을 넘기면 그걸 쓴다 (테스트용). 없으면 프로필대로 만든다 (모델은 처음 쓸 때 불러온다)."""
    profile_path = PROFILES / f"{profile}.json"
    if not profile_path.exists():
        names = ", ".join(sorted(p.stem for p in PROFILES.glob("*.json") if p.stem != "baseline"))
        raise SystemExit(f"프로필이 없어요: {profile_path} (있는 프로필: {names})")
    prof = engine.load_profile(profile_path)
    baseline = json.loads((PROFILES / "baseline.json").read_text(encoding="utf-8"))
    pack_dir, examples = load_pack(data_dir or REPO / "data", prof["id"])
    by_id = {e["id"]: e for e in examples}
    pipe = pipeline or engine.Pipeline(prof, api_key=api_key)
    state = {"models_ready": not warm, "models_error": None}

    if warm:
        def warm_up():
            try:
                pipe.warm_up()
                state["models_ready"] = True
            except Exception as exc:  # 모델을 못 받으면 화면에 알려 준다
                state["models_error"] = f"{type(exc).__name__}: {exc}"
        threading.Thread(target=warm_up, daemon=True).start()

    app = FastAPI(title="뉴스 진위 판별 시연", docs_url=None, redoc_url=None)
    app.mount("/static", StaticFiles(directory=STATIC), name="static")

    @app.get("/")
    def index():
        return FileResponse(STATIC / "index.html", headers={"Cache-Control": "no-store"})

    @app.get("/pack/{path:path}")
    def pack_file(path: str):
        target = (pack_dir / path).resolve()
        if not target.is_relative_to(pack_dir.resolve()) or not target.is_file():
            raise HTTPException(404, "파일이 없어요.")
        return FileResponse(target)

    @app.get("/api/config")
    def config():
        return {"profile": public_profile(prof), "baseline": baseline, "examples": len(examples),
                "live": {"api_key": bool(api_key), "models_ready": state["models_ready"],
                         "models_error": state["models_error"]}}

    @app.get("/api/examples")
    def list_examples():
        items = [{**e, "image_url": f"/pack/{e['image']}"} for e in examples]
        return {"examples": items, "hint": "" if examples else PACK_HINT}

    @app.post("/api/analyze")
    def analyze(req: AnalyzeRequest):
        if req.example_id is not None:
            example = by_id.get(req.example_id)
            if example is None:
                raise HTTPException(400, "그런 예시가 없어요.")
            with Image.open(pack_dir / example["image"]) as im:
                image = im.convert("RGB")
            caption = example["caption"]
        else:
            caption = " ".join((req.caption or "").split())
            if not caption:
                raise HTTPException(400, "캡션을 넣어 주세요.")
            if len(caption) > MAX_CAPTION:
                raise HTTPException(400, f"캡션이 너무 길어요 ({MAX_CAPTION}자 이하로 넣어 주세요).")
            image = decode_image(req.image)

        def stream():
            for event in pipe.analyze(image, caption):
                yield json.dumps(engine.jsonable(event), ensure_ascii=False) + "\n"

        return StreamingResponse(stream(), media_type="application/x-ndjson",
                                 headers={"Cache-Control": "no-store", "X-Accel-Buffering": "no"})

    return app


def read_key(path: str | None) -> str | None:
    if path:
        key = Path(path).read_text(encoding="utf-8-sig").strip()  # utf-8-sig: 메모장 BOM이 붙어도 키만 남긴다
        if not key:
            raise SystemExit(f"API 키 파일이 비어 있어요: {path}")
        return key
    return os.environ.get("ANTHROPIC_API_KEY") or None


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="시연용 뉴스 진위 판별기")
    parser.add_argument("--profile", default="exp5", help="demo/profiles/<이름>.json (기본: exp5)")
    parser.add_argument("--data", default=str(REPO / "data"), help="예시 묶음이 있는 data 폴더")
    parser.add_argument("--key-file", default=None, help="Anthropic API 키가 들어 있는 텍스트 파일")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--no-browser", action="store_true", help="브라우저를 자동으로 열지 않기")
    args = parser.parse_args(argv)

    import uvicorn
    key = read_key(args.key_file)
    application = create_app(args.profile, Path(args.data), api_key=key, warm=True)
    url = f"http://{args.host}:{args.port}"
    print(f"시연 화면: {url}  (끝내려면 Ctrl+C)", flush=True)
    if not key:
        print("참고: API 키가 없어 2단계(텍스트 사실 검증)는 '확인 불가'로 나와요. 예시는 그대로 볼 수 있어요.", flush=True)
    if not args.no_browser:
        threading.Timer(1.5, webbrowser.open, args=(url,)).start()
    uvicorn.run(application, host=args.host, port=args.port, log_level="warning")
    return 0


if __name__ == "__main__":
    sys.exit(main())
