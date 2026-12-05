#!/usr/bin/env python3
"""시연 예시 묶음 만들기 → data/demo/<프로필>/examples.json + images/

예시 문항은 demo/examples.json에 문항 번호만 적어 둔다. 사진·글은 라이선스 표시가 없어 깃에 올리지 않으므로,
이 스크립트가 팀 데이터(data/ai_photos)에서 사진을 복사하고 단계별 결과를 붙여 data/demo/ 아래에 묶는다.
(data/ 폴더는 깃에 올라가지 않는다.)

단계별 결과를 만드는 방법은 두 가지:
  평가 결과로 (기본)          통일 평가 때 저장한 점수·판정·근거로 다시 세운다. 발표 수치와 똑같은 결과이고,
                             최종 판정이 평가와 다르면 멈춘다. 평가 파일에서 볼 칸은 프로필의 evaluation
                             (photo_column, final_column; 없으면 Exp 4 칸)이고, 1단계 조각은 프로필의 photo.crop대로
                             원본 사진에서 다시 잘라 평가 때 고른 자리(점수 파일의 left·top)와 같은지 확인한다.
  --live                     지금 프로필의 모델을 실제로 돌린다 (프로필을 바꿨을 때). 글 확인에 API 비용이 든다.

실행 (저장소 맨 위 폴더에서):
    python demo/prepare_examples.py --profile exp5 \\
        --predictions reports/data/unified_predictions.csv \\
        --commfor results/장성준/commfor384_texture_scores.csv \\
        --factcheck data/factcheck/claude-haiku-5-5-test.jsonl \\
        --baseline reports/qwen3-vl-fp16-baseline/predictions.csv
    python demo/prepare_examples.py --live --profile 다른프로필 --baseline …
--translate를 붙이면 화면에 보여 줄 한국어(글 번역, 판단 이유 번역)도 만든다 (ANTHROPIC_API_KEY 필요, 몇 센트).
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
import sys
from pathlib import Path
from urllib.parse import urlparse

from PIL import Image

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(0, str(HERE))
from engine import photo as photo_engine  # noqa: E402
from engine import pipeline  # noqa: E402

SOURCE = {"test1_nyt_mj": "NYT", "test2_bbc_dalle": "BBC", "test3_cnn_dalle": "CNN",
          "test4_bbc_sdxl": "BBC", "test5_cnn_sdxl": "CNN"}
MAX_SOURCES = 3


def read_csv(path: Path) -> list[dict]:
    with open(path, newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def domain(url: str) -> str:
    host = urlparse(url).netloc
    return host[4:] if host.startswith("www.") else host


def sources_from(record: dict) -> list[dict]:
    """인용한 출처가 먼저, 그다음 검색 결과. 같은 주소는 한 번만."""
    out, seen = [], set()
    for s in list(record.get("citations") or []) + [{"url": u} for u in record.get("urls") or []]:
        url = s.get("url")
        if url and url not in seen:
            seen.add(url)
            out.append({"url": url, "title": s.get("title") or domain(url)})
    return out[:MAX_SOURCES]


def model_name(profile: dict, key: str) -> str:
    cls = pipeline.MODULES[key].get(profile[key]["module"])
    return getattr(cls, "name", profile[key]["module"])


def stage_event(profile: dict, key: str, status: str, score=None, detail=None) -> dict:
    return {"event": "stage", "stage": pipeline.STAGE_NUMBER[key], "key": key, "title": pipeline.STAGE_TITLES[key],
            "model": model_name(profile, key), "status": status, "score": score,
            "threshold": profile[key]["threshold"], "detail": detail or {}, "seconds": None}


def copy_photo(photos: Path, item: dict, out: Path) -> str:
    src = photos / item["image_path"]
    rel = f"images/{item['item_id']}{src.suffix.lower()}"
    (out / "images").mkdir(parents=True, exist_ok=True)
    shutil.copyfile(src, out / rel)
    return rel


def base_entry(entry: dict, item: dict, baseline: dict, rel_image: str) -> dict:
    b = baseline.get(item["item_id"], {})
    return {"id": item["item_id"], "kind": entry["kind"], "split": item["split"],
            "source": SOURCE.get(item["split"], ""), "caption": " ".join(item["text"].split()), "image": rel_image,
            "truth": item["label"], "baseline": {"prediction": b.get("prediction"), "raw": b.get("raw_output")}}


def build_from_evaluation(entries, profile, photos, predictions, commfor, factcheck, baseline_csv, out,
                          translate=None) -> list[dict]:
    """평가 때 저장한 결과로 예시마다 단계 결과를 다시 세운다 (최종 판정이 평가와 같은지 확인)."""
    photos, out = Path(photos), Path(out)
    items = {r["item_id"]: r for r in read_csv(photos / "unified_test.csv")}
    preds = {r["item_id"]: r for r in read_csv(Path(predictions))}
    score_rows = read_csv(Path(commfor))
    scores = {r["image_id"]: float(r["score"]) for r in score_rows}
    boxes = {r["image_id"]: (int(r["left"]), int(r["top"])) for r in score_rows if r.get("left") not in (None, "")}
    ev = profile.get("evaluation", {})
    photo_col, final_col = ev.get("photo_column", "image_commfor"), ev.get("final_column", "exp4")
    crop_mode = profile["photo"].get("crop", "center")
    facts = {}
    for line in Path(factcheck).read_text(encoding="utf-8").splitlines():
        if line.strip():
            rec = json.loads(line)
            facts[rec["id"]] = rec
    baseline = {r["item_id"]: r for r in read_csv(Path(baseline_csv))} if baseline_csv else {}
    t_photo, t_text, t_ctx = (profile[k]["threshold"] for k in pipeline.STAGE_KEYS)

    examples = []
    for entry in entries:
        item, p = items[entry["id"]], preds[entry["id"]]
        fact = facts[p["text_id"]]
        score, p_false, cos = scores[p["image_id"]], float(p["p_false_search"]), float(p["cosine"])
        checks = [("1단계 사진", score >= t_photo, p[photo_col] == "FAKE"),
                  ("2단계 글", p_false >= t_text, p["text_search"] == "FALSE"),
                  ("2단계 글 확률", abs(float(fact["p_false"]) - p_false) < 1e-9, True),
                  ("3단계 맥락", cos < t_ctx, p["context"] == "MISMATCH")]
        for name, ours, evaluated in checks:
            if ours != evaluated:
                raise ValueError(f"{entry['id']}: {name} 판정이 평가 결과와 달라요. 같은 평가의 파일인지 확인해 주세요.")

        with Image.open(photos / item["image_path"]) as im:
            crop, box = photo_engine.crop_for_model(im, crop_mode)
        if p["image_id"] in boxes and (box["left"], box["top"]) != boxes[p["image_id"]]:
            raise ValueError(f"{entry['id']}: 1단계 조각 자리 {(box['left'], box['top'])}가 평가 때 고른 자리 "
                             f"{boxes[p['image_id']]}와 달라요. 프로필의 photo.crop과 점수 파일이 맞는지 확인해 주세요.")
        text_detail = {"verdict": fact["verdict"], "reason": fact["reason"], "sources": sources_from(fact),
                       "queries": fact.get("queries", []), "searches": fact.get("searches")}
        results = {
            "photo": stage_event(profile, "photo", "flag" if score >= t_photo else "pass", score,
                                 {"crop": pipeline.image_data_url(crop), "box": box}),
            "text": stage_event(profile, "text", "flag" if p_false >= t_text else "pass", p_false, text_detail),
        }
        if results["photo"]["status"] == results["text"]["status"] == "pass":
            results["context"] = stage_event(profile, "context", "flag" if cos < t_ctx else "pass", cos)
        else:
            results["context"] = stage_event(profile, "context", "skip")
        final = {"event": "final", **pipeline.final_verdict(results), "seconds": None}
        if final["verdict"] != p[final_col]:
            raise ValueError(f"{entry['id']}: 다시 세운 최종 판정({final['verdict']})이 평가({p[final_col]})와 달라요.")

        example = base_entry(entry, item, baseline, copy_photo(photos, item, out))
        example["result"] = [results["photo"], results["text"], results["context"], final]
        example["result_from"] = "evaluation"
        if translate:
            add_korean(example, translate)
        examples.append(example)
    return examples


def build_live(entries, profile, photos, baseline_csv, out, pipe, translate=None) -> list[dict]:
    """지금 프로필의 모델을 실제로 돌려 예시 결과를 만든다."""
    photos, out = Path(photos), Path(out)
    items = {r["item_id"]: r for r in read_csv(photos / "unified_test.csv")}
    baseline = {r["item_id"]: r for r in read_csv(Path(baseline_csv))} if baseline_csv else {}
    examples = []
    for entry in entries:
        item = items[entry["id"]]
        with Image.open(photos / item["image_path"]) as im:
            image = im.copy()
        events = merge_updates([pipeline.jsonable(e) for e in pipe.analyze(image, item["text"])])
        example = base_entry(entry, item, baseline, copy_photo(photos, item, out))
        example["result"], example["result_from"] = events, "live"
        if translate:
            add_korean(example, translate)
        examples.append(example)
        print(f"  {entry['id']}: {events[-1]['verdict']}", flush=True)
    return examples


def merge_updates(events: list[dict]) -> list[dict]:
    """뒤늦게 온 화면용 정보(update)를 해당 단계 결과의 detail에 합치고, update 자체는 뺀다."""
    stages = {e["key"]: e for e in events if e.get("event") == "stage"}
    for e in events:
        if e.get("event") == "update" and e.get("key") in stages:
            stages[e["key"]].setdefault("detail", {}).update(e.get("detail") or {})
    return [e for e in events if e.get("event") != "update"]


def add_korean(example: dict, translate) -> None:
    """화면 표시용 한국어 (글 번역, 2단계 판단 이유 번역). 판정에는 쓰지 않는다."""
    if not example.get("caption_ko"):
        example["caption_ko"] = translate(example["caption"])
    for event in example["result"]:
        detail = event.get("detail") or {}
        if event.get("key") == "text" and detail.get("reason") and not detail.get("reason_ko"):
            detail["reason_ko"] = translate(detail["reason"])


def load_korean(pack_json: Path) -> dict:
    """다른 묶음의 examples.json에서 영어 → 한국어 (글, 2단계 판단 이유)."""
    known = {"captions": {}, "reasons": {}}
    for ex in json.loads(Path(pack_json).read_text(encoding="utf-8"))["examples"]:
        if ex.get("caption_ko"):
            known["captions"][ex["caption"]] = ex["caption_ko"]
        for event in ex.get("result", []):
            detail = event.get("detail") or {}
            if event.get("key") == "text" and detail.get("reason") and detail.get("reason_ko"):
                known["reasons"][detail["reason"]] = detail["reason_ko"]
    return known


def reuse_korean(example: dict, known: dict) -> int:
    """같은 영어 글·판단 이유의 한국어를 붙이고, 못 찾은 개수를 돌려준다."""
    missing = 0
    if example["caption"] in known["captions"]:
        example["caption_ko"] = known["captions"][example["caption"]]
    else:
        missing += 1
    for event in example["result"]:
        detail = event.get("detail") or {}
        if event.get("key") == "text" and detail.get("reason"):
            if detail["reason"] in known["reasons"]:
                detail["reason_ko"] = known["reasons"][detail["reason"]]
            else:
                missing += 1
    return missing


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="시연 예시 묶음 만들기")
    parser.add_argument("--profile", default="exp5", help="profiles/<이름>.json")
    parser.add_argument("--examples", default=str(HERE / "examples.json"))
    parser.add_argument("--photos", default=str(REPO / "data" / "ai_photos"))
    parser.add_argument("--out", default=None, help="기본: data/demo/<프로필>")
    parser.add_argument("--baseline", default=None, help="Qwen Baseline predictions.csv (item_id, prediction, raw_output)")
    parser.add_argument("--predictions", help="평가 결과: reports/data/unified_predictions.csv")
    parser.add_argument("--commfor", help="평가 결과: CommFor 점수 (image_id, score)")
    parser.add_argument("--factcheck", help="평가 결과: Claude 글 판정 jsonl")
    parser.add_argument("--live", action="store_true", help="평가 파일 대신 지금 모델을 실제로 돌린다")
    parser.add_argument("--translate", action="store_true", help="화면용 한국어 번역도 만든다 (API 키 필요)")
    parser.add_argument("--korean-from", default=None,
                        help="다른 묶음의 examples.json에서 같은 글의 한국어를 가져온다 (번역 비용 없이)")
    args = parser.parse_args(argv)

    profile = pipeline.load_profile(HERE / "profiles" / f"{args.profile}.json")
    entries = json.loads(Path(args.examples).read_text(encoding="utf-8"))
    out = Path(args.out) if args.out else REPO / "data" / "demo" / profile["id"]
    known = load_korean(Path(args.korean_from)) if args.korean_from else None  # out을 지우기 전에 읽는다
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    key = os.environ.get("ANTHROPIC_API_KEY")
    translate = None
    if args.translate:
        if not key:
            raise SystemExit("--translate에는 ANTHROPIC_API_KEY가 필요해요.")
        from engine import text
        translate = text.ClaudeFactChecker(api_key=key).translate
    build_translate = None if known else translate  # 가져올 한국어가 있으면 빠진 것만 나중에 번역
    if args.live:
        pipe = pipeline.Pipeline(profile, api_key=key)
        examples = build_live(entries, profile, args.photos, args.baseline, out, pipe, build_translate)
    else:
        missing = [n for n in ("predictions", "commfor", "factcheck") if not getattr(args, n)]
        if missing:
            raise SystemExit(f"평가 결과 파일이 필요해요: --{', --'.join(missing)} (또는 --live)")
        examples = build_from_evaluation(entries, profile, args.photos, args.predictions, args.commfor,
                                         args.factcheck, args.baseline, out, build_translate)
    if known:
        missing = sum(reuse_korean(ex, known) for ex in examples)
        if translate:
            for ex in examples:
                add_korean(ex, translate)
        elif missing:
            print(f"한국어를 못 찾은 글·이유 {missing}개 (--translate를 붙이면 번역해요)")
    (out / "examples.json").write_text(json.dumps({"profile": profile["id"], "examples": examples},
                                                  ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"예시 {len(examples)}개 → {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
