#!/usr/bin/env python3
"""사진 판정(Community Forensics 384) + 글 판정(장성준 Claude Haiku 5.5 + 웹 검색)을 합쳐 통합 시험 5,000문항을 채점한다.

정답   : 글이 사실이고 사진이 진짜일 때만 정상(TRUE), 나머지는 가짜(FALSE). 가짜가 75%라 전부 가짜로 찍어도 정확도 75%
두 방식 : (1) AND 규칙 - 하나라도 가짜로 판정하면 가짜
          (2) 3단계 - 하나라도 "확실히 가짜"면 🔴, 둘 다 "확실히 진짜"면 ⚪, 나머지 🟡 확인 필요
              사진: 0.5 이상 확실한 AI, 0.0067 미만 확실한 진짜 (둘 다 MiRAGeNews validation에서 정한 값)
              글  : Claude 답 그대로 (FALSE / TRUE / INSUFFICIENT)
test로 기준값을 고르지 않는다. 글 판정 기준은 장성준 님 설정(거짓 확률 0.5) 그대로.

실행 (저장소 맨 위 폴더에서):
    python results/yumin/combine/combine_final.py
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]


def text_id(text: str) -> str:  # results/장성준/factcheck.py 와 같은 방식
    return hashlib.sha1(" ".join(text.split()).encode("utf-8")).hexdigest()[:12]


def scores(y_final, pred) -> dict:
    fpr = pred[y_final == 0].mean()
    return {"정확도": (pred == y_final).mean(), "균형 정확도": ((1 - fpr) + pred[y_final == 1].mean()) / 2,
            "정상을 가짜로 오판": fpr, "가짜를 잡음": pred[y_final == 1].mean()}


def main() -> int:
    cross = pd.read_csv(ROOT / "data" / "ai_photos" / "cross_test.csv")
    fc = pd.read_csv(ROOT / "results" / "장성준" / "factcheck_scores.csv").set_index("text_id")
    cross["image_id"] = cross.image_path.str.extract(r"images/(test\d_\w+?)/(\d+)\.").apply(
        lambda r: f"{r[0]}-{int(r[1]):05d}", axis=1)
    t = fc.loc[cross.text.map(text_id)]
    y_text, y_img = cross.text_fake.to_numpy(), cross.is_ai.to_numpy()
    y = np.maximum(y_text, y_img)
    text_pred = (t.p_false.to_numpy() >= 0.5).astype(int)

    rows = [{"방식": "전부 가짜로 찍기", **scores(y, np.ones_like(y))}]
    for var in ["norm", "raw"]:
        for name, th in [("0.5", "fixed0.5"), ("0.0067", "tval")]:
            img = pd.read_csv(HERE.parent / "commfor" / f"preds_commfor384_{th}_{var}.csv").set_index("image_id")
            img_pred = img.loc[cross.image_id, "pred"].to_numpy()
            rows.append({"방식": f"AND: CommFor {'맞춤' if var == 'norm' else '원본'} 사진 @{name} + Claude 글",
                         **scores(y, np.maximum(text_pred, img_pred)),
                         "사진 정확도": (img_pred == y_img).mean(), "글 정확도": (text_pred == y_text).mean()})
    res = pd.DataFrame(rows)
    res.to_csv(HERE / "metrics_combined.csv", index=False, float_format="%.4f")
    print(res.round(3).to_string(index=False))

    # 3단계 (맞춤 사진)
    s = pd.read_csv(HERE.parent / "commfor" / "preds_commfor384_tval_norm.csv").set_index("image_id").loc[
        cross.image_id, "score"].to_numpy()
    img3 = np.where(s >= 0.5, "가짜", np.where(s < 0.0067, "진짜", "애매"))
    txt3 = t.verdict.map({"FALSE": "가짜", "TRUE": "진짜", "INSUFFICIENT": "애매"}).to_numpy()
    tier = np.where((img3 == "가짜") | (txt3 == "가짜"), "🔴 가짜",
                    np.where((img3 == "진짜") & (txt3 == "진짜"), "⚪ 특이점 없음", "🟡 확인 필요"))
    out = pd.DataFrame({"표시": tier, "글": txt3, "사진": img3, "가짜": y})
    t3 = out.groupby("표시").agg(개수=("가짜", "size"), 실제_가짜_비율=("가짜", "mean"))
    t3["비율"] = t3.개수 / len(out)
    print("\n3단계 표시 (맞춤 사진)\n", t3.round(3).to_string())
    print("\n🟡 확인 필요 안쪽\n", out[out.표시 == "🟡 확인 필요"].groupby(["글", "사진"]).agg(
        개수=("가짜", "size"), 실제_가짜_비율=("가짜", "mean")).round(3).to_string())
    t3.to_csv(HERE / "tiers_combined.csv", float_format="%.4f")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
