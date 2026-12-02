#!/usr/bin/env python3
"""③ 맥락 판정 개선 비교: 절대 점수 vs 상대 점수(S-norm), 선 1개 vs 선 2개(확인 필요 구간).

clip_context.py가 저장한 CLIP 특징(data/context/)을 그대로 쓴다. CLIP을 다시 돌리지 않는다.

점수 (클수록 "다른 사건")
- raw   : 1 - cos(사진, 글)
- snorm : 상대 점수. 기준 묶음(val의 사진·글)과 비교해 "이 짝이 다른 짝들보다 얼마나 더 잘 맞나"를 본다.
          z_img = (cos - 평균 cos(사진, 기준 글 top-k)) / 표준편차
          z_txt = (cos - 평균 cos(기준 사진 top-k, 글)) / 표준편차
          snorm = -(z_img + z_txt) / 2      (화자 인증의 adaptive S-norm과 같은 방식)
          기준 묶음은 val에서만 가져온다. val 문항은 자기 사진·글을 기준 묶음에서 뺀다.
판정
- 선 1개: val에서 균형 정확도가 가장 높은 값
- 선 2개: val에서 정한 두 값
          위쪽 선 = 진짜 뉴스(TT)가 넘는 비율이 2% 이하가 되는 값 → 넘으면 🔴 다른 사건
          아래쪽 선 = 다른 사건 글(TT_x)이 그 아래로 빠지는 비율이 5% 이하가 되는 값 → 아래면 ⚪ 맞음
          그 사이 → 🟡 확인 필요
채점은 TT vs TT_x (test), 기준값은 전부 val에서 한 번만 정한다.
"""
from __future__ import annotations

import csv
import hashlib
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[2]
DATA = REPO_ROOT / "data"
FEAT = DATA / "context"
TOPK = 200


def l2(x):
    return x / np.linalg.norm(x, axis=1, keepdims=True)


def tkey(t: str) -> str:
    return hashlib.sha1(" ".join(t.split()).encode("utf-8")).hexdigest()


def load(name: str):
    rows = list(csv.DictReader(open(DATA / "ai_photos" / f"{name}.csv", encoding="utf-8-sig")))
    folder = FEAT / "features" / f"{name}-photos"
    ids = (folder / "ids.txt").read_text(encoding="utf-8").split("\n")
    img = l2(np.concatenate([np.load(p) for p in sorted(folder.glob("*.npy"))]))
    z = np.load(FEAT / f"{name}-texts.npz")
    tvec = dict(zip(z["keys"].tolist(), z["vecs"]))
    tkeys = sorted({tkey(r["text"]) for r in rows})
    txt = l2(np.stack([tvec[k] for k in tkeys]))
    ii = {p: i for i, p in enumerate(ids)}
    ti = {k: i for i, k in enumerate(tkeys)}
    return rows, img, txt, np.array([ii[r["image_path"]] for r in rows]), np.array([ti[tkey(r["text"])] for r in rows])


def topk_stats(sim: np.ndarray, k: int):
    part = -np.sort(-sim, axis=1)[:, :k]
    return part.mean(1), part.std(1) + 1e-6


def scores(rows, img, txt, ri, ti, bank_img, bank_txt, same_bank: bool):
    cos = (img[ri] * txt[ti]).sum(1)
    s_img = img @ bank_txt.T          # 사진마다 기준 글과의 유사도
    s_txt = txt @ bank_img.T          # 글마다 기준 사진과의 유사도
    if same_bank:                      # val: 자기 자신은 기준 묶음에서 뺀다
        np.fill_diagonal(s_img, -np.inf) if s_img.shape[0] == s_img.shape[1] else None
        np.fill_diagonal(s_txt, -np.inf) if s_txt.shape[0] == s_txt.shape[1] else None
    mi, si = topk_stats(s_img, TOPK)
    mt, st = topk_stats(s_txt, TOPK)
    z = ((cos - mi[ri]) / si[ri] + (cos - mt[ti]) / st[ti]) / 2
    return {"raw": 1 - cos, "snorm": -z}


def one_line(y, s):
    best_t, best = 0.0, -1
    for t in np.quantile(s, np.linspace(0, 1, 2001)):
        p = s >= t
        b = ((~p[y == 0]).mean() + p[y == 1].mean()) / 2
        if b > best:
            best_t, best = t, b
    return best_t


def two_lines(y, s, tt_red=0.02, ttx_white=0.05):
    hi = np.quantile(s[y == 0], 1 - tt_red)   # TT의 2%만 넘는 값
    lo = np.quantile(s[y == 1], ttx_white)    # TT_x의 5%만 아래로 빠지는 값
    return min(lo, hi), hi


def main():
    val = load("unified_val")
    test = load("unified_test")
    bank_img, bank_txt = val[1], val[2]
    res = {}
    for name, (rows, img, txt, ri, ti) in (("val", val), ("test", test)):
        sc = scores(rows, img, txt, ri, ti, bank_img, bank_txt, same_bank=(name == "val"))
        types = np.array([r["type"] for r in rows])
        src = np.array(["NYT" if ("test1" in r["split"] or r["split"] == "validation") else
                        ("BBC" if "bbc" in r["split"] else "CNN") for r in rows])
        keep = np.isin(types, ["TT", "TT_x"])
        res[name] = {"y": (types[keep] == "TT_x").astype(int), "src": src[keep],
                     **{k: v[keep] for k, v in sc.items()}}

    lines = ["# ③ 맥락 판정 개선 비교 (TT vs TT_x)", "",
             f"상대 점수: adaptive S-norm, 기준 묶음 = unified_val 사진 {len(bank_img):,}장 · 글 {len(bank_txt):,}개, top-k {TOPK}.",
             "기준값은 모두 val에서 정했어요.", ""]
    lines += ["## 1) 선 1개 (TT를 \"다른 사건\"으로 잘못 거른 비율이 낮을수록 좋아요)", "",
              "| 점수 | val AUC | test AUC | test 정확도 | TT 잘못 거름 (전체) | NYT | BBC | CNN | TT_x 잡음 |",
              "|---|---|---|---|---|---|---|---|---|"]
    for k in ("raw", "snorm"):
        v, t = res["val"], res["test"]
        th = one_line(v["y"], v[k])
        p = t[k] >= th
        y = t["y"]
        bad = lambda m: f"{p[(y == 0) & m].mean() * 100:.1f}%"  # noqa: E731
        lines.append(f"| {k} | {roc_auc_score(v['y'], v[k]):.3f} | {roc_auc_score(y, t[k]):.3f} | "
                     f"{(p == y).mean() * 100:.1f}% | {p[y == 0].mean() * 100:.1f}% | "
                     + " | ".join(bad(t["src"] == s) for s in ("NYT", "BBC", "CNN"))
                     + f" | {p[y == 1].mean() * 100:.1f}% |")
    lines += ["", "## 2) 선 2개 (🔴 다른 사건 / 🟡 확인 필요 / ⚪ 맞음)", "",
              "| 점수 | 세트 | TT → 🔴 (잘못 거름) | TT → 🟡 | TT → ⚪ | TT_x → 🔴 | TT_x → 🟡 | TT_x → ⚪ (놓침) |",
              "|---|---|---|---|---|---|---|---|"]
    for k in ("raw", "snorm"):
        lo, hi = two_lines(res["val"]["y"], res["val"][k])
        for name in ("val", "test"):
            r = res[name]
            s, y = r[k], r["y"]
            red, white = s >= hi, s < lo
            yel = ~red & ~white
            f = lambda m, c: f"{m[y == c].mean() * 100:.1f}%"  # noqa: E731
            lines.append(f"| {k} | {name} | {f(red, 0)} | {f(yel, 0)} | {f(white, 0)} | "
                         f"{f(red, 1)} | {f(yel, 1)} | {f(white, 1)} |")
    lines += ["", "선 2개 기준: 위쪽 선은 val TT의 2%만 넘는 값, 아래쪽 선은 val TT_x의 5%만 아래로 빠지는 값."]

    # test 전체 문항(5종류)의 상대 점수와 판정을 저장한다 (run_pipeline.py --m3 snorm 이 읽는다)
    rows, img, txt, ri, ti = test
    sc = scores(rows, img, txt, ri, ti, bank_img, bank_txt, same_bank=False)["snorm"]
    th = one_line(res["val"]["y"], res["val"]["snorm"])
    lo, hi = two_lines(res["val"]["y"], res["val"]["snorm"])
    with open(HERE / "scores_snorm_test.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["item_id", "type", "snorm", "pred_mismatch", "tier"])
        for r, s in zip(rows, sc):
            tier = "red" if s >= hi else ("white" if s < lo else "yellow")
            w.writerow([r["item_id"], r["type"], f"{s:.5f}", int(s >= th), tier])
    out = "\n".join(lines) + "\n"
    (HERE / "metrics_context_compare.md").write_text(out, encoding="utf-8")
    print(out)


if __name__ == "__main__":
    main()
