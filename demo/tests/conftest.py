"""데모 테스트 공통 설정.

- demo/ 폴더를 import 경로에 넣어 `from engine import ...`가 되게 한다.
- 실제 사진·모델이 필요한 테스트는 데이터 폴더(기본: 저장소의 data/, 바꾸려면 DEMO_DATA)가 없으면 건너뛴다.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest

DEMO = Path(__file__).resolve().parents[1]
REPO = DEMO.parent
FIXTURES = Path(__file__).resolve().parent / "fixtures"
sys.path.insert(0, str(DEMO))


def data_dir() -> Path:
    return Path(os.environ.get("DEMO_DATA", REPO / "data"))


@pytest.fixture
def photos_dir() -> Path:
    """data/ai_photos (팀 데이터 준비 코드로 받은 사진). 없으면 테스트를 건너뛴다."""
    folder = data_dir() / "ai_photos"
    if not (folder / "unified_test.csv").exists():
        pytest.skip(f"사진 데이터가 없어요 ({folder}). python data_preparation/prepare_all.py 후 다시 실행하세요.")
    return folder
