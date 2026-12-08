#!/bin/bash
# 맥용 시연 실행기 (윈도우는 run_demo.bat). 저장소 안 .venv에 전용 Python 환경을 만들어 쓰므로
# 평소 쓰는 Python은 바뀌지 않아요.
#
# 사용 (터미널에서, 어느 폴더에서든):
#   bash demo/run_demo_mac.sh ~/Downloads/key.txt   API 키가 든 텍스트 파일
#   bash demo/run_demo_mac.sh                       키 없이 (새로 넣은 뉴스는 2단계가 '확인 불가')
# 끄기: 이 터미널에서 Ctrl+C

cd "$(dirname "$0")/.." || exit 1

KEY="$1"
if [ -n "$KEY" ] && [ ! -f "$KEY" ]; then
  echo "[!] API 키 파일을 찾지 못했어요: $KEY"
  echo "    파일 위치를 확인하고 다시 실행하세요. 예) bash demo/run_demo_mac.sh ~/Downloads/key.txt"
  exit 1
fi

ok_python() {  # Python 3.10 이상이면 성공
  "$1" -c 'import sys; sys.exit(0 if sys.version_info >= (3, 10) else 1)' >/dev/null 2>&1
}

PY=".venv/bin/python"
if [ -x "$PY" ] && ! ok_python "$PY"; then
  echo "예전 Python으로 만든 환경이라 새로 만들어요 ..."
  rm -rf .venv
fi

if [ ! -x "$PY" ]; then
  BASE=""
  # python.org 설치본, Homebrew를 먼저 찾고, 맥 기본 python3(3.9라 안 됨)는 마지막에 본다
  for c in python3.13 python3.12 python3.11 python3.10 \
           /Library/Frameworks/Python.framework/Versions/3.13/bin/python3 \
           /Library/Frameworks/Python.framework/Versions/3.12/bin/python3 \
           /Library/Frameworks/Python.framework/Versions/3.11/bin/python3 \
           /Library/Frameworks/Python.framework/Versions/3.10/bin/python3 \
           /opt/homebrew/bin/python3 /usr/local/bin/python3 python3; do
    if command -v "$c" >/dev/null 2>&1 && ok_python "$c"; then BASE="$c"; break; fi
  done
  if [ -z "$BASE" ]; then
    echo "[!] Python 3.10 이상이 필요해요 (맥에 기본으로 있는 python3는 3.9라서 안 돼요)."
    echo "    https://www.python.org/downloads/macos/ 에서 최신 Python을 설치한 뒤 다시 실행하세요."
    exit 1
  fi
  echo "전용 Python 환경(.venv)을 만드는 중 (처음 한 번만) ... [$("$BASE" --version 2>&1)]"
  "$BASE" -m venv .venv || { echo "[!] .venv를 만들지 못했어요."; exit 1; }
fi

echo "패키지 확인 중 (처음에는 몇 분 걸려요) ..."
"$PY" -m pip install -q --disable-pip-version-check -r demo/requirements.txt || {
  echo "[!] 패키지를 설치하지 못했어요. 인터넷 연결을 확인하고 다시 실행하세요."
  exit 1
}

# 키 파일 뒤에 붙인 옵션은 그대로 넘긴다 (예: --port 8766)
if [ -n "$KEY" ]; then
  shift
  exec "$PY" demo/app.py --key-file "$KEY" "$@"
else
  exec "$PY" demo/app.py
fi
