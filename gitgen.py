"""AI 기반 Git 커밋 메시지 / PR 초안 생성기 (기초 버전).

사용법:
    python gitgen.py commit
    python gitgen.py pr --temperature 0.5

구조: 한 파일 안에서 역할별로 함수를 나눴다.
    Git 수집 → 안전 모드 → 프롬프트 → AI 호출 → 검증/후처리 → 출력
각 단계는 앞 단계의 결과(문자열/딕셔너리)만 받으므로, 한 단계를 바꿔도
다른 단계는 고칠 필요가 없다. (예: AI 회사를 바꿔도 call_ai만 수정)

종료 코드: 0 = 정상 또는 변경 사항 없음, 1 = 오류(Git/API/응답 해석)
"""
import argparse
import json
import os
import re
import subprocess
import sys
import urllib.error
import urllib.request

API_URL = os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1") + "/chat/completions"
LINE = "=" * 60


# ---------------------------------------------------------------- Git
# Git 수집은 AI 호출과 분리한다.
# - API Key 없이도 이 부분만 따로 실행/테스트할 수 있다.
# - 변경이 없으면 API를 부르기 전에 끝나서 비용이 들지 않는다.
def git(*args):
    """git 명령을 실행하고 출력을 문자열로 돌려준다."""
    result = subprocess.run(["git", *args], capture_output=True, text=True, encoding="utf-8")
    if result.returncode != 0:
        sys.exit(f"[오류] git {' '.join(args)} 실패: {result.stderr.strip()}")
    return result.stdout


def collect_changes():
    """git status / git diff 결과를 수집한다."""
    top = git("rev-parse", "--show-toplevel").strip()
    if os.path.realpath(top) != os.path.realpath(os.getcwd()):
        sys.exit(f"[오류] 프로젝트 루트에서 실행하세요: {top}")

    status = git("status", "--short")
    diff = git("diff", "--cached")       # 스테이징된 변경 우선
    if not diff:
        diff = git("diff")               # 없으면 작업 트리 변경
    return status, diff


# ---------------------------------------------------------------- 안전 모드
MASK_PATTERNS = {
    "API_KEY": r"(sk-[A-Za-z0-9_\-]{20,}|AKIA[0-9A-Z]{16}|ghp_[A-Za-z0-9]{36}|AIza[0-9A-Za-z_\-]{35})",
    "SECRET": r"(?i)((?:password|secret|token|api_key)\s*[:=]\s*)['\"]?[^\s'\"]+['\"]?",
    "EMAIL": r"[\w.+-]+@[\w-]+\.[\w.]+",
    "RRN": r"\b\d{6}-[1-4]\d{6}\b",                  # 주민등록번호
    "PHONE": r"\b01[016789]-?\d{3,4}-?\d{4}\b",      # 휴대전화 번호
}


def safe_filter(diff, max_files=10, max_lines=200):
    """민감정보 마스킹 + 전송량 제한 (최대 파일 수, 최대 줄 수)."""
    for name, pattern in MASK_PATTERNS.items():
        if name == "SECRET":
            diff = re.sub(pattern, r"\1[MASKED]", diff)
        else:
            diff = re.sub(pattern, f"[MASKED_{name}]", diff)

    files = re.split(r"(?=^diff --git )", diff, flags=re.M)
    files = [f for f in files if f.strip()][:max_files]
    lines = "".join(files).splitlines()
    if len(lines) > max_lines:
        lines = lines[:max_lines] + [f"... ({len(lines) - max_lines}줄 생략)"]
    return "\n".join(lines)


# ---------------------------------------------------------------- 프롬프트
# 프롬프트는 세 부분으로 나눈다.
# - SYSTEM : 역할과 규칙. commit/pr 공통이라 한 곳에만 둔다.
# - FORMATS: 명령별 출력 양식(JSON). 양식만 바꾸고 싶을 때 여기만 고치면 된다.
# - build_prompt: 매번 바뀌는 입력(status, diff, context)을 끼워 넣는다.
# JSON으로 받는 이유: 제목/본문/섹션을 코드가 정확히 꺼내서 검증할 수 있다.
SYSTEM = """너는 git diff를 읽고 커밋 메시지와 PR 설명을 쓰는 시니어 개발자다.
- diff에 있는 내용만 근거로 쓴다. 없는 변경이나 테스트 결과를 지어내지 않는다.
- [MASKED...] 표시는 가려진 민감정보이니 추측하지 않는다.
- 설명은 한국어로, 파일명/코드/커밋 타입은 영어로 쓴다.
- 반드시 JSON 객체 하나만 출력한다."""

FORMATS = {
    "commit": """{
  "summary": ["변경 요약 1~3개"],
  "title": "<type>(<scope>): <요약>  (type: feat|fix|docs|refactor|test|chore, 50자 이내, 마침표 없음)",
  "body": ["핵심 변경 1~2개. 변경된 파일/모듈 1~3개를 언급"]
}""",
    "pr": """{
  "summary": ["변경 요약 1~3개"],
  "title": "PR 제목 (80자 이내)",
  "why": ["변경 배경"],
  "what": ["핵심 변경 사항"],
  "how_to_test": ["테스트 방법 (실행할 명령이나 확인 절차)"]
}""",
}


def build_prompt(kind, status, diff, context):
    note = f"\n## 작성자 메모(변경 이유)\n{context}\n" if context else ""
    return (f"## 변경 파일 (git status)\n{status}\n{note}"
            f"## Diff\n```diff\n{diff}\n```\n\n"
            f"## 출력 형식 (JSON)\n{FORMATS[kind]}")


# ---------------------------------------------------------------- AI API (REST)
def call_ai(prompt, model, temperature, max_tokens):
    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        sys.exit("[오류] 환경변수 OPENAI_API_KEY 가 설정되지 않았습니다.\n"
                 "  조치: export OPENAI_API_KEY=\"sk-...\"  (Windows: $env:OPENAI_API_KEY=\"sk-...\")\n"
                 "  키 발급: https://platform.openai.com/api-keys")

    body = {
        "model": model,
        "temperature": temperature,
        "max_tokens": max_tokens,
        "response_format": {"type": "json_object"},
        "messages": [{"role": "system", "content": SYSTEM},
                     {"role": "user", "content": prompt}],
    }
    req = urllib.request.Request(
        API_URL, data=json.dumps(body).encode(), method="POST",
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {api_key}"})

    try:
        with urllib.request.urlopen(req, timeout=60) as resp:
            data = json.load(resp)
    except urllib.error.HTTPError as e:
        reasons = {401: "인증 실패 → API Key가 맞는지 확인하세요",
                   404: "모델 이름 또는 URL 오류 → --model 값을 확인하세요",
                   429: "요청 한도 초과 또는 잔액 부족 → 잠시 후 다시 시도하거나 결제 상태를 확인하세요"}
        reason = reasons.get(e.code, "서버 오류 → 잠시 후 다시 시도하세요" if e.code >= 500 else "잘못된 요청")
        sys.exit(f"[API 오류] HTTP {e.code} - {reason}\n{e.read().decode(errors='replace')[:300]}")
    except urllib.error.URLError as e:
        sys.exit(f"[네트워크 오류] {e.reason} → 인터넷 연결을 확인하세요")
    except TimeoutError:
        sys.exit("[네트워크 오류] 응답 시간 초과")

    print(f"[log] AI API 호출 1회 (model={model}, 토큰 {data.get('usage', {}).get('total_tokens', '?')})")
    try:
        return json.loads(data["choices"][0]["message"]["content"])
    except (KeyError, json.JSONDecodeError):
        sys.exit(f"[오류] AI 응답을 해석할 수 없습니다:\n{data}")


# ---------------------------------------------------------------- 검증/후처리
# 규칙을 어기면 "다시 생성" 대신 "코드로 고치기(후처리)"를 택했다.
# - 재생성은 API를 한 번 더 불러 비용이 두 배가 되고, 다시 어길 수도 있다.
# - 제목 길이·마침표·빈 섹션 같은 형식 오류는 코드로 확실하게 고칠 수 있다.
# - 내용이 틀린 경우는 후처리로 못 고치므로 사람이 검토한다.
def as_list(value):
    items = value if isinstance(value, list) else [value] if value else []
    return [str(x).lstrip("-*• ").strip() for x in items if str(x).strip()]


def fix_title(title, limit):
    """한 줄로, 마침표 제거, 길이 초과 시 자르기."""
    title = str(title).splitlines()[0].strip().rstrip(".")
    if len(title) > limit:
        print(f"[검증] 제목이 {len(title)}자라 {limit}자로 잘랐습니다.")
        title = title[:limit].rstrip()
    return title


def limit_bullets(items, name, max_count):
    """불릿 개수 검증: 너무 많으면 앞에서부터 max_count개만 남긴다."""
    if len(items) > max_count:
        print(f"[검증] {name} 불릿 {len(items)}개 → {max_count}개로 줄였습니다.")
    return items[:max_count]


def bullets(items):
    return "\n".join(f"- {x}" for x in items)


# ---------------------------------------------------------------- 출력
def section(name, text):
    print(f"\n{LINE}\n {name}\n{LINE}\n{text}")


def main():
    parser = argparse.ArgumentParser(description="AI 커밋 메시지 / PR 초안 생성기")
    parser.add_argument("command", choices=["commit", "pr"])
    parser.add_argument("--model", default="gpt-4o-mini")
    parser.add_argument("--temperature", type=float, default=0.3)
    parser.add_argument("--max-tokens", type=int, default=800)
    parser.add_argument("--context", help="변경 이유나 요구사항 (프롬프트에 추가)")
    parser.add_argument("--safe-mode", action=argparse.BooleanOptionalAction, default=True,
                        help="민감정보 마스킹 + 최대 10개 파일/200줄만 전송 (기본: 켜짐)")
    args = parser.parse_args()

    status, diff = collect_changes()
    if not status.strip():
        print("변경 사항이 없습니다.")
        sys.exit(0)

    if args.safe_mode:
        diff = safe_filter(diff)

    result = call_ai(build_prompt(args.command, status, diff, args.context),
                     args.model, args.temperature, args.max_tokens)

    section("변경 요약", status.rstrip() + "\n\n" + bullets(limit_bullets(as_list(result.get("summary")), "변경 요약", 3)))

    if args.command == "commit":
        title = fix_title(result.get("title", ""), 72)
        if len(title) > 50:
            print(f"[검증] 커밋 제목 {len(title)}자 (50자 이내 권장)")
        body = limit_bullets(as_list(result.get("body")), "커밋 본문", 3)
        section("커밋 메시지", title + ("\n\n" + bullets(body) if body else ""))
    else:
        title = fix_title(result.get("title", ""), 80)
        parts = []
        for header, key in [("Why", "why"), ("What", "what"), ("How to Test", "how_to_test")]:
            items = limit_bullets(as_list(result.get(key)), header, 5)
            if not items:  # 섹션마다 불릿 최소 1개
                print(f"[검증] {header} 섹션이 비어 있어 안내 문구를 넣었습니다.")
                items = ["(직접 작성 필요)"]
            parts.append(f"## {header}\n{bullets(items)}")
        section("PR 제목", title)
        section("PR 본문", "\n\n".join(parts))

    print(f"\n{LINE}\n※ AI 초안입니다. 검토 후 적용하세요.")


if __name__ == "__main__":
    main()
