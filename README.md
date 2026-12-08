# FreeTalk

로컬 AI와 실시간으로 영어 프리토킹을 하고, 대화가 끝나면 문법·표현·유창성·발음 피드백을 받는 프로그램입니다.
모든 모델이 PC에서 돌고, 음성과 대화 기록은 외부로 나가지 않습니다.

## 구성

| 역할 | 사용 기술 |
|---|---|
| 음성 감지 | Silero VAD (CPU) |
| 음성 인식 | faster-whisper `large-v3-turbo` (GPU) |
| 대화 LLM | OpenAI 호환 서버 또는 Ollama (기본 설정 예: Ternary Bonsai 2.5 27B + PrismML llama.cpp) |
| 음성 합성 | Kokoro 82M (GPU) |
| 발음 평가 (대화 후) | espeak-ng 음소 변환 + wav2vec2 espeak 음소 인식 (GPU, 처음 분석할 때 약 1.2GB 받음) |

## 설치

```powershell
uv sync --group dev
```

`freetalk.example.toml`을 `freetalk.toml`로 복사하고 LLM 서버 경로를 맞춥니다.
`server_command`를 적어 두면 FreeTalk이 서버를 직접 켜고 끕니다.

## 사용

```powershell
uv run freetalk app
```

FreeTalk 창이 열립니다. 주제와 난이도를 고르고 **대화 시작**을 누르세요. 대화를 끝내면 피드백을 만들어 리포트 화면을 보여 줍니다.
지난 대화와 변화 그래프는 **기록**, 마이크·스피커·AI 목소리는 **설정**에서 바꿉니다.
처음에는 **설정 → 마이크 → 테스트**로 소리가 잘 들어오는지 확인하세요 (4초 녹음 후 음량, 말소리 감지, 알아들은 문장을 보여 줍니다).
창 대신 브라우저로 열려면 `uv run freetalk app --browser`를 쓰세요.

### 한국어판 (FreeTalk Korean)

외국인 학습자가 한국어로 대화하고 영어로 피드백을 받는 별도 프로그램입니다. 화면과 피드백은 영어이고, AI는 한국어(해요체)로만 말합니다.

```powershell
uv run freetalk-ko
```

- 대화 기록과 설정은 `data/ko/`에 따로 저장돼 영어판(`data/`)과 섞이지 않습니다.
- 한국어 음성은 Supertonic(CPU)으로 만들고, 목소리는 **Settings → AI voice**에서 고릅니다.
- 시험 모드(IELTS·TOEFL·TOEIC)와 발음 확인은 영어판에만 있습니다.
- 두 프로그램은 같은 코드와 같은 AI 모델 설정(`freetalk.toml`)을 씁니다. GPU 메모리 때문에 동시에 켜지 않는 게 좋습니다.

터미널에서만 쓰려면:

```powershell
uv run freetalk talk
```

헤드셋을 쓰세요 (스피커를 쓰면 AI 목소리가 마이크로 들어가 스스로 끼어들게 됩니다). Enter를 누르면 대화가 끝나고 피드백 리포트가 만들어집니다.

```powershell
uv run freetalk talk --topic "ordering at a cafe" --level beginner
```

| 명령 | 설명 |
|---|---|
| `freetalk app` | 화면(GUI)으로 실행 (`--browser`: 브라우저로 열기, `--test-input file.wav`: 마이크 대신 녹음 파일) |
| `freetalk talk` | 터미널에서 대화 시작, 끝나면 피드백 생성 |
| `freetalk talk --input-wav file.wav` | 마이크 대신 녹음 파일로 테스트 |
| `freetalk analyze data/sessions/<세션>` | 저장된 세션 피드백 다시 생성 |
| `freetalk bench` | 이 PC에서 구성요소별 지연 시간 측정 |
| `freetalk say "문장" "pause:2" "문장" -o test.wav` | 테스트용 학습자 음성 만들기 |
| `freetalk devices` | 오디오 장치 목록 (`freetalk.toml`의 `[audio]`에 지정) |

세션 결과는 `data/sessions/<날짜_시각>/`에 저장됩니다: `user.wav`, `ai.wav`, `events.jsonl`, `transcript.json`, `analysis.json`, `report.md`.

## 동작 방식

- **대화 중에는 평가하지 않습니다.** 대화하면서 녹음과 이벤트만 기록하고, 평가는 끝난 뒤 녹음으로 다시 합니다.
- **말 차례 판정**: 문장이 끝났으면 약 0.6초, "I think that…"처럼 덜 끝났으면 최대 3초까지 기다립니다.
- **미리 답 만들기**: 말이 끝난 것 같으면 기다리는 동안 AI 답변과 음성을 미리 만들어 두고, 차례가 확정되면 바로 재생합니다. 그 사이에 다시 말하면 미리 만든 답은 버립니다.
- **끼어들기**: AI가 말할 때 목소리가 들리면 AI 볼륨을 바로 줄이고, 0.5초가 지나면 무슨 말인지 확인해서 "yeah" 같은 맞장구면 계속 말하고 아니면 멈춥니다. 1.5초 이상 말하면 무조건 멈춥니다.
- **피드백**: 유창성 지표(말 속도, 쉼, 필러, 반복)는 단어 타임스탬프로 코드가 계산하고, 문법·표현은 LLM이 분석한 뒤 원문과 대조해 검증합니다. 음성 인식이 불확실한 단어에 걸린 오류는 따로 표시합니다.
- **발음**: 녹음을 음소 단위로 정렬해서 한국어 화자가 자주 헷갈리는 소리(r/l, f/p, v/b, th/s 등)를 찾고, 발음 때문에 다른 단어로 인식된 경우("very"가 "Burry"로)도 잡습니다. 억양·강세는 평가하지 않습니다.

## 테스트

```powershell
uv run pytest
```

`tests/test_engine.py`는 가짜 모델로 끼어들기, 맞장구, 말 이어가기 같은 실시간 시나리오를 재현합니다.
