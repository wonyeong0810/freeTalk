"""Command line entry point: freetalk app | talk | analyze | bench | say | devices."""

from __future__ import annotations

import argparse
import asyncio
import statistics
import sys
import time
from pathlib import Path

from .config import Config


def _setup_console() -> None:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8")
        except Exception:  # noqa: BLE001
            pass


EDITIONS = {
    # language practised, program name, description, default port, data sub-folder
    "en": ("freetalk", "로컬 AI 영어 프리토킹", 8765, ""),
    "ko": ("freetalk-ko", "FreeTalk Korean: speak Korean with a local AI, get feedback in English", 8766, "ko"),
}


def _load(args) -> Config:
    cfg = Config.load(args.config)
    edition = getattr(args, "edition", "en")
    cfg.session.language = edition
    sub = EDITIONS[edition][3]
    if sub:  # keep each edition's sessions and settings apart
        cfg.session.data_dir = str(Path(cfg.session.data_dir) / sub)
    if getattr(args, "topic", None):
        cfg.session.topic = args.topic
    if getattr(args, "level", None):
        cfg.session.level = args.level
    if getattr(args, "model", None):
        cfg.llm.model = args.model
    return cfg


async def _with_server(cfg: Config, fn, llm_cfg=None):
    from .llm import ManagedServer

    server = ManagedServer(llm_cfg or cfg.llm)
    try:
        await server.ensure()
        return await fn()
    finally:
        server.stop()


def _print_report(report: Path) -> None:
    print(f"\n피드백 리포트: {report}\n")
    print(report.read_text(encoding="utf-8"))


def cmd_talk(args) -> None:
    import threading

    from .analysis.run import analyze_session
    from .llm import LLMClient
    from .session import ConsolePrinter, Models, run_session, warm_llm

    cfg = _load(args)
    input_wav = Path(args.input_wav) if args.input_wav else None
    play = args.play or input_wav is None

    from .config import llm_profile

    chat_llm = llm_profile(cfg, cfg.models.chat).llm

    async def flow():
        llm = LLMClient(chat_llm)
        models = None
        try:
            err = await llm.check()
            if err:
                raise SystemExit(err)
            models = await Models.load(cfg)
            print(f"LLM 준비 중… ({cfg.llm.model})")
            await warm_llm(llm)
            stop = asyncio.Event()
            if input_wav is None:
                loop = asyncio.get_running_loop()

                def wait_enter() -> None:
                    try:
                        input()
                    except EOFError:
                        return
                    loop.call_soon_threadsafe(stop.set)

                threading.Thread(target=wait_enter, daemon=True).start()
                print("\n대화를 시작합니다. 헤드셋을 쓰세요. 끝내려면 Enter를 누르세요.\n")
            else:
                print(f"\n녹음 파일을 마이크 입력으로 재생합니다: {input_wav}\n")
            session_dir = await run_session(cfg, models, llm, input_wav=input_wav, play=play, stop=stop,
                                            listeners=[ConsolePrinter()])
            print(f"\n세션 저장: {session_dir}")
            if args.no_analyze:
                return None
            print("\n대화가 끝났습니다. 피드백을 만드는 중…")
            from .config import llm_profile
            from .llm import ManagedServer

            prof = llm_profile(cfg, cfg.models.analysis)
            analysis_server = ManagedServer(prof.llm)  # no-op when it is the conversation server
            try:
                await analysis_server.ensure()
                return await analyze_session(session_dir, cfg, asr=models.asr, asr_executor=models.asr_ex,
                                             pronunciation_scorer=models.pronunciation_scorer, llm_profile=prof)
            finally:
                analysis_server.stop()
        finally:
            await llm.aclose()
            if models:
                models.close()

    try:
        report = asyncio.run(_with_server(cfg, flow, llm_cfg=chat_llm))
    except KeyboardInterrupt:
        print("\n중단됨")
        return
    if report:
        _print_report(report)


def cmd_app(args) -> None:
    from .web.desktop import run_app

    cfg = _load(args)
    run_app(cfg, port=args.port, browser=args.browser,
            test_input=Path(args.test_input) if args.test_input else None)


def cmd_analyze(args) -> None:
    from .analysis.run import analyze_session

    from .config import llm_profile

    cfg = _load(args)
    prof = llm_profile(cfg, cfg.models.analysis)
    _print_report(asyncio.run(_with_server(
        cfg, lambda: analyze_session(Path(args.session), cfg, llm_profile=prof), llm_cfg=prof.llm)))


def cmd_say(args) -> None:
    """Synthesize speech to a WAV file; useful for building replay test scenarios."""
    import numpy as np
    import soundfile as sf

    from .audio import resample
    from .models import KokoroTTS

    cfg = _load(args)
    tts = KokoroTTS(cfg.tts)
    pieces = []
    for part in args.text:
        if part.startswith("pause:"):
            pieces.append(np.zeros(int(float(part[6:]) * 16000), dtype=np.float32))
        else:
            pieces.append(resample(tts.synth(part, voice=args.voice, speed=args.speed), tts.rate, 16000))
    sf.write(args.out, np.concatenate(pieces), 16000)
    print(f"저장: {args.out}")


def cmd_devices(args) -> None:
    import sounddevice as sd

    print(sd.query_devices())
    print(f"\n기본 입력/출력: {sd.default.device}")


def cmd_bench(args) -> None:
    """Phase 0: measure each component's latency on this machine."""
    cfg = _load(args)
    asyncio.run(_with_server(cfg, lambda: _bench(cfg, args.runs)))


async def _bench(cfg: Config, runs: int) -> None:
    import numpy as np

    from .audio import resample
    from .llm import LLMClient
    from .models import KokoroTTS, WhisperASR
    from .text import SentenceChunker
    from .vad import SileroVAD

    def timed(fn, *a):
        t = time.perf_counter()
        r = fn(*a)
        return r, (time.perf_counter() - t) * 1000

    def show(name: str, ms: list[float]) -> None:
        print(f"{name:<34} 중앙값 {statistics.median(ms):7.1f} ms   최소 {min(ms):7.1f}   최대 {max(ms):7.1f}")

    print("모델 로드 중…")
    vad = SileroVAD()
    tts = KokoroTTS(cfg.tts)
    asr = WhisperASR(cfg.asr)
    tts.warmup()
    asr.warmup()

    sentence = "I went to the park yesterday, and I saw a lot of people walking their dogs."
    speech16 = resample(tts.synth(sentence), tts.rate, 16000)
    frame = np.zeros(cfg.audio.frame_samples, dtype=np.float32)
    print(f"\n측정 ({runs}회씩)\n")
    show("VAD (32ms 프레임)", [timed(vad.prob, frame)[1] for _ in range(200)])
    text, _ = timed(asr.text, speech16)
    show(f"ASR ({len(speech16) / 16000:.1f}s 음성)", [timed(asr.text, speech16)[1] for _ in range(runs)])
    print(f"  인식 결과: {text}")
    show("TTS (짧은 문장)", [timed(tts.synth, "Oh nice, what did you do there?")[1] for _ in range(runs)])

    llm = LLMClient(cfg.llm)
    err = await llm.check()
    if err:
        print(f"\nLLM 측정 생략: {err}")
        await llm.aclose()
        return
    msgs = [{"role": "system", "content": "You are a friendly conversation partner. Reply in 1-2 short sentences."},
            {"role": "user", "content": "I went to the park yesterday and saw a lot of dogs."}]
    async for _ in llm.stream_chat(msgs, max_tokens=1):
        break
    ttft, first_sentence, total = [], [], []
    for _ in range(runs):
        t0 = time.perf_counter()
        chunker = SentenceChunker()
        got_first = got_sentence = None
        async for d in llm.stream_chat(msgs):
            now = (time.perf_counter() - t0) * 1000
            got_first = got_first or now
            if got_sentence is None and chunker.feed(d):
                got_sentence = now
        ttft.append(got_first or 0)
        first_sentence.append(got_sentence or (time.perf_counter() - t0) * 1000)
        total.append((time.perf_counter() - t0) * 1000)
    await llm.aclose()
    show(f"LLM 첫 토큰 ({cfg.llm.model})", ttft)
    show("LLM 첫 문장", first_sentence)
    show("LLM 전체 응답", total)
    est = statistics.median(first_sentence) + statistics.median(
        [timed(tts.synth, "Oh nice, what did you do there?")[1] for _ in range(3)])
    print(f"\n예상 응답 지연 (턴 판정 대기 제외): 약 {est:.0f} ms + 출력 버퍼")


def main(edition: str = "en") -> None:
    _setup_console()
    prog, desc, port, _ = EDITIONS[edition]
    p = argparse.ArgumentParser(prog=prog, description=desc)
    p.add_argument("--config", help="설정 TOML 파일 (기본: ./freetalk.toml)")
    p.set_defaults(edition=edition)
    sub = p.add_subparsers(dest="cmd")

    w = sub.add_parser("app", help="화면(GUI)으로 실행 (기본)")
    w.add_argument("--browser", action="store_true", help="별도 창 대신 기본 웹 브라우저로 열기")
    w.add_argument("--port", type=int, default=port)
    w.add_argument("--test-input", help="마이크 대신 이 WAV 파일을 입력으로 사용 (테스트용)")
    w.set_defaults(fn=cmd_app)

    t = sub.add_parser("talk", help="실시간 대화 시작 (끝나면 피드백 생성)")
    t.add_argument("--topic")
    t.add_argument("--level", choices=["beginner", "intermediate", "advanced"])
    t.add_argument("--model", help="LLM 모델 이름")
    t.add_argument("--input-wav", help="마이크 대신 이 WAV 파일을 입력으로 사용 (테스트용)")
    t.add_argument("--play", action="store_true", help="--input-wav 사용 시에도 스피커로 AI 음성 재생")
    t.add_argument("--no-analyze", action="store_true", help="대화 후 피드백 생성 생략")
    t.set_defaults(fn=cmd_talk)

    a = sub.add_parser("analyze", help="저장된 세션의 피드백 생성")
    a.add_argument("session", help="세션 폴더 (data/sessions/...)")
    a.add_argument("--model", help="분석에 쓸 LLM 모델")
    a.set_defaults(fn=cmd_analyze)

    b = sub.add_parser("bench", help="이 PC에서 각 구성요소 지연 시간 측정")
    b.add_argument("--runs", type=int, default=5)
    b.add_argument("--model", help="LLM 모델 이름")
    b.set_defaults(fn=cmd_bench)

    s = sub.add_parser("say", help="TTS로 테스트용 음성 WAV 만들기 (16kHz)")
    s.add_argument("text", nargs="+", help='문장들. "pause:2.5"는 2.5초 무음')
    s.add_argument("-o", "--out", required=True)
    s.add_argument("--voice", default="am_michael")
    s.add_argument("--speed", type=float, default=0.95)
    s.set_defaults(fn=cmd_say)

    d = sub.add_parser("devices", help="오디오 장치 목록")
    d.set_defaults(fn=cmd_devices)

    argv = sys.argv[1:]
    if not any(a in sub.choices for a in argv) and not any(a in ("-h", "--help") for a in argv):
        argv = [*argv, "app"]  # no command: open the app
    args = p.parse_args(argv)
    args.fn(args)


def main_ko() -> None:
    """Korean edition: foreigners practise Korean and get feedback in English."""
    main("ko")


if __name__ == "__main__":
    main()
