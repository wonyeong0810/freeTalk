"""Local web UI backend: REST API + WebSocket event stream on top of the conversation engine."""

from __future__ import annotations

import asyncio
import io
import json
import re
import shutil
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import soundfile as sf
from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from ..analysis.run import analyze_session
from ..config import OLLAMA_URL, Config, LLMProfile, llm_profile
from ..exam import EXAMS
from ..llm import LLMClient, ManagedServer
from ..session import Models, run_session, warm_llm

STATIC = Path(__file__).parent / "static"
SESSION_ID = re.compile(r"^\d{4}-\d{2}-\d{2}_\d{6}$")

FREE_TOPIC = "free talk about the learner's day, plans and interests"
MODES = [
    {"id": "free", "label": "자유 대화", "desc": "오늘 하루, 관심사 등 편하게. 주제를 적으면 그 이야기로 시작해요"},
    *({"id": k, **v} for k, v in EXAMS.items()),
]

VOICES_KO = [
    {"id": "F1", "label": "Female 1"}, {"id": "F2", "label": "Female 2"}, {"id": "F3", "label": "Female 3"},
    {"id": "F4", "label": "Female 4"}, {"id": "F5", "label": "Female 5"},
    {"id": "M1", "label": "Male 1"}, {"id": "M2", "label": "Male 2"}, {"id": "M3", "label": "Male 3"},
    {"id": "M4", "label": "Male 4"}, {"id": "M5", "label": "Male 5"},
]
FREE_TOPIC_KO = "free talk in Korean about the learner's day, plans and interests"

VOICES = [
    {"id": "af_heart", "label": "Heart (여성, 미국)"},
    {"id": "af_bella", "label": "Bella (여성, 미국)"},
    {"id": "af_nicole", "label": "Nicole (여성, 미국)"},
    {"id": "af_sarah", "label": "Sarah (여성, 미국)"},
    {"id": "am_michael", "label": "Michael (남성, 미국)"},
    {"id": "am_adam", "label": "Adam (남성, 미국)"},
    {"id": "am_fenrir", "label": "Fenrir (남성, 미국)"},
    {"id": "am_puck", "label": "Puck (남성, 미국)"},
]

# settings key -> (config section, attribute)
SETTINGS = {
    "level": ("session", "level"),
    "voice": ("tts", "voice"),
    "tts_speed": ("tts", "speed"),
    "patience_scale": ("session", "patience_scale"),
    "help_after_s": ("turn", "help_after_s"),
    "input_device": ("audio", "input_device"),
    "output_device": ("audio", "output_device"),
    "ko_voice": ("tts", "ko_voice"),
    "chat_model": ("models", "chat"),
    "analysis_model": ("models", "analysis"),
    "asr_model": ("asr", "model"),
    "analysis_asr_model": ("analysis", "asr_model"),
}

ASR_MODELS = [
    {"id": "large-v3-turbo", "label": "large-v3-turbo (기본, 빠르고 정확)"},
    {"id": "large-v3", "label": "large-v3 (가장 정확, 느림)"},
    {"id": "distil-large-v3", "label": "distil-large-v3 (빠름)"},
    {"id": "medium.en", "label": "medium.en (가벼움)"},
    {"id": "small.en", "label": "small.en (아주 가벼움, 부정확)"},
]


class Hub:
    """Fan-out of JSON messages to every connected WebSocket. publish() is safe from any thread."""

    def __init__(self) -> None:
        self.loop: asyncio.AbstractEventLoop | None = None
        self.queues: set[asyncio.Queue] = set()

    def publish(self, msg: dict[str, Any]) -> None:
        loop = self.loop
        if loop is None:
            return

        def put() -> None:
            for q in self.queues:
                q.put_nowait(msg)

        try:
            same = asyncio.get_running_loop() is loop
        except RuntimeError:
            same = False
        if same:
            put()
        else:
            loop.call_soon_threadsafe(put)


class FreeTalkApp:
    def __init__(self, cfg: Config, test_input: Path | None = None):
        self.cfg = cfg
        self.test_input = test_input
        self.hub = Hub()
        self.status = "loading"
        self.message = "시작하는 중"
        self.current: str | None = None
        self.models: Models | None = None
        self.llm: LLMClient | None = None
        self.servers: dict[str, ManagedServer] = {}  # by base_url
        self.llm_name: str | None = None  # profile self.llm talks to
        self._ollama_loaded: set[str] = set()
        self.task: asyncio.Task | None = None
        self.stop_event: asyncio.Event | None = None
        self.mic_testing = False
        self.sessions_dir = Path(cfg.session.data_dir) / "sessions"
        self.settings_path = Path(cfg.session.data_dir) / "settings.json"
        self._load_settings()

    # ---------------------------------------------------------------- lifecycle

    async def startup(self) -> None:
        self.hub.loop = asyncio.get_running_loop()
        self._init_task = asyncio.create_task(self._init())

    async def _init(self) -> None:
        try:
            await self.use_chat_llm()
            self.models = await Models.load(self.cfg, progress=lambda m: self.set_status("loading", m))
            self.set_status("ready", "")
        except Exception as e:  # noqa: BLE001
            self.set_status("error", str(e))

    async def shutdown(self) -> None:
        if self.stop_event:
            self.stop_event.set()
        if self.task and not self.task.done():
            try:
                await asyncio.wait_for(asyncio.shield(self.task), 5)
            except Exception:  # noqa: BLE001
                self.task.cancel()
        if self.llm:
            await self.llm.aclose()
        for srv in self.servers.values():
            srv.stop()
        await self._unload_ollama(keep=None)
        if self.models:
            self.models.close()

    def set_status(self, status: str, message: str = "") -> None:
        self.status, self.message = status, message
        self.hub.publish({"type": "status", **self.status_dict()})

    def status_dict(self) -> dict[str, Any]:
        return {"status": self.status, "message": self.message, "session": self.current,
                "topic_label": self.cfg.session.topic_label, "language": self.cfg.session.language}

    # ---------------------------------------------------------------- models

    async def _unload_ollama(self, keep: str | None) -> None:
        """Ollama keeps a model in VRAM for a while; free it before another model needs the GPU."""
        import httpx

        for model in list(self._ollama_loaded):
            if model == keep:
                continue
            try:
                async with httpx.AsyncClient(timeout=10) as c:
                    await c.post(f"{OLLAMA_URL}/api/generate", json={"model": model, "keep_alive": 0})
            except Exception:  # noqa: BLE001
                pass
            self._ollama_loaded.discard(model)

    async def activate_llm(self, name: str, status: str) -> LLMProfile:
        """Make profile `name` reachable: stop other LLM servers we started (VRAM), start this one if needed."""
        prof = llm_profile(self.cfg, name)
        url = prof.llm.base_url
        for other_url, srv in self.servers.items():
            if other_url != url:
                srv.stop()
        await self._unload_ollama(keep=prof.llm.model if prof.llm.backend == "ollama" else None)
        if url not in self.servers or self.servers[url].cfg.server_command != prof.llm.server_command:
            self.servers[url] = ManagedServer(prof.llm)
        self.set_status(status, f"{prof.label} 준비 중")
        await self.servers[url].ensure()
        probe = LLMClient(prof.llm)
        try:
            err = await probe.check()
        finally:
            await probe.aclose()
        if err:
            raise RuntimeError(err)
        if prof.llm.backend == "ollama":
            self._ollama_loaded.add(prof.llm.model)
        if self.llm_name != prof.name and self.llm is not None:
            await self.llm.aclose()
            self.llm, self.llm_name = None, None
        return prof

    async def use_chat_llm(self, status: str = "loading") -> None:
        name = self.cfg.models.chat
        if self.llm is not None and self.llm_name == name:
            return
        prof = await self.activate_llm(name, status)
        self.llm, self.llm_name = LLMClient(prof.llm), prof.name
        self.set_status(status, "LLM 준비 중")
        await warm_llm(self.llm)

    async def _apply_model_changes(self, before: dict[str, Any]) -> None:
        try:
            if self.models and before["asr_model"] != self.cfg.asr.model:
                from ..models import WhisperASR

                self.set_status("loading", f"음성 인식 모델 로드 중 ({self.cfg.asr.model})")
                loop = asyncio.get_running_loop()
                old = self.models.asr
                self.models.asr = None
                del old
                asr = await loop.run_in_executor(self.models.asr_ex, WhisperASR, self.cfg.asr)
                await loop.run_in_executor(self.models.asr_ex, asr.warmup)
                self.models.asr = asr
            if before["chat_model"] != self.cfg.models.chat:
                await self.use_chat_llm()
            self.set_status("ready", "")
        except Exception as e:  # noqa: BLE001
            self.set_status("error", f"모델을 바꾸지 못했어요: {e}")

    def llm_choices(self) -> list[dict[str, str]]:
        names = ["default", *(n for n in self.cfg.llm_profiles if n != "default")]
        out = [{"id": n, "label": llm_profile(self.cfg, n).label} for n in names]
        try:
            import httpx

            tags = httpx.get(f"{OLLAMA_URL}/api/tags", timeout=0.8).json().get("models", [])
            out += [{"id": f"ollama:{m['name']}", "label": f"{m['name']} (Ollama)"} for m in tags]
        except Exception:  # noqa: BLE001
            pass
        known = {o["id"] for o in out}
        for n in (self.cfg.models.chat, self.cfg.models.analysis):  # keep a saved choice visible
            if n not in known:
                out.append({"id": n, "label": llm_profile(self.cfg, n).label})
                known.add(n)
        return out

    # ---------------------------------------------------------------- settings

    def settings(self) -> dict[str, Any]:
        return {k: getattr(getattr(self.cfg, sec), attr) for k, (sec, attr) in SETTINGS.items()}

    def apply_settings(self, values: dict[str, Any]) -> None:
        for k, v in values.items():
            if k in SETTINGS:
                sec, attr = SETTINGS[k]
                setattr(getattr(self.cfg, sec), attr, v)

    def _load_settings(self) -> None:
        if self.settings_path.exists():
            try:
                self.apply_settings(json.loads(self.settings_path.read_text(encoding="utf-8")))
            except Exception:  # noqa: BLE001
                pass

    def save_settings(self, values: dict[str, Any]) -> dict[str, Any]:
        before = self.settings()
        reload_keys = ("asr_model", "chat_model")
        if any(k in values and values[k] != before[k] for k in reload_keys) and (
                self.status not in ("ready", "error") or self.models is None):
            raise HTTPException(409, "지금은 모델을 바꿀 수 없어요. 준비가 끝난 뒤 다시 저장하세요")
        self.apply_settings(values)
        changed = before["asr_model"] != self.cfg.asr.model or before["chat_model"] != self.cfg.models.chat
        if changed and self.status in ("ready", "error") and self.models is not None:
            self.set_status("loading", "모델 바꾸는 중")
            asyncio.get_running_loop().create_task(self._apply_model_changes(before))
        self.settings_path.parent.mkdir(parents=True, exist_ok=True)
        self.settings_path.write_text(json.dumps(self.settings(), ensure_ascii=False, indent=2), encoding="utf-8")
        return self.settings()

    # ---------------------------------------------------------------- sessions

    def start_session(self, mode: str, topic: str, level: str) -> None:
        if self.mic_testing:
            raise HTTPException(409, "마이크 테스트가 끝난 뒤 시작하세요")
        if self.status != "ready":
            raise HTTPException(409, "지금은 대화를 시작할 수 없습니다: " + (self.message or self.status))
        if mode in EXAMS and self.cfg.session.language == "ko":
            raise HTTPException(400, "Test modes are for English learners")
        if mode in EXAMS:
            self.cfg.session.exam = mode
            self.cfg.session.topic = EXAMS[mode]["label"] + " speaking test"
            self.cfg.session.topic_label = EXAMS[mode]["label"]
        elif mode == "free":
            self.cfg.session.exam = ""
            ko = self.cfg.session.language == "ko"
            self.cfg.session.topic = topic.strip() or (FREE_TOPIC_KO if ko else FREE_TOPIC)
            self.cfg.session.topic_label = topic.strip() or ("Free talk" if ko else "자유 대화")
        else:
            raise HTTPException(400, f"알 수 없는 모드: {mode}")
        self.cfg.session.level = level
        self.stop_event = asyncio.Event()
        self.set_status("talking", "대화 준비 중")
        self.task = asyncio.create_task(self._run_session(self.stop_event))

    async def _run_session(self, stop: asyncio.Event) -> None:
        assert self.models
        session_dir: Path | None = None
        try:
            await self.use_chat_llm(status="talking")  # analysis may have switched to another model
        except Exception as e:  # noqa: BLE001
            self.hub.publish({"type": "session_failed", "message": f"대화 모델을 준비하지 못했어요: {e}"})
            self.stop_event = None
            self.set_status("ready", "")
            return
        self.set_status("talking", "대화 준비 중")

        def forward(ev: dict[str, Any]) -> None:
            if ev["type"] == "session_start":
                self.current = ev["session"]
                self.set_status("talking", "")
            self.hub.publish({"type": "engine", "ev": ev})

        try:
            session_dir = await run_session(
                self.cfg, self.models, self.llm, input_wav=self.test_input, play=self.test_input is None,
                stop=stop, listeners=[forward],
                on_level=lambda v: self.hub.publish({"type": "level", "v": round(v, 3)}))
        except Exception as e:  # noqa: BLE001
            self.hub.publish({"type": "session_failed", "message": repr(e)})
            self.set_status("ready", "")
            return
        finally:
            self.stop_event = None
        await self._analyze(session_dir)

    async def _analyze(self, session_dir: Path) -> None:
        assert self.models
        self.current = session_dir.name
        self.set_status("analyzing", "피드백 만드는 중")
        progress = lambda m: self.hub.publish({"type": "analysis", "session": session_dir.name, "message": m})  # noqa: E731
        try:
            prof = await self.activate_llm(self.cfg.models.analysis, "analyzing")
            self.set_status("analyzing", "피드백 만드는 중")
            await analyze_session(session_dir, self.cfg, progress=progress,
                                  asr=self.models.asr, asr_executor=self.models.asr_ex,
                                  pronunciation_scorer=self.models.pronunciation_scorer, llm_profile=prof)
            self.hub.publish({"type": "analysis_done", "session": session_dir.name})
        except Exception as e:  # noqa: BLE001
            self.hub.publish({"type": "analysis_failed", "session": session_dir.name, "message": str(e)})
        finally:
            self.set_status("ready", "")

    # ---------------------------------------------------------------- mic test

    @property
    def mic_test_path(self) -> Path:
        return Path(self.cfg.session.data_dir) / "mic_test.wav"

    async def mic_test(self, device: int | None, seconds: float = 4.0) -> dict[str, Any]:
        """Record a few seconds from `device`, stream its level, then report loudness, speech detection and ASR text."""
        import numpy as np

        from ..audio import SoundDeviceMic
        from ..session import mic_level

        if self.status != "ready" or self.models is None or self.mic_testing:
            raise HTTPException(409, "지금은 마이크를 테스트할 수 없습니다")
        a = self.cfg.audio
        self.mic_testing = True
        frames: list[np.ndarray] = []
        try:
            try:
                mic = SoundDeviceMic(a.mic_rate, a.frame_samples, device=device)
            except Exception as e:  # noqa: BLE001
                raise HTTPException(400, f"마이크를 열 수 없습니다: {e}") from e
            mic.start()
            try:
                for _ in range(int(seconds * a.mic_rate / a.frame_samples)):
                    _, f = await asyncio.wait_for(mic.queue.get(), 2.0)
                    frames.append(f)
                    self.hub.publish({"type": "mic_level", "v": round(mic_level(f), 3)})
            except asyncio.TimeoutError as e:
                raise HTTPException(400, "마이크에서 소리가 들어오지 않습니다. 다른 장치를 골라 보세요") from e
            finally:
                mic.close()
        finally:
            self.mic_testing = False

        audio = np.concatenate(frames)
        self.mic_test_path.parent.mkdir(parents=True, exist_ok=True)
        sf.write(self.mic_test_path, audio, a.mic_rate)
        peak_db = round(float(20 * np.log10(np.max(np.abs(audio)) + 1e-9)), 1)
        vad = self.models.vad
        vad.reset()
        probs = [vad.prob(f) for f in frames]
        vad.reset()
        speech_s = round(sum(p >= self.cfg.vad.start_threshold for p in probs) * a.frame_samples / a.mic_rate, 1)
        text = ""
        if speech_s >= 0.3:
            loop = asyncio.get_running_loop()
            text = await loop.run_in_executor(self.models.asr_ex, self.models.asr.text, audio)
        if peak_db < -40:
            verdict, ok = "소리가 거의 들어오지 않아요. 다른 마이크를 고르거나 Windows에서 마이크 음량을 올려 주세요.", False
        elif peak_db > -0.5:
            verdict, ok = "소리가 너무 커서 찌그러질 수 있어요. 마이크 음량을 조금 낮춰 주세요.", False
        elif speech_s < 0.5:
            verdict, ok = "소리는 들어오지만 말소리로 감지되지 않았어요. 마이크에 가까이 대고 말해 보세요.", False
        else:
            verdict, ok = "잘 들려요.", True
        return {"ok": ok, "verdict": verdict, "peak_db": peak_db, "speech_s": speech_s, "text": text}

    def stop_session(self) -> None:
        if self.stop_event:
            self.stop_event.set()

    def reanalyze(self, sid: str) -> None:
        if self.status != "ready":
            raise HTTPException(409, "지금은 분석할 수 없습니다")
        d = self.session_path(sid)
        self.task = asyncio.create_task(self._analyze(d))

    def session_path(self, sid: str) -> Path:
        if not SESSION_ID.match(sid):
            raise HTTPException(404, "세션을 찾을 수 없습니다")
        d = self.sessions_dir / sid
        if not (d / "meta.json").exists():
            raise HTTPException(404, "세션을 찾을 수 없습니다")
        return d

    def list_sessions(self) -> list[dict[str, Any]]:
        out = []
        if not self.sessions_dir.exists():
            return out
        for d in sorted(self.sessions_dir.iterdir(), reverse=True):
            if not (d.is_dir() and SESSION_ID.match(d.name) and (d / "meta.json").exists()):
                continue
            try:
                meta = json.loads((d / "meta.json").read_text(encoding="utf-8"))
            except Exception:  # noqa: BLE001
                continue
            item: dict[str, Any] = {
                "id": d.name, "started_at": meta.get("started_at"), "topic": meta.get("topic"),
                "topic_label": meta.get("topic_label") or meta.get("topic"), "level": meta.get("level"),
                "duration_s": meta.get("duration_s"), "input": meta.get("input"), "analyzed": False,
                "exam": meta.get("exam"), "language": meta.get("language") or "en",
            }
            a = d / "analysis.json"
            if a.exists():
                try:
                    data = json.loads(a.read_text(encoding="utf-8"))
                    f, acc = data["fluency"], data["accuracy"]
                    item.update(analyzed=True, overall=(data.get("summary") or {}).get("overall_ko"),
                                exam_score=(data.get("exam") or {}).get("overall"), metrics={
                        "error_free_ratio_pct": acc.get("error_free_ratio_pct"),
                        "errors_per_100_words": acc.get("errors_per_100_words"),
                        "wpm": f.get("wpm"), "spm": f.get("spm"), "mean_length_of_run": f.get("mean_length_of_run"),
                        "fillers_per_100": f.get("fillers_per_100"), "long_pauses": f.get("long_pauses"),
                        "mattr": f.get("mattr"), "words": f.get("words"), "utterances": acc.get("utterances"),
                        "clear_ratio_pct": (data.get("pronunciation") or {}).get("clear_ratio_pct"),
                    })
                except Exception:  # noqa: BLE001
                    pass
            out.append(item)
        return out


class StartBody(BaseModel):
    mode: str = "free"
    topic: str = ""
    level: str = "intermediate"


class MicTestBody(BaseModel):
    device: int | None = None


class PreviewBody(BaseModel):
    voice: str
    speed: float = 1.0


def list_devices() -> dict[str, Any]:
    import sounddevice as sd

    try:
        api = sd.default.hostapi
    except Exception:  # noqa: BLE001
        api = 0
    inputs, outputs = [], []
    for i, d in enumerate(sd.query_devices()):
        if d["hostapi"] != api:
            continue
        if d["max_input_channels"] > 0:
            inputs.append({"id": i, "name": d["name"]})
        if d["max_output_channels"] > 0:
            outputs.append({"id": i, "name": d["name"]})
    default_in, default_out = sd.default.device
    return {"inputs": inputs, "outputs": outputs, "default_input": default_in, "default_output": default_out}


def create_app(cfg: Config, test_input: Path | None = None) -> FastAPI:
    ft = FreeTalkApp(cfg, test_input)

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        await ft.startup()
        yield
        await ft.shutdown()

    app = FastAPI(title="FreeTalk", lifespan=lifespan)
    app.state.ft = ft

    @app.get("/api/status")
    def status() -> dict[str, Any]:
        return ft.status_dict()

    @app.get("/api/options")
    def options() -> dict[str, Any]:
        try:
            devices = list_devices()
        except Exception as e:  # noqa: BLE001
            devices = {"inputs": [], "outputs": [], "error": str(e)}
        return {"modes": MODES, "llms": ft.llm_choices(), "asr_models": ASR_MODELS, "voices": VOICES, "voices_ko": VOICES_KO, "settings": ft.settings(), "devices": devices,
                "test_mode": test_input is not None, "model": cfg.llm.model}

    @app.put("/api/settings")
    async def put_settings(values: dict[str, Any]) -> dict[str, Any]:
        if ft.status == "talking":
            raise HTTPException(409, "대화 중에는 설정을 바꿀 수 없습니다")
        return ft.save_settings(values)

    @app.post("/api/session/start")
    async def start(body: StartBody) -> dict[str, Any]:
        ft.start_session(body.mode, body.topic, body.level)
        return ft.status_dict()

    @app.post("/api/session/stop")
    async def stop() -> dict[str, Any]:
        ft.stop_session()
        return ft.status_dict()

    @app.get("/api/sessions")
    def sessions() -> list[dict[str, Any]]:
        return ft.list_sessions()

    @app.get("/api/sessions/{sid}")
    def session(sid: str) -> dict[str, Any]:
        d = ft.session_path(sid)
        read = lambda name: json.loads((d / name).read_text(encoding="utf-8")) if (d / name).exists() else None  # noqa: E731
        meta = read("meta.json") or {}
        meta.pop("config", None)
        return {"id": sid, "meta": meta, "transcript": read("transcript.json"), "analysis": read("analysis.json")}

    @app.get("/api/sessions/{sid}/audio")
    def audio(sid: str) -> FileResponse:
        return FileResponse(ft.session_path(sid) / "user.wav", media_type="audio/wav")

    @app.post("/api/sessions/{sid}/analyze")
    async def analyze(sid: str) -> dict[str, Any]:
        ft.reanalyze(sid)
        return ft.status_dict()

    @app.delete("/api/sessions/{sid}")
    def delete(sid: str) -> dict[str, Any]:
        d = ft.session_path(sid)
        if ft.current == sid and ft.status in ("talking", "analyzing"):
            raise HTTPException(409, "진행 중인 세션은 삭제할 수 없습니다")
        shutil.rmtree(d)
        return {"deleted": sid}

    @app.post("/api/mic/test")
    async def mic_test(body: MicTestBody) -> dict[str, Any]:
        return await ft.mic_test(body.device)

    @app.get("/api/mic/test.wav")
    def mic_test_wav() -> FileResponse:
        if not ft.mic_test_path.exists():
            raise HTTPException(404, "녹음이 없습니다")
        return FileResponse(ft.mic_test_path, media_type="audio/wav", headers={"Cache-Control": "no-store"})

    @app.post("/api/tts/preview")
    async def preview(body: PreviewBody) -> Response:
        if ft.models is None:
            raise HTTPException(409, "모델을 아직 불러오는 중입니다")
        korean = body.voice in {v["id"] for v in VOICES_KO}
        tts = await ft.models.tts_for(ft.cfg, "ko" if korean else "en")
        text = ("안녕하세요, 저는 지수예요. 오늘은 한국어로 편하게 이야기해요." if korean
                else "Hi, I'm Alex. Let's have a relaxed chat in English today.")
        loop = asyncio.get_running_loop()
        audio = await loop.run_in_executor(ft.models.tts_ex, lambda: tts.synth(text, voice=body.voice, speed=body.speed))
        buf = io.BytesIO()
        sf.write(buf, audio, tts.rate, format="WAV")
        return Response(buf.getvalue(), media_type="audio/wav")

    @app.websocket("/ws")
    async def ws(socket: WebSocket) -> None:
        await socket.accept()
        q: asyncio.Queue = asyncio.Queue()
        ft.hub.queues.add(q)

        async def pump() -> None:
            try:
                await socket.send_json({"type": "status", **ft.status_dict()})
                while True:
                    await socket.send_json(await q.get())
            except (WebSocketDisconnect, RuntimeError):
                pass

        sender = asyncio.create_task(pump())
        try:
            # Keep reading so a closed window/tab is noticed and this handler ends (needed for clean shutdown).
            while (await socket.receive())["type"] != "websocket.disconnect":
                pass
        except (WebSocketDisconnect, RuntimeError):
            pass
        finally:
            sender.cancel()
            ft.hub.queues.discard(q)

    @app.middleware("http")
    async def no_stale_ui(request, call_next):
        response = await call_next(request)
        if not request.url.path.startswith("/api/"):
            response.headers.setdefault("Cache-Control", "no-cache")  # revalidate so updates show up at once
        return response

    app.mount("/", StaticFiles(directory=STATIC, html=True), name="static")
    return app
