"""LLM client for a local server: Ollama's native API or any OpenAI-compatible endpoint."""

from __future__ import annotations

import json
import re
from typing import Any, AsyncIterator

import httpx

from .config import LLMConfig


class LLMError(RuntimeError):
    pass


class LLMClient:
    def __init__(self, cfg: LLMConfig):
        self.cfg = cfg
        headers = {"Authorization": f"Bearer {cfg.api_key}"} if cfg.api_key else {}
        self._http = httpx.AsyncClient(
            base_url=cfg.base_url.rstrip("/"), headers=headers,
            timeout=httpx.Timeout(300.0, connect=5.0),
        )
        self._think_supported = True

    async def aclose(self) -> None:
        await self._http.aclose()

    async def check(self) -> str | None:
        """Return an error message if the server or model is unavailable, else None."""
        try:
            if self.cfg.backend == "ollama":
                r = await self._http.get("/api/tags")
                r.raise_for_status()
                names = {m["name"] for m in r.json().get("models", [])}
                wanted = self.cfg.model if ":" in self.cfg.model else self.cfg.model + ":latest"
                if wanted not in names:
                    return f"Ollama에 모델 '{self.cfg.model}'이 없습니다. 실행: ollama pull {self.cfg.model}"
            else:
                r = await self._http.get("/v1/models")
                r.raise_for_status()
        except httpx.HTTPError as e:
            return f"LLM 서버({self.cfg.base_url})에 연결할 수 없습니다: {e}"
        return None

    async def stream_chat(self, messages: list[dict[str, str]], *, max_tokens: int | None = None,
                          temperature: float | None = None) -> AsyncIterator[str]:
        max_tokens = max_tokens or self.cfg.max_tokens
        temperature = self.cfg.temperature if temperature is None else temperature
        if self.cfg.backend == "ollama":
            async for d in self._ollama_stream(messages, max_tokens, temperature):
                yield d
        else:
            async for d in self._openai_stream(messages, max_tokens, temperature):
                yield d

    async def _ollama_stream(self, messages, max_tokens, temperature) -> AsyncIterator[str]:
        body: dict[str, Any] = {
            "model": self.cfg.model, "messages": messages, "stream": True,
            "keep_alive": self.cfg.keep_alive,
            "options": {"temperature": temperature, "num_predict": max_tokens, "num_ctx": self.cfg.num_ctx},
            **self.cfg.extra,
        }
        if self.cfg.think is not None and self._think_supported:
            body["think"] = self.cfg.think
        async with self._http.stream("POST", "/api/chat", json=body) as r:
            if r.status_code >= 400:
                err = (await r.aread()).decode(errors="replace")
                if "think" in err and self._think_supported:
                    self._think_supported = False
                    async for d in self._ollama_stream(messages, max_tokens, temperature):
                        yield d
                    return
                raise LLMError(f"Ollama error {r.status_code}: {err}")
            async for line in r.aiter_lines():
                if not line.strip():
                    continue
                data = json.loads(line)
                if "error" in data:
                    raise LLMError(data["error"])
                content = data.get("message", {}).get("content", "")
                if content:
                    yield content
                if data.get("done"):
                    break

    async def _openai_stream(self, messages, max_tokens, temperature) -> AsyncIterator[str]:
        body = {"model": self.cfg.model, "messages": messages, "stream": True,
                "max_tokens": max_tokens, "temperature": temperature, **self.cfg.extra}
        async with self._http.stream("POST", "/v1/chat/completions", json=body) as r:
            if r.status_code >= 400:
                raise LLMError(f"LLM error {r.status_code}: {(await r.aread()).decode(errors='replace')}")
            async for line in r.aiter_lines():
                if not line.startswith("data:"):
                    continue
                payload = line[5:].strip()
                if payload == "[DONE]":
                    break
                choices = json.loads(payload).get("choices") or [{}]
                content = (choices[0].get("delta") or {}).get("content")
                if content:
                    yield content

    async def complete_json(self, messages: list[dict[str, str]], schema: dict, *, model: str | None = None,
                            max_tokens: int = 4096, num_ctx: int | None = None, extra: dict | None = None) -> Any:
        model = model or self.cfg.model
        extra = extra or {}
        if self.cfg.backend == "ollama":
            body: dict[str, Any] = {
                "model": model, "messages": messages, "stream": False, "format": schema,
                "keep_alive": self.cfg.keep_alive,
                "options": {"temperature": 0.2, "num_predict": max_tokens, "num_ctx": num_ctx or self.cfg.num_ctx},
            }
            if self.cfg.think is not None and self._think_supported:
                body["think"] = self.cfg.think
            body.update(extra)
            r = await self._http.post("/api/chat", json=body)
            if r.status_code >= 400 and "think" in r.text and "think" in body:
                self._think_supported = False
                body.pop("think")
                r = await self._http.post("/api/chat", json=body)
            if r.status_code >= 400:
                raise LLMError(f"Ollama error {r.status_code}: {r.text}")
            data = r.json()
            if data.get("done_reason") == "length":
                raise LLMError("응답이 최대 길이에서 잘렸습니다")
            content = data["message"]["content"]
        else:
            body = {"model": model, "messages": messages, "max_tokens": max_tokens, "temperature": 0.2,
                    "response_format": {"type": "json_schema", "json_schema": {"name": "result", "schema": schema}},
                    **extra}
            r = await self._http.post("/v1/chat/completions", json=body)
            if r.status_code >= 400:
                raise LLMError(f"LLM error {r.status_code}: {r.text}")
            choice = r.json()["choices"][0]
            if choice.get("finish_reason") == "length":
                raise LLMError("응답이 최대 길이에서 잘렸습니다")
            content = choice["message"]["content"]
        return parse_json(content)


class ManagedServer:
    """Starts the configured LLM server process when it is not already running, and stops it afterwards."""

    def __init__(self, cfg: LLMConfig):
        self.cfg = cfg
        self.proc = None
        self._log = None

    async def ensure(self, timeout: float = 240.0) -> None:
        import asyncio
        import subprocess
        from pathlib import Path

        probe = LLMClient(self.cfg)
        try:
            if await probe.check() is None or not self.cfg.server_command:
                return
            Path(self.cfg.server_log).parent.mkdir(parents=True, exist_ok=True)
            self._log = open(self.cfg.server_log, "ab")
            flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
            print(f"LLM 서버 시작 중… ({Path(self.cfg.server_command[0]).name})")
            self.proc = subprocess.Popen(self.cfg.server_command, stdout=self._log, stderr=subprocess.STDOUT,
                                         creationflags=flags)
            loop = asyncio.get_running_loop()
            deadline = loop.time() + timeout
            while loop.time() < deadline:
                if self.proc.poll() is not None:
                    raise LLMError(f"LLM 서버가 종료되었습니다 (코드 {self.proc.returncode}). 로그: {self.cfg.server_log}")
                if await probe.check() is None:
                    return
                await asyncio.sleep(0.5)
            raise LLMError(f"LLM 서버가 {timeout:.0f}초 안에 준비되지 않았습니다. 로그: {self.cfg.server_log}")
        finally:
            await probe.aclose()

    def stop(self) -> None:
        if self.proc and self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(10)
            except Exception:  # noqa: BLE001
                self.proc.kill()
        if self._log:
            self._log.close()
        self.proc = None


def parse_json(content: str) -> Any:
    content = content.strip()
    fence = re.match(r"^```(?:json)?\s*(.*?)\s*```$", content, re.S)
    if fence:
        content = fence.group(1)
    return json.loads(content)
