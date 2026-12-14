"""Yoob's hosted transcription API, with a durable per-clip cache."""
from __future__ import annotations

import importlib
import json
import os
import threading
from pathlib import Path

from danish_asr_leaderboard.backends.api._base import ApiBackend
from danish_asr_leaderboard.backends.base import LoadOptions, register

ENDPOINT = "https://tts-api.yoob.com/v1/audio/transcriptions"
LANGUAGE = "da"
CACHE_VERSION = 1


class YoobBackend(ApiBackend):
    name = "yoob"

    def __init__(self, requests, model_ref: str, api_key: str, *, options: LoadOptions):
        super().__init__(requests, options=options)
        if not options.yoob_cache:
            raise ValueError("Yoob requires --yoob-cache to avoid repeat requests")
        self.model_ref = model_ref
        self.api_key = api_key
        self.cache_path = Path(options.yoob_cache)
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        self.concurrency = max(1, options.yoob_concurrency)
        self.fail_on_error = True
        self._lock = threading.Lock()
        self._local = threading.local()
        self._cache: dict[tuple[str, int, int], str] = {}
        if self.cache_path.exists():
            with self.cache_path.open("rb") as stream:
                stream.seek(0, os.SEEK_END)
                if stream.tell():
                    stream.seek(-1, os.SEEK_END)
                    if stream.read(1) != b"\n":
                        raise ValueError("Incomplete final Yoob cache entry; repair it before resuming")
            with self.cache_path.open(encoding="utf-8") as stream:
                for line_number, line in enumerate(stream, 1):
                    if not line.strip():
                        continue
                    try:
                        row = json.loads(line)
                        if row.get("version") != CACHE_VERSION:
                            raise ValueError("unsupported cache format")
                        if (row.get("model") == model_ref
                                and row.get("language") == LANGUAGE):
                            key = (row["audio"], row["size"], row["mtime_ns"])
                            if not isinstance(row["text"], str):
                                raise ValueError("invalid transcript")
                            self._cache[key] = row["text"]
                    except (ValueError, KeyError, TypeError, AttributeError) as exc:
                        raise ValueError(f"Invalid Yoob cache entry on line {line_number}") from exc
            print(f"  Yoob: {len(self._cache)} matching cached transcripts")

    @staticmethod
    def _identity(audio_path: str) -> tuple[str, int, int]:
        path = Path(audio_path).resolve()
        stat = path.stat()
        return str(path), stat.st_size, stat.st_mtime_ns

    def _call(self, audio_path: str) -> str:
        key = self._identity(audio_path)
        with self._lock:
            if key in self._cache:
                return self._cache[key]
        if not hasattr(self._local, "session"):
            self._local.session = self.model.Session()
        with open(audio_path, "rb") as audio:
            response = self._local.session.post(
                ENDPOINT,
                headers={"Authorization": f"Bearer {self.api_key}"},
                data={"model": self.model_ref, "language": LANGUAGE},
                files={"file": (Path(audio_path).name, audio, "audio/wav")},
                timeout=(15, 180),
                allow_redirects=False,
            )
        if not 200 <= response.status_code < 300:
            raise self.model.HTTPError(f"Yoob HTTP {response.status_code}", response=response)
        try:
            payload = response.json()
        except ValueError as exc:
            raise ValueError("Yoob returned invalid JSON") from exc
        if not isinstance(payload, dict) or not isinstance(payload.get("text"), str):
            raise ValueError("Yoob response did not contain a transcript")
        text = payload["text"]
        row = {"version": CACHE_VERSION, "model": self.model_ref, "language": LANGUAGE,
               "audio": key[0], "size": key[1], "mtime_ns": key[2], "text": text}
        with self._lock:
            with self.cache_path.open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(row, ensure_ascii=False) + "\n")
            self._cache[key] = text
        return text

    def transcribe(self, audio_paths: list[str], *, batch_size: int) -> list[str]:
        if not audio_paths:
            return []
        paths = [str(Path(path).resolve()) for path in audio_paths]
        unique = list(dict.fromkeys(paths))
        # Check access before issuing concurrent requests, and request duplicates once.
        texts = [self.transcribe_one(unique[0])]
        texts.extend(self.transcribe_batch(unique[1:], batch_size=batch_size))
        by_path = dict(zip(unique, texts))
        return [by_path[path] for path in paths]


@register("yoob")
def load(model_ref: str, options: LoadOptions) -> ApiBackend:
    if not options.yoob_cache:
        raise ValueError("Yoob requires --yoob-cache to avoid repeat requests")
    api_key = os.environ.get("YOOB_API_KEY")
    if not api_key:
        raise ValueError("Set YOOB_API_KEY in the environment; do not pass it on the command line")
    try:
        requests = importlib.import_module("requests")
    except ImportError as exc:
        raise RuntimeError("Install the Yoob dependency: pip install '.[yoob]'") from exc
    print(f"  Yoob client ready ({model_ref}, language={LANGUAGE}, workers={options.yoob_concurrency})")
    return YoobBackend(requests, model_ref, api_key, options=options)
