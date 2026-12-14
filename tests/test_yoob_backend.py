"""Yoob requests must be Danish, resumable and fail without scoring errors."""
import json
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import requests

from danish_asr_leaderboard import cli
from danish_asr_leaderboard.backends import LoadOptions, available_backends
from danish_asr_leaderboard.backends.api.yoob import ENDPOINT, YoobBackend, load
from danish_asr_leaderboard.backends.base import TranscriptionError
from danish_asr_leaderboard.results import model_link


class FakeRequests:
    HTTPError = requests.HTTPError

    def __init__(self, responses=None):
        self.calls = []
        self.responses = list(responses or [])

    def Session(self):
        return self

    def post(self, url, *, headers, data, files, timeout, allow_redirects):
        name, audio, media_type = files["file"]
        self.calls.append((url, headers, data, name, audio.read(), media_type,
                           timeout, allow_redirects))
        if self.responses:
            return self.responses.pop(0)
        return SimpleNamespace(status_code=200, headers={}, json=lambda: {"text": "hej"})


def backend(tmp_path, fake, model="yoob-asr-pro-v1"):
    options = LoadOptions(yoob_cache=str(tmp_path / "yoob.jsonl"), yoob_concurrency=1)
    return YoobBackend(fake, model, "test-key", options=options)


def test_requests_set_danish_and_resume_without_duplicates(tmp_path):
    clip = tmp_path / "clip.wav"
    clip.write_bytes(b"original audio")
    other = tmp_path / "other.wav"
    other.write_bytes(b"other audio")
    fake = FakeRequests()
    first = backend(tmp_path, fake)
    assert first.transcribe([str(clip), str(other), str(clip)], batch_size=16) == ["hej"] * 3
    assert fake.calls[0] == (ENDPOINT, {"Authorization": "Bearer test-key"},
                           {"model": "yoob-asr-pro-v1", "language": "da"},
                           "clip.wav", b"original audio", "audio/wav", (15, 180), False)
    assert fake.calls[1][2] == {"model": "yoob-asr-pro-v1", "language": "da"}
    cache = (tmp_path / "yoob.jsonl").read_text(encoding="utf-8")
    assert "test-key" not in cache
    assert all(json.loads(line)["language"] == "da" for line in cache.splitlines())
    assert backend(tmp_path, fake).transcribe_one(str(clip)) == "hej"
    assert len(fake.calls) == 2

    clip.write_bytes(b"changed audio contents")
    assert backend(tmp_path, fake).transcribe_one(str(clip)) == "hej"
    assert backend(tmp_path, fake, model="other-model").transcribe_one(str(clip)) == "hej"
    assert len(fake.calls) == 4


def test_auth_failure_stops_before_other_requests(tmp_path):
    clips = []
    for i in range(3):
        path = tmp_path / f"{i}.wav"
        path.write_bytes(b"audio")
        clips.append(str(path))
    fake = FakeRequests([SimpleNamespace(status_code=401, headers={})])
    with pytest.raises(requests.HTTPError, match="Yoob HTTP 401"):
        backend(tmp_path, fake).transcribe(clips, batch_size=16)
    assert len(fake.calls) == 1
    assert not (tmp_path / "yoob.jsonl").exists()


def test_later_failure_preserves_completed_transcripts(tmp_path):
    clips = []
    for i in range(3):
        path = tmp_path / f"{i}.wav"
        path.write_bytes(b"audio")
        clips.append(str(path))
    fake = FakeRequests([
        SimpleNamespace(status_code=200, headers={}, json=lambda: {"text": "hej"}),
        SimpleNamespace(status_code=401, headers={}),
    ])
    with pytest.raises(TranscriptionError, match="Yoob HTTP 401"):
        backend(tmp_path, fake).transcribe(clips, batch_size=16)
    assert len(fake.calls) == 2
    assert backend(tmp_path, fake).transcribe_one(clips[0]) == "hej"
    assert len(fake.calls) == 2


def test_real_requests_client_encodes_a_danish_multipart_request(tmp_path, monkeypatch):
    clip = tmp_path / "clip.wav"
    clip.write_bytes(b"test audio")
    prepared = []

    def send(session, request, **kwargs):
        prepared.append(request)
        response = requests.Response()
        response.status_code = 200
        response._content = b'{"text":"hej"}'
        return response

    monkeypatch.setattr(requests.Session, "send", send)
    assert backend(tmp_path, requests).transcribe_one(str(clip)) == "hej"
    request, = prepared
    assert request.method == "POST" and request.url == ENDPOINT
    assert request.headers["Content-Type"].startswith("multipart/form-data;")
    assert b'name="model"\r\n\r\nyoob-asr-pro-v1' in request.body
    assert b'name="language"\r\n\r\nda' in request.body
    assert b'name="file"; filename="clip.wav"' in request.body


def test_rate_limit_retries_with_the_same_danish_request(tmp_path, monkeypatch):
    clip = tmp_path / "clip.wav"
    clip.write_bytes(b"audio")
    fake = FakeRequests([
        SimpleNamespace(status_code=429, headers={"Retry-After": "0"}),
        SimpleNamespace(status_code=200, headers={}, json=lambda: {"text": "hej"}),
    ])
    monkeypatch.setattr("danish_asr_leaderboard.backends.api._base.time.sleep", lambda _: None)
    assert backend(tmp_path, fake).transcribe_one(str(clip)) == "hej"
    assert len(fake.calls) == 2
    assert all(call[2] == {"model": "yoob-asr-pro-v1", "language": "da"} for call in fake.calls)


@pytest.mark.parametrize("payload", [{}, {"text": None}, []])
def test_invalid_response_is_not_cached(tmp_path, payload):
    clip = tmp_path / "clip.wav"
    clip.write_bytes(b"audio")
    response = SimpleNamespace(status_code=200, headers={}, json=lambda: payload)
    with pytest.raises(ValueError, match="did not contain a transcript"):
        backend(tmp_path, FakeRequests([response])).transcribe_one(str(clip))
    assert not (tmp_path / "yoob.jsonl").exists()


def test_corrupt_cache_is_not_silently_reused(tmp_path):
    (tmp_path / "yoob.jsonl").write_text('{"text":\n', encoding="utf-8")
    with pytest.raises(ValueError, match="cache entry on line 1"):
        backend(tmp_path, FakeRequests())


def test_unterminated_cache_is_not_appended_to(tmp_path):
    (tmp_path / "yoob.jsonl").write_text('{}', encoding="utf-8")
    with pytest.raises(ValueError, match="Incomplete final Yoob cache entry"):
        backend(tmp_path, FakeRequests())


def test_backend_registration_and_required_configuration(tmp_path, monkeypatch):
    assert "yoob" in available_backends()
    monkeypatch.delenv("YOOB_API_KEY", raising=False)
    with pytest.raises(ValueError, match="yoob-cache"):
        load("yoob-asr-pro-v1", LoadOptions())
    with pytest.raises(ValueError, match="YOOB_API_KEY"):
        load("yoob-asr-pro-v1", LoadOptions(yoob_cache=str(tmp_path / "cache")))
    assert model_link("yoob-asr-pro-v1") == (
        "[yoob-asr-pro-v1](https://yoob.com/speech-to-text/)"
    )


def test_public_cli_marks_yoob_proprietary_without_network_speed(tmp_path, monkeypatch):
    monkeypatch.setattr(sys, "argv", [
        "danish-asr-eval", "--model", "yoob-asr-pro-v1", "--backend", "yoob",
        "--yoob-cache", str(tmp_path / "cache.jsonl"), "--dataset", "fleurs",
        "--audio-cache-dir", str(tmp_path / "audio"),
        "--out-dir", str(tmp_path / "results"), "--outputs-dir", str(tmp_path / "outputs"),
    ])
    spec = SimpleNamespace(column="fleurs_da", title="FLEURS", loader=lambda *_: [{
        "audio_path": "clip.wav", "reference_text": "hej",
    }])
    monkeypatch.setattr(cli, "DATASETS", {**cli.DATASETS, "fleurs": spec})
    monkeypatch.setattr(cli, "load_backend", Mock(return_value=Mock()))
    monkeypatch.setattr(cli, "fetch_params_b", Mock(side_effect=AssertionError("no HF lookup")))
    monkeypatch.setattr(cli, "_notify", lambda _: None)
    monkeypatch.setattr(cli, "transcribe_dataset", lambda *args, **kwargs: (
        ["hej"], ["hej"], 1.0, 1.0,
        [{"id": "clip.wav", "reference": "hej", "hypothesis": "hej"}],
    ))
    cli.main()
    result = json.loads((tmp_path / "results" / "yoob-asr-pro-v1.json").read_text())
    meta = json.loads((tmp_path / "outputs" / "yoob-asr-pro-v1" / "meta.json").read_text())
    assert result["params_b"] == 0.0 and result["access"] == "proprietary"
    assert result["speed_x"] is None and meta["speed_x"] is None
    assert meta["backend"] == "yoob" and meta["target_language"] == "da"


def test_registered_backend_smoke_uses_all_five_cached_sets(tmp_path, monkeypatch):
    from dataclasses import replace
    import wave

    cache_rows = []
    specs = {}
    for selector, spec in cli.DATASETS.items():
        rows = []
        for index in range(2):
            clip = tmp_path / f"{spec.column}-{index}.wav"
            with wave.open(str(clip), "wb") as audio:
                audio.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
                audio.writeframes(b"\x00\x00" * 1600)
            path, size, mtime_ns = YoobBackend._identity(str(clip))
            cache_rows.append({"version": 1, "model": "yoob-asr-pro-v1", "language": "da",
                               "audio": path, "size": size, "mtime_ns": mtime_ns, "text": "hej"})
            rows.append({"audio_path": path, "reference_text": "hej"})
        specs[selector] = replace(spec, loader=lambda *_args, rows=rows: rows)
    cache = tmp_path / "cache.jsonl"
    cache.write_text("".join(json.dumps(row) + "\n" for row in cache_rows))
    monkeypatch.setenv("YOOB_API_KEY", "cache-only-test")
    monkeypatch.setattr(requests.Session, "send", Mock(side_effect=AssertionError("No API calls")))
    monkeypatch.setattr(cli, "DATASETS", specs)
    monkeypatch.setattr(cli, "_notify", lambda _: None)
    monkeypatch.setattr(sys, "argv", [
        "danish-asr-eval", "--model", "yoob-asr-pro-v1", "--backend", "yoob",
        "--yoob-cache", str(cache), "--max-samples", "2",
        "--audio-cache-dir", str(tmp_path / "audio"),
        "--out-dir", str(tmp_path / "results"), "--outputs-dir", str(tmp_path / "outputs"),
    ])
    cli.main()
    result = json.loads((tmp_path / "results/yoob-asr-pro-v1.json").read_text())
    output = tmp_path / "outputs/yoob-asr-pro-v1"
    assert result["mean_wer"] == result["mean_cer"] == 0
    assert result["model"] == "[yoob-asr-pro-v1](https://yoob.com/speech-to-text/)"
    assert result["access"] == "proprietary" and result["speed_x"] is None
    for spec in specs.values():
        assert len((output / f"{spec.column}.jsonl").read_text().splitlines()) == 2
    meta = json.loads((output / "meta.json").read_text())
    assert meta["endpoint"] == ENDPOINT and meta["target_language"] == "da"
    assert meta["spoken_numbers"] is True
    assert len(cache.read_text().splitlines()) == 10


def test_legacy_cache_is_rejected_before_repeating_requests(tmp_path):
    legacy = {"path": "clip.wav", "model": "yoob-asr-pro-v1", "language": "da", "text": "hej"}
    (tmp_path / "yoob.jsonl").write_text(json.dumps(legacy) + "\n")
    fake = FakeRequests()
    with pytest.raises(ValueError, match="Invalid Yoob cache entry"):
        backend(tmp_path, fake)
    assert not fake.calls
