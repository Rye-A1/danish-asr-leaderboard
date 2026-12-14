"""Unit tests for update_space.py helper functions (no network required)."""
import json
import re
import sys
from datetime import date
from pathlib import Path

import pytest
import pandas as pd
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
from update_space import (
    ANNOTATED_OPENNESS_KEYS,
    MODEL_METADATA,
    SEO_MARKER,
    THUMBNAIL_SIZE,
    _api_docs_url,
    _download_history,
    _download_series,
    _release_date,
    _fmt_size,
    _model_license,
    _official_size,
    _openness,
    _parse_model,
    _size_from_name,
    bake_seo,
    build_leaderboard_json,
    build_models_py,
    build_seo_payload,
    generate_cover_image,
    load_leaderboard_df,
    validate_entry_profiles,
)


def test_proprietary_models_have_no_openness_points():
    """API docs and product announcements are not model cards or open artifacts."""
    openness = _openness("gpt-transcribe", False, "proprietary", "")
    assert all(value is None for value in openness.values())


@pytest.mark.parametrize("name, tag", [
    ("RyeAI/ekko-v1-tiny", "ekko-composite-model-terms"),
    ("3dio-ai/svale-110M", "other"),
    ("3dio-ai/svale-600M", "nvidia-open-model-license"),
    ("CoRal-project/roest-v2-wav2vec2-1B", "openrail"),
    ("CoRal-project/roest-v2-wav2vec2-2B", "openrail"),
    ("CoRal-project/roest-v3-wav2vec2-315m", "openrail"),
    ("CoRal-project/roest-v3-whisper-1.5b", "openrail"),
    ("nvidia/parakeet-rnnt-110m-da-dk", "other"),
    ("nvidia/nemotron-3.5-asr-streaming-0.6b", "other"),
])
def test_reviewed_commercial_redistribution_licences(name, tag):
    assert _openness(name, True, "open", tag)["license"].startswith("https://")


def test_custom_licence_evidence_does_not_override_noncommercial_relicensing():
    assert _openness("RyeAI/ekko-v1-tiny", True, "open", "cc-by-nc-4.0")["license"] is None
    assert _openness("unreviewed/model", True, "open", "other")["license"] is None
    assert _openness("Harmonium/brage-v1", True, "open", "brage-v1-license")["license"] is None


@pytest.mark.parametrize("tag, name, expected", [
    ("other", "nvidia-open-model-license", "nvidia-open-model-license"),
    ("other", "", "other"),
    ("apache-2.0", "unrelated-custom-name", "apache-2.0"),
])
def test_custom_licence_name_replaces_only_other_tag(monkeypatch, tag, name, expected):
    import update_space

    monkeypatch.setattr(update_space, "_model_metadata", lambda _model: {
        "tags": [f"license:{tag}"], "cardData": {"license_name": name},
    })
    assert _model_license("example/model") == expected


# ---------------------------------------------------------------------------
# _fmt_size
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("val, expected", [
    (2.0,   "2.0"),
    (1.7,   "1.7"),
    (24.0,  "24.0"),
    (0.315, "0.3"),     # 0.315 >= 0.1 → 1 dp
    (0.07,  "0.07"),    # sub-0.1 → 2 dp
    (0,     "—"),
    (None,  "—"),
    (float("nan"), "—"),
])
def test_fmt_size(val, expected):
    assert _fmt_size(val) == expected


# ---------------------------------------------------------------------------
# _size_from_name
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("name, expected", [
    ("mistralai/Voxtral-Small-24B-2507",    24.0),
    ("mistralai/Voxtral-Mini-3B-2507",       3.0),
    ("Qwen/Qwen3-ASR-1.7B",                  1.7),
    ("nvidia/NVIDIA-Nemotron-3.5-Transcribe-30B-A4B", 30.0),
    ("Qwen/Qwen3-30B-A3B",                  30.0),
    ("example/model-30B-a3.5B",             30.0),
    ("example/model-A4B",                    None),
    ("example/saga2B",                       2.0),
    ("nvidia/parakeet-tdt-0.6b-v3",          0.6),
    ("CoRal-project/roest-v3-wav2vec2-315m", 0.315),
    ("CoRal-project/roest-v2-wav2vec2-2B",   2.0),
    ("openai/whisper-large-v3",             None),   # no size in name
    ("syvai/hviske-v5",                     None),   # no size in name
    ("scribe_v2",                           None),   # API model, no size
])
def test_size_from_name(name, expected):
    assert _size_from_name(name) == expected


# ---------------------------------------------------------------------------
# _official_size — 3-tier precedence
# ---------------------------------------------------------------------------
def test_official_size_manual_override():
    # Manual OFFICIAL_SIZE takes highest priority
    assert _official_size("syvai/hviske-v5", 999.0) == "2.0"
    assert _official_size("openai/whisper-large-v3", 999.0) == "2.0"


def test_official_size_from_name():
    # Size in model name beats safetensors count
    result = _official_size("mistralai/Voxtral-Small-24B-2507", 24.3)
    assert result == "24.0"


def test_official_size_uses_total_parameters_for_moe_models():
    assert _official_size("nvidia/NVIDIA-Nemotron-3.5-Transcribe-30B-A4B", 33.698) == "30.0"
    assert _official_size("example/model-A4B", 30.0) == "30.0"


def test_official_size_fallback_to_params():
    # No name match and not in OFFICIAL_SIZE → use params_b
    result = _official_size("some/unknown-model", 8.0)
    assert result == "8.0"


def test_official_size_api_model():
    assert _official_size("scribe_v2", None) == "—"
    assert _official_size("gpt-4o-transcribe-benchmark", None) == "—"


# ---------------------------------------------------------------------------
# _api_docs_url
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("name, key_fragment", [
    ("scribe_v2",                      "elevenlabs.io"),
    ("gpt-4o-transcribe-benchmark",    "platform.openai.com"),
    ("gpt-4o-mini-transcribe-benchmark", "platform.openai.com"),
    ("chirp_3",                        "cloud.google.com"),
    ("soniox-v1",                      "soniox.com"),
    ("azure-da-speech",                "microsoft.com"),
    ("voxtral-mini-transcribe-3-0",   "docs.mistral.ai"),
    ("voxtral-small-transcribe-3-0",  "docs.mistral.ai"),
    # "transcribe" alone should NOT match the scribe_v key
    ("some-transcribe-model",          ""),
])
def test_api_docs_url(name, key_fragment):
    url = _api_docs_url(name)
    assert key_fragment in url


# ---------------------------------------------------------------------------
# Openness annotations
# ---------------------------------------------------------------------------
def test_every_result_has_openness_metadata():
    """Each model needs all four annotated openness fields: an evidence URL or null."""
    results = Path(__file__).resolve().parent.parent / "results"
    for f in results.glob("*.json"):
        name, _ = _parse_model(json.loads(f.read_text(encoding="utf-8"))["model"])
        entry = MODEL_METADATA.get(name, {})
        for key in ANNOTATED_OPENNESS_KEYS:
            assert key in entry, f"{name}: add {key!r} to scripts/model_metadata.json"
            url = entry[key]
            assert url is None or url.startswith("https://"), f"{name}: {key} = {url!r}"


def test_published_entries_have_one_model_and_one_system_per_base():
    results = Path(__file__).resolve().parent.parent / "results"
    names = [json.loads(path.read_text(encoding="utf-8"))["model"]
             for path in results.glob("*.json")]
    validate_entry_profiles(pd.DataFrame({"model": names}))
    assert MODEL_METADATA["Harmonium/brage-v1"]["entry_kind"] == "system"
    assert MODEL_METADATA["danish-foundation-models/edda-v0.2-large"]["entry_kind"] == "model"
    assert MODEL_METADATA["danish-foundation-models/edda-v0.2-large"]["configuration"] == "Beam 5"
    assert MODEL_METADATA["syvai/hviske-v6"]["configuration"] == "Beam 2"
    assert MODEL_METADATA["capacit-ai/saga-2-m"]["entry_kind"] == "model"


def test_entry_profile_rejects_second_submission_in_same_category(monkeypatch):
    import update_space

    metadata = {
        "example/asr": {"entry_kind": "model"},
        "example/asr+greedy": {"entry_kind": "model", "base_model": "example/asr"},
        "example/asr+beam": {"entry_kind": "model", "base_model": "example/asr",
                              "configuration": "Beam 5"},
        "example/asr+lm": {"entry_kind": "system", "base_model": "example/asr",
                            "configuration": "Beam + LM"},
        "example/asr+rerank": {"entry_kind": "system", "base_model": "example/asr",
                                "configuration": "Reranked"},
    }
    monkeypatch.setattr(update_space, "MODEL_METADATA", metadata)
    with pytest.raises(ValueError, match="both submit a model result"):
        validate_entry_profiles(pd.DataFrame({"model": ["example/asr", "example/asr+greedy"]}))
    with pytest.raises(ValueError, match="both submit a model result"):
        validate_entry_profiles(pd.DataFrame({"model": ["example/asr", "example/asr+beam"]}))
    validate_entry_profiles(pd.DataFrame({"model": ["example/asr+beam", "example/asr+lm"]}))
    with pytest.raises(ValueError, match="both submit a system result"):
        validate_entry_profiles(pd.DataFrame({"model": ["example/asr+lm", "example/asr+rerank"]}))


def test_model_backlinks_use_base_checkpoint_for_system_variant():
    data = {"wer": [{"name": "example/asr+lm", "base_model": "example/asr",
                     "url": "https://huggingface.co/example/asr"}]}
    models_py = build_models_py(data)
    assert "'example/asr'" in models_py
    assert "example/asr+lm" not in models_py


def test_huggingface_variant_must_name_its_linked_base(monkeypatch):
    import update_space

    monkeypatch.setattr(update_space, "MODEL_METADATA", {
        "example/asr+lm": {"entry_kind": "system", "configuration": "Beam + LM"},
    })
    linked = "[example/asr+lm](https://huggingface.co/example/asr)"
    with pytest.raises(ValueError, match="base_model must match"):
        validate_entry_profiles(pd.DataFrame({"model": [linked]}))


# ---------------------------------------------------------------------------
# _parse_model
# ---------------------------------------------------------------------------
def test_parse_model_markdown_link():
    name, url = _parse_model("[openai/whisper-large-v3](https://huggingface.co/openai/whisper-large-v3)")
    assert name == "openai/whisper-large-v3"
    assert url == "https://huggingface.co/openai/whisper-large-v3"


def test_parse_model_plain():
    name, url = _parse_model("scribe_v2")
    assert name == "scribe_v2"
    assert url == ""


def test_parse_model_non_string():
    name, url = _parse_model(None)
    assert url == ""


def test_public_ekko_tiny_is_visible_but_private_ryeai_candidates_are_not(monkeypatch):
    import update_space

    rows = pd.DataFrame({"model": [
        "[RyeAI/ekko-v1-tiny](https://huggingface.co/RyeAI/ekko-v1-tiny)",
        "RyeAI/krumme-v1",
        "syvai/hviske-v5.2",
        "danish-foundation-models/edda-v0.2",
    ]})
    monkeypatch.setattr(update_space.pd, "read_parquet", lambda _path: rows)

    visible = load_leaderboard_df()
    assert [_parse_model(cell)[0] for cell in visible["model"]] == [
        "RyeAI/ekko-v1-tiny", "danish-foundation-models/edda-v0.2",
    ]


def test_leaderboard_json_includes_hf_downloads(monkeypatch):
    import update_space

    monkeypatch.setattr(update_space, "_provider_logo", lambda _org: "")
    monkeypatch.setattr(update_space, "_model_license", lambda _model: "apache-2.0")
    monkeypatch.setattr(update_space, "_model_downloads", lambda _model: 1_234)
    monkeypatch.setattr(update_space, "_model_download_history", lambda _model: ())
    monkeypatch.setattr(update_space, "_bootstrap_cis", lambda: {})
    rows = pd.DataFrame([{
        "model": "[example/asr](https://huggingface.co/example/asr)",
        "access": "open",
        "params_b": 1.0,
        "mean_wer": 10.0,
        "mean_cer": 5.0,
        "speed_x": 20.0,
        "submitted": "2026-09-14",
    }, {
        "model": "hosted-api-model",
        "access": "proprietary",
        "params_b": 0.0,
        "mean_wer": 11.0,
        "mean_cer": 6.0,
        "submitted": "2026-09-14",
    }])

    data = build_leaderboard_json(rows)

    for table in ("wer", "cer"):
        by_name = {row["name"]: row for row in data[table]}
        assert by_name["example/asr"]["hf_downloads"] == 1_234
        assert by_name["example/asr"]["hf_download_history"] == []
        assert by_name["hosted-api-model"]["hf_downloads"] is None


def test_nemotron_total_size_reaches_leaderboard_data(monkeypatch):
    import update_space

    monkeypatch.setattr(update_space, "_model_metadata", lambda _model: {})
    monkeypatch.setattr(update_space, "_provider_logo", lambda _org: "")
    monkeypatch.setattr(update_space, "_model_license", lambda _model: "")
    monkeypatch.setattr(update_space, "_model_downloads", lambda _model: None)
    monkeypatch.setattr(update_space, "_model_download_history", lambda _model: ())
    monkeypatch.setattr(update_space, "_bootstrap_cis", lambda: {})
    result = json.loads((Path(__file__).resolve().parent.parent
                         / "results/nvidia__NVIDIA-Nemotron-3__5-Transcribe-30B-A4B.json").read_text())
    data = build_leaderboard_json(pd.DataFrame([result]))
    assert result["params_b"] == 33.698
    assert data["wer"][0]["size"] == data["cer"][0]["size"] == "30.0"


def test_soniox_result_includes_provider_icon(monkeypatch):
    import update_space

    monkeypatch.setattr(update_space, "_bootstrap_cis", lambda: {})
    result = json.loads((Path(__file__).resolve().parent.parent
                         / "results/soniox-stt-async-v5.json").read_text(encoding="utf-8"))
    data = build_leaderboard_json(pd.DataFrame([result]))
    for table in ("wer", "cer"):
        assert data[table][0]["logo"] == "https://soniox.com/icons/favicon-96x96.png"


def test_syv_history_keeps_one_current_leaderboard_row(monkeypatch):
    import update_space

    monkeypatch.setattr(update_space, "_bootstrap_cis", lambda: {})
    current = json.loads((Path(__file__).resolve().parent.parent
                          / "results/syv-transcribe.json").read_text(encoding="utf-8"))
    data = build_leaderboard_json(pd.DataFrame([current]))
    assert _release_date("syv-transcribe") == "2026-06-24"

    for table in ("wer", "cer"):
        assert len(data[table]) == 1
        row = data[table][0]
        assert row["mean_wer"] == current["mean_wer"]
        assert row["released"] == "2026-10-14"
        assert row["date_basis"] == "score"
        assert sorted((h["submitted"], h["mean_wer"]) for h in row["history"]) == [
            ("2026-06-23", 10.97),
            ("2026-09-25", 9.79),
        ]


def test_download_series_preserves_missing_snapshots():
    history = {
        "snapshots": [
            {"date": "2026-09-12", "downloads": {"example/asr": 100}},
            {"date": "2026-09-13", "downloads": {}},
            {"date": "2026-09-14", "downloads": {"example/asr": 125}},
        ]
    }

    assert _download_series("example/asr", history) == [100, None, 125]


def test_download_history_prefers_published_dataset(monkeypatch):
    import update_space

    class Response:
        ok = True

        @staticmethod
        def json():
            return {"snapshots": [{"date": "2026-09-15", "downloads": {"example/asr": 123}}]}

    monkeypatch.setattr(update_space.requests, "get", lambda *_args, **_kwargs: Response())
    update_space._download_history.cache_clear()
    try:
        assert _download_history()["snapshots"][0]["downloads"]["example/asr"] == 123
    finally:
        update_space._download_history.cache_clear()


def test_generate_cover_image(tmp_path):
    out = tmp_path / "cover.jpeg"
    data = {
        "updated": "2026-06-23",
        "wer": [
            {"name": "alpha/model-a", "mean_wer": 7.12, "mean_cer": 2.91, "speed_x": 18.4},
            {"name": "beta/model-b", "mean_wer": 7.48, "mean_cer": 3.05, "speed_x": 12.1},
            {"name": "gamma/model-c", "mean_wer": 8.04, "mean_cer": 3.44, "speed_x": 9.7},
        ],
        "cer": [],
    }

    result = generate_cover_image(data, out)

    assert result == out
    assert out.exists()
    image = Image.open(out)
    assert image.size == THUMBNAIL_SIZE


# ── SEO payload ────────────────────────────────────────────────────────────
# The page builds its table in JavaScript, so the served HTML carries no model
# names. Structured data + a prose summary supply them without a second
# renderer, and without the visible table-swap that baking the rows caused.

SPACE_INDEX = Path(__file__).resolve().parent.parent / "huggingface" / "space" / "index.html"

_ROWS = {
    "updated": "2026-09-05",
    "wer": [
        {"rank": 1, "name": "syv-transcribe", "url": "", "access": "proprietary",
         "mean_wer": 11.05, "mean_cer": 5.22, "speed_x": None,
         "coral_conversation_wer": 1.0, "fleurs_da_wer": 1.0},
        {"rank": 2, "name": "syvai/hviske-v5", "url": "https://huggingface.co/syvai/hviske-v5",
         "access": "open", "mean_wer": 13.60, "mean_cer": 6.23, "speed_x": 155.8,
         "coral_conversation_wer": 1.0, "fleurs_da_wer": 1.0},
    ]
}


def test_json_ld_lists_every_model_with_scores():
    ld, _ = build_seo_payload(_ROWS)
    payload = json.loads(ld.removeprefix('<script type="application/ld+json">').removesuffix("</script>"))
    items = payload["mainEntity"]["itemListElement"]
    assert payload["mainEntity"]["numberOfItems"] == 2
    assert [i["name"] for i in items] == ["syv-transcribe", "syvai/hviske-v5"]
    assert "11.05%" in items[0]["description"]
    # a hosted API has no repo URL; emit no url rather than an empty one
    assert "url" not in items[0]
    assert items[1]["url"] == "https://huggingface.co/syvai/hviske-v5"


def test_summary_names_the_leader_and_the_best_open_model():
    _, summary = build_seo_payload(_ROWS)
    assert "syv-transcribe" in summary and "11.05%" in summary
    # the leader is proprietary, so the open-weights leader is called out too
    assert "open-weight" in summary and "syvai/hviske-v5" in summary


def test_summary_skips_the_open_line_when_the_leader_is_already_open():
    rows = {"wer": [dict(_ROWS["wer"][1], rank=1)]}
    _, summary = build_seo_payload(rows)
    assert "open-weight" not in summary


def test_bake_is_a_noop_without_data():
    assert bake_seo("<html></html>", {"wer": []}) == "<html></html>"


def test_bake_raises_when_the_marker_is_gone():
    """Fail loudly rather than silently shipping a page with no rankings in it."""
    with pytest.raises(ValueError, match="SEO"):
        bake_seo("<html><head></head><body></body></html>", _ROWS)


def test_index_html_still_has_the_marker_and_head():
    """Guards the real file: losing the marker would make the deploy step a
    silent no-op, and the regression would only surface in rankings later."""
    src = SPACE_INDEX.read_text(encoding="utf-8")
    assert SEO_MARKER in src
    assert "</head>" in src


def test_methodology_is_reachable_under_info_with_data_changes():
    src = SPACE_INDEX.read_text(encoding="utf-8")
    assert 'data-tab="info"' in src
    assert 'data-info-tab="methodology"' in src
    assert 'data-info-tab="about"' in src
    assert 'id="tab-methodology"' in src
    assert src.index('id="tab-methodology"') < src.index("Methodology &amp; data changes")


def test_every_release_date_is_empty_or_a_real_iso_date():
    """The Over Time chart plots `released`, so each value must parse as a date.

    This used to read the generated huggingface/space/leaderboard.json, which is
    no longer tracked. model_metadata.json is the hand-maintained source, so a typo'd or
    half-written date is the regression that actually happens — and it would
    otherwise surface only as a model silently missing from the chart.

    An empty value is legitimate: a hosted API with no published date and no HF
    repo to read one from is left off the chart and counted in the panel rather
    than given a guessed date.
    """
    for name, entry in MODEL_METADATA.items():
        released = entry.get("released", {}).get("date", "")
        assert released == "" or re.fullmatch(r"\d{4}-\d{2}-\d{2}", released), (
            f"{name} -> {released!r}")
        if released:
            date.fromisoformat(released)        # rejects 2026-13-45
        assert _release_date(name) == released, name


def test_an_unlisted_model_gets_no_date_rather_than_a_guess():
    assert _release_date("some-org/model-nobody-listed") == ""


def test_saga2_release_date_is_tracked():
    assert _release_date("capacit-ai/saga-2-m") == "2026-09-13"


def test_bake_injects_into_head_and_marker():
    src = SPACE_INDEX.read_text(encoding="utf-8")
    out = bake_seo(src, _ROWS)
    assert 'application/ld+json' in out.split("</head>")[0]
    assert SEO_MARKER not in out
    assert "syv-transcribe" in out


def test_summary_date_comes_from_the_payload_not_the_clock():
    """The footer renders data.updated; taking the date from the clock here
    would let the two disagree either side of midnight."""
    _, summary = build_seo_payload(_ROWS)
    assert "5 September 2026" in summary
    ld, _ = build_seo_payload(_ROWS)
    payload = json.loads(ld.removeprefix('<script type="application/ld+json">').removesuffix("</script>"))
    assert payload["dateModified"] == "2026-09-05"


def test_yoob_submission_keeps_identity_links_and_dates_consistent(monkeypatch):
    import update_space

    root = Path(__file__).resolve().parent.parent
    result = json.loads((root / "results/yoob-asr-pro-v1.json").read_text())
    meta = json.loads((root / "outputs/yoob-asr-pro-v1/meta.json").read_text())
    monkeypatch.setattr(update_space, "_bootstrap_cis", lambda: {})
    board = build_leaderboard_json(pd.DataFrame([result]))
    for metric in ("wer", "cer"):
        row, = board[metric]
        assert row["name"] == meta["model"] == "yoob-asr-pro-v1"
        assert update_space._slugify(row["name"]) == "yoob-asr-pro-v1"
        assert row["entry_kind"] == "system" and row["configuration"] == "Hosted API"
        assert row["url"] == "https://yoob.com/speech-to-text/"
        assert row["logo"] == "https://yoob.com/favicon.ico"
        assert row["access"] == "proprietary" and row["speed_x"] is None
        assert row["size"] == "—"
        assert row["submitted"] == row["released"] == meta["submitted"] == "2026-12-11"
        assert row["date_basis"] == "score"
