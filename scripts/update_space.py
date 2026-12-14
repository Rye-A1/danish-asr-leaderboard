#!/usr/bin/env python3
"""Build and deploy the static HTML Space.

Bakes leaderboard.json and models.py from the results parquet, resolving
provider logos and formatting sizes server-side, then uploads static files and
removes obsolete gradio files from the Space repo.

Usage:
  python scripts/update_space.py

Requires HF_TOKEN with write access to the RyeAI org:
  export HF_TOKEN=hf_...
"""
from __future__ import annotations

import functools
import json
import os
from html import escape as html_escape
import re
import sys
import tempfile
from datetime import date, datetime
from pathlib import Path
from urllib.parse import urlparse

import numpy as np
import pandas as pd
import requests
from huggingface_hub import HfApi, get_token
from PIL import Image, ImageDraw, ImageFont

SPACE_REPO_ID   = "RyeAI/danish-asr-leaderboard"
DATASET_REPO_ID = "RyeAI/danish-asr-leaderboard"
DATASET_PARQUET = "hf://datasets/RyeAI/danish-asr-leaderboard/data/results.parquet"
# Sample-level bootstrap CIs, precomputed from the raw outputs by
# scripts/compute_ci.py (too expensive to recompute on every deploy).
DATASET_CI_JSON = "https://huggingface.co/datasets/RyeAI/danish-asr-leaderboard/resolve/main/data/ci.json"
DATASET_DOWNLOAD_HISTORY_JSON = "https://huggingface.co/datasets/RyeAI/danish-asr-leaderboard/resolve/main/data/hf_downloads.json"
REPO_ROOT = Path(__file__).resolve().parent.parent
SPACE_DIR = REPO_ROOT / "huggingface" / "space"
RESULTS_DIR = REPO_ROOT / "results"
DOWNLOAD_HISTORY_PATH = REPO_ROOT / "huggingface" / "hf_downloads.json"
DOWNLOAD_HISTORY_WINDOW = 90

UPLOAD = ["index.html", "leaderboard.json", "compare_data.json", "models.py", "README.md", "cover.jpeg"]
OBSOLETE = ["app.py", "requirements.txt"]

# Orgs to drop from the published board (case-insensitive match on the model's
# "<org>/..." prefix). Keep private RyeAI candidates hidden until released.
EXCLUDE_ORGS = {"ryeai"}
# Public models within an otherwise excluded org. Add only after the model
# weights are anonymously downloadable and its benchmark has been verified.
PUBLIC_ORG_MODELS = {"ryeai/ekko-v1-tiny"}
# Specific models to drop from the board (case-insensitive, exact model name).
EXCLUDE_MODELS = {"syvai/hviske-v5.2"}

# Hosted/API models have no HF repo, so the "huggingface.co/<name>" link 404s.
# Point them at the provider's docs instead (substring match on the model name,
# case-insensitive). Unmatched API models get no link rather than a broken one.
PROVIDER_DOCS = {
    "scribe_v": "https://elevenlabs.io/docs/capabilities/speech-to-text",
    "gpt-4o": "https://platform.openai.com/docs/guides/speech-to-text",
    "chirp": "https://cloud.google.com/speech-to-text/v2/docs/chirp_3-model",
    "soniox": "https://soniox.com/docs/stt/get-started/transcribe-audio-file",
    "azure": "https://learn.microsoft.com/azure/ai-services/openai/concepts/models",
    "syv-transcribe": "https://platform.syv.ai",
    "saga-2-l": "https://capacit.com",
    "ordbogen": "https://odincore.ai/docs/models/ordbogen-whisper",
    # Distinct from the "gpt-4o" key above: gpt-transcribe is a separate model
    # with its own docs page, and its name contains no "gpt-4o" substring, so
    # without this entry it would render with no link and no logo at all.
    "gpt-transcribe": "https://developers.openai.com/api/docs/models/gpt-transcribe",
    "voxtral-mini-transcribe-3-0": "https://docs.mistral.ai/models/voxtral-mini-transcribe-3-0",
    "voxtral-small-transcribe-3-0": "https://docs.mistral.ai/models/voxtral-small-transcribe-3-0",
    "yoob": "https://yoob.com/speech-to-text/",
}

# Logos for hosted/API models (no HF avatar). Same substring keys as PROVIDER_DOCS.
PROVIDER_LOGO = {
    "scribe_v": "https://elevenlabs.io/_next/image?url=https%3A%2F%2Feleven-public-cdn.elevenlabs.io%2Fpayloadcms%2Felevenlabs-official-logo-11-icon.webp&w=1920&q=95",
    "soniox": "https://soniox.com/icons/favicon-96x96.png",
    "syv-transcribe": "https://syv.ai/_next/image?url=%2F7.png&w=256&q=75",
    "ordbogen": "https://odincore.ai/apple-touch-icon.png",
    # The API docs' own favicon (48x48, blue ground, transparent corners) rather
    # than the HF "openai" org avatar — these rows are the hosted API, not the
    # open-weights repos, and the blue mark is how the product presents itself.
    "gpt-4o": "https://developers.openai.com/favicon.png",
    "gpt-transcribe": "https://developers.openai.com/favicon.png",
    "voxtral-mini-transcribe-3-0": "https://mistral.ai/favicon.ico",
    "voxtral-small-transcribe-3-0": "https://mistral.ai/favicon.ico",
    "yoob": "https://yoob.com/favicon.ico",
}

# API models that have an HF org — fall back to that org's avatar when there is
# no explicit PROVIDER_LOGO entry (which takes precedence).
PROVIDER_HF_ORG: dict[str, str] = {
    "saga-2-l": "capacit-ai",
}

# Hand-maintained per-model metadata. See CONTRIBUTING.md.
MODEL_METADATA_PATH = Path(__file__).resolve().parent / "model_metadata.json"
MODEL_METADATA = json.loads(MODEL_METADATA_PATH.read_text(encoding="utf-8"))

# Licences counted here permit commercial reuse and redistribution of the model.
# Attribution and use conditions may still apply. NC variants do not qualify;
# model-specific OpenRAIL and composite terms need reviewed evidence below.
# Keyed by HF licence tag -> terms.
OPEN_LICENSES = {
    "apache-2.0": "https://www.apache.org/licenses/LICENSE-2.0",
    "mit": "https://opensource.org/license/mit",
    "bsd-2-clause": "https://opensource.org/license/bsd-2-clause",
    "bsd-3-clause": "https://opensource.org/license/bsd-3-clause",
    "mpl-2.0": "https://www.mozilla.org/en-US/MPL/2.0/",
    "gpl-3.0": "https://www.gnu.org/licenses/gpl-3.0.html",
    "lgpl-3.0": "https://www.gnu.org/licenses/lgpl-3.0.html",
    "agpl-3.0": "https://www.gnu.org/licenses/agpl-3.0.html",
    "cc0-1.0": "https://creativecommons.org/publicdomain/zero/1.0/",
    "cc-by-4.0": "https://creativecommons.org/licenses/by/4.0/",
    "cc-by-sa-4.0": "https://creativecommons.org/licenses/by-sa/4.0/",
    "nvidia-open-model-license": "https://www.nvidia.com/en-us/agreements/enterprise-software/nvidia-open-model-license/",
    "openmdw-1.1": "https://openmdw.ai/license/1-1/",
    "unlicense": "https://unlicense.org/",
}

# The six openness criteria, in display order. weights and license are derived
# (HF repo + licence tag); the other four are annotated in model_metadata.json.
OPENNESS_KEYS = ("weights", "license", "training_code", "training_data", "model_card", "paper")
ANNOTATED_OPENNESS_KEYS = OPENNESS_KEYS[2:]

_MD_LINK = re.compile(r"\[([^\]]+)\]\((https?://[^)]+)\)")
# A size the model advertises in its own name: 24B, 1.7B, 0.6b, 315m, …
_SIZE_IN_NAME = re.compile(r"(\d+(?:\.\d+)?)\s*([bBmM])(?![a-zA-Z])")

# Manual size overrides (in B), highest precedence. For models whose official
# size isn't in their name and differs from the safetensors count. Keyed by the
# exact model name as it appears on the board.
OFFICIAL_SIZE: dict[str, float] = {
    "syvai/hviske-v5": 2.0,
    "syvai/hviske-v5.3": 2.0,
    "syvai/hviske-v3-conversation": 2.0,
    "capacit-ai/saga": 1.7,
    "pluttodk/milo-asr": 1.7,
    "microsoft/VibeVoice-ASR-HF": 8.0,
    "facebook/seamless-m4t-v2-large": 2.0,
    "openai/whisper-large-v3": 2.0,
}

# 1200x630 = the OG/social-card standard. Content is centred so the card still
# reads when messengers (Slack/Mattermost/iMessage) crop it to a square thumbnail
# — the centred 630px zone is the safe area, and the stat row is sized to fit it.
THUMBNAIL_SIZE = (1200, 630)
# Everything is drawn at SS times final size and LANCZOS-downsampled, which is
# what makes the rounded corners and tight type read as crisp rather than jagged.
THUMBNAIL_SS = 3
THUMBNAIL_BG = (8, 7, 11)
THUMBNAIL_TEXT = (255, 255, 255)
THUMBNAIL_MUTED = (198, 176, 187)
THUMBNAIL_STAT = (255, 176, 191)
THUMBNAIL_STAT_LABEL = (152, 126, 140)
THUMBNAIL_RED = (198, 12, 46)
# Mesh gradient: additive radial sources over a near-black base, as
# (cx_frac, cy_frac, radius_frac_of_width, rgb, strength, falloff). A crimson
# bloom low-left, a violet counter-tone top-right, and a soft rose behind the
# title — enough variation that the field never reads as a flat wash.
THUMBNAIL_GLOWS = [
    (0.12, 0.86, 0.86, (212, 18, 52), 0.50, 2.3),
    (0.46, 0.52, 0.60, (136, 18, 64), 0.28, 2.2),
    (0.94, 0.08, 0.60, (66, 24, 100), 0.30, 2.7),
    (0.86, 0.90, 0.50, (160, 30, 76), 0.22, 2.4),
    (0.50, -0.16, 0.52, (255, 194, 208), 0.06, 2.0),
]
THUMBNAIL_GRAIN = 7.0
THUMBNAIL_VIGNETTE = 0.40
# Vendored so the card renders identically here and on the deploy runner; see
# assets/fonts/NOTICE. Falls back to system fonts if the directory is missing.
FONT_DIR = Path(__file__).resolve().parent.parent / "assets" / "fonts"
FONT_BOLD, FONT_MEDIUM, FONT_REGULAR = "Roboto-Bold.ttf", "Roboto-Medium.ttf", "Roboto-Regular.ttf"
THUMBNAIL_OUT = SPACE_DIR / "cover.jpeg"


@functools.lru_cache(maxsize=1)
def _bootstrap_cis() -> dict:
    """Precomputed sample-level bootstrap CIs, keyed by output slug.

    Empty dict if the file isn't published yet — the page falls back to showing
    no interval rather than a coarse dataset-level one.
    """
    try:
        r = requests.get(DATASET_CI_JSON, timeout=10)
        if r.ok:
            return r.json()
        print(f"  WARNING: no ci.json (HTTP {r.status_code}) — CIs omitted", file=sys.stderr)
    except Exception as exc:
        print(f"  WARNING: could not fetch ci.json ({exc}) — CIs omitted", file=sys.stderr)
    return {}


def _slugify(model_id: str) -> str:
    """Match danish_asr_leaderboard.results.slugify (outputs/ file naming)."""
    return re.sub(r"[^a-zA-Z0-9_-]", "__", model_id.strip("/"))


@functools.lru_cache(maxsize=256)
def _score_history(model_id: str) -> list[dict]:
    """Older dated evaluations from the model's result JSON, if present."""
    path = RESULTS_DIR / f"{_slugify(model_id)}.json"
    if not path.exists():
        return []
    return json.loads(path.read_text(encoding="utf-8")).get("history", [])


@functools.lru_cache(maxsize=256)
def _provider_logo(org: str) -> str:
    """Best-effort HF avatar URL for an org/user handle (cached per run)."""
    for kind in ("organizations", "users"):
        try:
            r = requests.get(
                f"https://huggingface.co/api/{kind}/{org}/avatar", timeout=4
            )
            if r.ok:
                url = r.json().get("avatarUrl")
                if url:
                    return url
        except Exception:
            continue
    return ""


@functools.lru_cache(maxsize=256)
def _model_metadata(model_id: str) -> dict:
    """Model metadata from Hugging Face, or an empty dict if unavailable."""
    try:
        r = requests.get(f"https://huggingface.co/api/models/{model_id}", timeout=4)
        if r.ok:
            return r.json()
    except Exception:
        pass
    return {}


def _model_license(model_id: str) -> str:
    """Licence tag or named custom licence from the HF repo, if available.

    Read live from the Hub (same approach as the org avatars) rather than stored
    in the result JSONs, so a re-licensed model corrects itself on the next
    deploy instead of going stale. Hosted API models have no repo — they get ''
    and render as an em dash.
    """
    metadata = _model_metadata(model_id)
    for tag in metadata.get("tags", []):
        if tag.startswith("license:"):
            license_tag = tag.split(":", 1)[1]
            if license_tag == "other":
                name = (metadata.get("cardData") or {}).get("license_name")
                if isinstance(name, str) and name.strip():
                    return name.strip()
            return license_tag
    return ""


@functools.lru_cache(maxsize=1)
def _download_history() -> dict:
    """Published daily snapshots, with the repository seed as a fallback."""
    try:
        response = requests.get(DATASET_DOWNLOAD_HISTORY_JSON, timeout=10)
        if response.ok:
            return response.json()
    except Exception:
        pass
    try:
        return json.loads(DOWNLOAD_HISTORY_PATH.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {"snapshots": []}


def _download_series(model_id: str, history: dict) -> list[int | None]:
    """Return a model's daily download values, preserving missing snapshots."""
    values: list[int | None] = []
    for snapshot in history.get("snapshots", []):
        value = snapshot.get("downloads", {}).get(model_id)
        try:
            downloads = int(value)
        except (TypeError, ValueError):
            values.append(None)
            continue
        values.append(downloads if downloads >= 0 else None)
    return values


@functools.lru_cache(maxsize=256)
def _model_download_history(model_id: str) -> tuple[int | None, ...]:
    """The most recent daily download values sent to the static Space."""
    series = _download_series(model_id, _download_history())[-DOWNLOAD_HISTORY_WINDOW:]
    return tuple(series) if any(value is not None for value in series) else ()


def _model_downloads(model_id: str) -> int | None:
    """Latest recorded rolling 30-day Hub download count, with a live fallback."""
    for downloads in reversed(_model_download_history(model_id)):
        if downloads is not None:
            return downloads
    value = _model_metadata(model_id).get("downloads")
    try:
        downloads = int(value)
    except (TypeError, ValueError):
        return None
    return downloads if downloads >= 0 else None


def _openness(name: str, is_repo: bool, access: str, license: str) -> dict[str, str | None]:
    """Evidence link per openness criterion, or None where it is not met.

    Open weights and open licence use the live HF repo and licence tag. Reviewed
    evidence for a model-specific licence is allowed only with the custom tags
    below; a later NC tag will therefore remove the point. The other four
    criteria come from model_metadata.json.
    """
    if access == "proprietary":
        return dict.fromkeys(OPENNESS_KEYS)

    downloadable = (is_repo and access == "open"
                    and _model_metadata(name).get("gated") != "manual")
    ann = MODEL_METADATA.get(name, {})
    tag = license.lower().strip() if license else ""
    license_url = OPEN_LICENSES.get(tag)
    if not license_url and tag in {"other", "openrail", "ekko-composite-model-terms"}:
        license_url = ann.get("license_evidence")
    return {
        "weights": f"https://huggingface.co/{name}" if downloadable else None,
        "license": license_url if is_repo else None,
        **{key: ann.get(key) or None for key in ANNOTATED_OPENNESS_KEYS},
    }


def _release_date(model_id: str) -> str:
    """ISO release date for a model, or '' if there is no entry for it.

    Looked up exactly. The suffixed run names the harness produces
    ("gpt-4o-transcribe-benchmark") carry their own entries, so the substring
    fallback this used to have was never reached -- and it would have resolved
    "syvai/hviske-v5.1" to whichever of "syvai/hviske-v5" came first.
    """
    return MODEL_METADATA.get(model_id, {}).get("released", {}).get("date", "")


def _fmt_size(x) -> str:
    """1 decimal (2 for sub-0.1B), em dash for 0 / NaN (API models)."""
    try:
        v = float(x)
    except (TypeError, ValueError):
        return "—"
    if pd.isna(v) or v <= 0:
        return "—"
    return f"{v:.2f}" if v < 0.1 else f"{v:.1f}"


def _size_from_name(name: str) -> float | None:
    """Parameter count (in B) a model advertises in its own name, or None.

    e.g. ``Voxtral-Small-24B`` -> 24.0, ``Qwen3-ASR-1.7B`` -> 1.7,
    ``roest-v3-wav2vec2-315m`` -> 0.315. ``m``/``M`` is treated as millions.
    """
    # MoE names such as 30B-A4B use the A-prefixed size for active parameters.
    matches = [match.groups() for match in _SIZE_IN_NAME.finditer(name)
               if not re.search(r"(?:^|[-_/])[aA]\s*$", name[:match.start()])]
    if not matches:
        return None
    num, unit = matches[-1]
    val = float(num)
    return val / 1000.0 if unit in "mM" else val


def _official_size(name: str, params_b) -> str:
    """Manual override > size advertised in the model name > computed count."""
    if name in OFFICIAL_SIZE:
        return _fmt_size(OFFICIAL_SIZE[name])
    named = _size_from_name(name)
    return _fmt_size(named if named is not None else params_b)


def _api_docs_url(name: str) -> str:
    """Provider-docs URL for a hosted/API model name, or '' if unknown."""
    low = name.lower()
    for key, url in PROVIDER_DOCS.items():
        if key in low:
            return url
    return ""


def _api_logo(name: str) -> str:
    """Provider logo URL for a hosted/API model name, or '' if unknown."""
    low = name.lower()
    for key, url in PROVIDER_LOGO.items():
        if key in low:
            return url
    for key, org in PROVIDER_HF_ORG.items():
        if key in low:
            return _provider_logo(org)
    return ""


def _num(x) -> float | None:
    """JSON-safe float rounded to 2 decimal places, or None."""
    try:
        v = float(x)
        if pd.isna(v):
            return None
        return round(v, 2)
    except (TypeError, ValueError):
        return None


def _parse_model(cell: str) -> tuple[str, str]:
    """Return (display_name, url) from a markdown link cell."""
    if not isinstance(cell, str):
        return str(cell), ""
    m = _MD_LINK.fullmatch(cell.strip())
    if m:
        return m.group(1), m.group(2)
    return cell, ""


def validate_entry_profiles(df: pd.DataFrame) -> None:
    """Require one Model and one System submission at most per base model."""
    seen: dict[tuple[str, str], str] = {}
    for cell in df["model"]:
        name, url = _parse_model(cell)
        profile = MODEL_METADATA.get(name)
        if profile is None:
            raise ValueError(f"{name}: missing entry in scripts/model_metadata.json")
        kind = profile.get("entry_kind")
        if kind not in {"model", "system"}:
            raise ValueError(f"{name}: entry_kind must be model or system")
        base = profile.get("base_model", name)
        if not isinstance(base, str) or not base.strip():
            raise ValueError(f"{name}: base_model must be a nonempty model id")
        if url.startswith("https://huggingface.co/"):
            linked_model = urlparse(url).path.strip("/")
            if linked_model.casefold() != base.casefold():
                raise ValueError(f"{name}: base_model must match its Hugging Face model link")
        if kind == "system" and not profile.get("configuration"):
            raise ValueError(f"{name}: system submissions need a configuration label")
        key = (base.casefold(), kind)
        if key in seen:
            raise ValueError(
                f"{name} and {seen[key]} both submit a {kind} result for {base}"
            )
        seen[key] = name


def _is_hf_model_repo(name: str, url: str) -> bool:
    """Whether a leaderboard row points at a real HF model repository."""
    return bool(name and "/" in name and url.startswith("https://huggingface.co/"))


def build_models_py(data: dict) -> str:
    """Return the models.py content used by HF to backlink model cards."""
    model_names = sorted(
        {
            name
            for row in data["wer"]
            for url in [row.get("url", "")]
            for name in [row.get("base_model", row.get("name", ""))]
            if _is_hf_model_repo(name, url)
        },
        key=str.casefold,
    )
    body = ",\n".join(f'    {name!r}' for name in model_names)
    return (
        '"""Auto-generated list of models registered in the Danish ASR leaderboard."""\n\n'
        f"MODEL_NAMES = [\n{body}\n]\n"
    )


def load_leaderboard_df() -> pd.DataFrame:
    df = pd.read_parquet(DATASET_PARQUET)

    if "rtf" in df.columns and "speed_x" not in df.columns:
        df["speed_x"] = (1.0 / df["rtf"]).round(1)
        df = df.drop(columns=["rtf"])
    if "access" not in df.columns:
        df["access"] = "open"

    # Drop excluded orgs and models before ranking so ranks stay contiguous.
    if EXCLUDE_ORGS or EXCLUDE_MODELS:
        excl_models = {m.lower() for m in EXCLUDE_MODELS}
        public_models = {m.lower() for m in PUBLIC_ORG_MODELS}

        def _drop(cell) -> bool:
            name, _ = _parse_model(cell)
            org = name.split("/", 1)[0].lower() if "/" in name else ""
            return name.lower() in excl_models or (
                org in EXCLUDE_ORGS and name.lower() not in public_models
            )

        keep = ~df["model"].map(_drop)
        dropped = int((~keep).sum())
        df = df[keep].reset_index(drop=True)
        if dropped:
            print(f"  excluded {dropped} row(s) "
                  f"(orgs={sorted(EXCLUDE_ORGS)}, models={sorted(EXCLUDE_MODELS)})")

    return df


def build_leaderboard_json(df: pd.DataFrame) -> dict:

    def build_rows(df_sorted: pd.DataFrame, metric_cols: list[str]) -> list[dict]:
        rows = []
        for rank, (_, row) in enumerate(df_sorted.iterrows(), 1):
            name, url = _parse_model(row.get("model", ""))
            access = str(row.get("access", "open"))
            # "Has a slash" is not enough to mean "is an HF repo": ordbogen/whisper
            # is a hosted API whose name is org-shaped, and the slash heuristic sent
            # it to a huggingface.co URL that 404s. An explicit provider mapping
            # wins instead — but only for proprietary rows, so an open HF model
            # whose name happens to contain e.g. "azure" keeps its real repo link.
            docs = _api_docs_url(name) if access == "proprietary" else ""
            is_repo = "/" in name and not docs
            org = name.split("/", 1)[0] if is_repo else ""
            # Hosted/API models aren't HF repos → provider docs + logo, not a 404.
            if is_repo:
                logo = _provider_logo(org)
            else:
                url = docs
                logo = _api_logo(name)
            submitted = row.get("submitted")
            submitted_date = str(submitted)[:10] if pd.notna(submitted) else ""
            profile = MODEL_METADATA.get(name, {})
            base_model = profile.get("base_model", name)
            license = _model_license(base_model) if is_repo else ""
            openness = _openness(name, is_repo, access, license)
            plot_by_submission = (
                MODEL_METADATA.get(name, {}).get("released", {}).get("plot_by") == "submitted")
            entry: dict = {
                "rank": rank,
                "name": name,
                "entry_kind": profile.get("entry_kind", "model"),
                "base_model": base_model,
                "configuration": profile.get("configuration", ""),
                "url": url,
                "logo": logo,
                "access": access,
                "license": license,
                "openness": openness,
                "openness_score": sum(v is not None for v in openness.values()),
                # Hugging Face reports a rolling 30-day download count. It is
                # activity context, not a quality or historical trend metric.
                "hf_downloads": _model_downloads(base_model) if is_repo else None,
                "hf_download_history": list(_model_download_history(base_model)) if is_repo else [],
                "size": _official_size(base_model, row.get("params_b")),
                "submitted": submitted_date,
                "history": _score_history(name),
                # A mutable API is plotted at each score's evaluation date;
                # model_metadata.json retains its actual service launch date.
                "released": submitted_date if plot_by_submission else _release_date(name),
                "date_basis": "score" if plot_by_submission else "release",
            }
            for col in metric_cols:
                entry[col] = _num(row.get(col))
            # speed_x is a throughput measurement of *our* run. For a local model
            # that is a real property (inference on one A100). For a hosted API it
            # is network latency plus whatever concurrency our client happened to
            # use, so it says nothing about the vendor: ordbogen once published
            # 21.1x against gpt-4o's 8.6x purely because its backend had a thread
            # pool and the other did not. Rather than publish a number that invites
            # a comparison it cannot support, API rows render an em dash.
            if entry["access"] == "proprietary":
                entry["speed_x"] = None
            # Sample-level bootstrap CIs (see scripts/compute_ci.py). Only the
            # keys relevant to this table's metrics are attached.
            ci = _bootstrap_cis().get(_slugify(name), {})
            for col in metric_cols:
                bounds = ci.get(f"{col}_ci")
                if bounds:
                    # ci.json stores [lo, hi]; the page's appendCI() reads .lo/.hi,
                    # the same shape its own bootstrap produces. Emit that shape —
                    # an array silently renders no interval at all.
                    entry[f"{col}_ci"] = {"lo": bounds[0], "hi": bounds[1]}
            rows.append(entry)
        return rows

    wer_metrics = [
        "mean_wer", "mean_cer", "speed_x",
        "coral_conversation_wer", "coral_read_aloud_wer",
        "ftspeech_wer", "cv17_da_wer", "fleurs_da_wer",
    ]
    # mean_wer and speed_x belong here too: both tables show them as secondary
    # columns, and omitting them left every CER row with two empty cells.
    cer_metrics = [
        "mean_cer", "mean_wer", "speed_x",
        "coral_conversation_cer", "coral_read_aloud_cer",
        "ftspeech_cer", "cv17_da_cer", "fleurs_da_cer",
    ]

    wer_df = (df.dropna(subset=["mean_wer"])
                .sort_values("mean_wer", ascending=True)
                .reset_index(drop=True))
    cer_df = (df.dropna(subset=["mean_cer"])
                .sort_values("mean_cer", ascending=True)
                .reset_index(drop=True))

    return {
        "updated": date.today().isoformat(),
        "wer": build_rows(wer_df, wer_metrics),
        "cer": build_rows(cer_df, cer_metrics),
    }


def _load_font(name: str, size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    """Vendored Roboto first; system sans only if the repo copy is unavailable."""
    candidates = [FONT_DIR / name]
    stem = {FONT_BOLD: "Bold", FONT_MEDIUM: "Bold", FONT_REGULAR: ""}[name]
    candidates += [
        Path(f"/System/Library/Fonts/Supplemental/Arial{' ' + stem if stem else ''}.ttf"),
        Path(f"/usr/share/fonts/truetype/dejavu/DejaVuSans{'-' + stem if stem else ''}.ttf"),
    ]
    for path in candidates:
        try:
            return ImageFont.truetype(str(path), size=size)
        except OSError:
            continue
    return ImageFont.load_default()


def _tracked_width(draw: ImageDraw.ImageDraw, text: str, font, tracking: float) -> float:
    return sum(draw.textlength(c, font=font) for c in text) + tracking * (len(text) - 1)


def _tracked(draw: ImageDraw.ImageDraw, xy, text: str, font, fill, tracking: float = 0.0):
    """Draw centred text with letter-spacing (Pillow has no tracking of its own)."""
    x = xy[0] - _tracked_width(draw, text, font, tracking) / 2
    for c in text:
        draw.text((x, xy[1]), c, font=font, fill=fill, anchor="ls")
        x += draw.textlength(c, font=font) + tracking


def _mesh_gradient(size: tuple[int, int]) -> Image.Image:
    """Additive multi-source radial mesh over a near-black base."""
    width, height = size
    yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
    out = np.empty((height, width, 3), np.float32)
    out[:] = THUMBNAIL_BG
    for fx, fy, fr, rgb, strength, falloff in THUMBNAIL_GLOWS:
        cx, cy, radius = fx * width, fy * height, fr * width
        dist = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2) / radius
        out += (np.clip(1.0 - dist, 0.0, 1.0) ** falloff * strength)[..., None] * np.asarray(rgb, np.float32)
    return Image.fromarray(np.clip(out, 0, 255).astype(np.uint8), "RGB")


def _apply_vignette(image: Image.Image) -> Image.Image:
    width, height = image.size
    yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
    d = np.sqrt(((xx - width / 2) / (width / 2)) ** 2
                + ((yy - height / 2) / (height / 2)) ** 2) / np.sqrt(2)
    falloff = np.clip(1.0 - THUMBNAIL_VIGNETTE * d ** 2, 0.0, 1.0)[..., None]
    return Image.fromarray((np.asarray(image, np.float32) * falloff).astype(np.uint8), "RGB")


def _apply_grain(image: Image.Image, seed: int = 7) -> Image.Image:
    """Monochrome film grain, strongest in midtones.

    Applied at final resolution so it survives as 1px texture rather than being
    averaged away by the downsample. It doubles as a dither: a smooth gradient
    this dark bands visibly in 8-bit JPEG, and the noise breaks the contours up.
    """
    arr = np.asarray(image, np.float32)
    luma = (arr @ np.array([0.2126, 0.7152, 0.0722], np.float32)) / 255.0
    weight = 0.35 + 0.65 * (4.0 * luma * (1.0 - luma))
    noise = np.random.default_rng(seed).normal(0.0, THUMBNAIL_GRAIN, luma.shape).astype(np.float32)
    return Image.fromarray(np.clip(arr + (noise * weight)[..., None], 0, 255).astype(np.uint8), "RGB")


def _dannebrog(height: int, radius: int) -> Image.Image:
    """Danish flag at official 37:28 proportions, rounded with a hairline edge.

    Splits are 12:4:21 horizontally and 12:4:12 vertically, in units of 1/28 of
    the height. The cross bars are drawn full-bleed and then clipped by the
    rounded mask, so the corners stay clean at any radius.
    """
    u = height / 28.0
    width = int(round(37 * u))
    flag = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    draw = ImageDraw.Draw(flag)
    draw.rectangle((0, 0, width, height), fill=THUMBNAIL_RED)
    draw.rectangle((int(12 * u), 0, int(16 * u), height), fill=THUMBNAIL_TEXT)
    draw.rectangle((0, int(12 * u), width, int(16 * u)), fill=THUMBNAIL_TEXT)
    mask = Image.new("L", (width, height), 0)
    ImageDraw.Draw(mask).rounded_rectangle((0, 0, width - 1, height - 1), radius=radius, fill=255)
    flag.putalpha(mask)
    ImageDraw.Draw(flag).rounded_rectangle(
        (0, 0, width - 1, height - 1), radius=radius,
        outline=(255, 255, 255, 60), width=max(1, height // 40))
    return flag


def _metric_card(width: int, height: int, radius: int) -> Image.Image:
    card = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    ImageDraw.Draw(card).rounded_rectangle(
        (0, 0, width - 1, height - 1), radius=radius,
        fill=(255, 255, 255, 16), outline=(255, 255, 255, 46),
        width=max(1, round(height / 90)))
    return card


SEO_MARKER = "<!--SEO-->"


def _fmt_pct(v: object) -> str:
    return "—" if v is None else f"{v:.2f}%"


def build_seo_payload(data: dict) -> tuple[str, str]:
    """Return (json_ld, summary_html) describing the current rankings.

    An earlier version of this baked the rankings into the visible table. It was
    crawlable, but the injected table is necessarily simpler than the one
    renderTable() builds, so readers saw a plain five-column table swap for the
    real one — brief locally, but seconds through the Space's iframe, and it
    read as a bug rather than as progressive enhancement.

    Structured data has none of that cost: JSON-LD is invisible by design and is
    the format crawlers actually parse for rankings, so there is no flash and no
    second renderer to keep in sync. The prose summary alongside it carries the
    model names and scores as real body text — which is what matches a query
    like "most accurate Danish speech-to-text model" — and, being permanent
    rather than replaced on load, never flashes either.
    """
    rows = data.get("wer", [])
    if not rows:
        return "", ""

    # Same date the footer renders, read from the payload rather than taken
    # again from the clock: computing it twice (local date there, UTC here)
    # lets the prose and the footer disagree either side of midnight.
    iso = data.get("updated") or date.today().isoformat()
    try:
        updated = datetime.strptime(iso, "%Y-%m-%d").strftime("%-d %B %Y")
    except ValueError:
        updated = iso

    items = []
    for r in rows:
        entry = {
            "@type": "ListItem",
            "position": r.get("rank"),
            "name": r.get("name"),
            "description": (f"Mean WER {_fmt_pct(r.get('mean_wer'))}, "
                            f"Mean CER {_fmt_pct(r.get('mean_cer'))}"),
        }
        if r.get("url"):
            entry["url"] = r["url"]
        items.append(entry)

    ld = {
        "@context": "https://schema.org",
        "@type": "Dataset",
        "name": "Open Danish Speech-to-Text Leaderboard",
        "description": ("Benchmark comparing Danish speech-to-text (ASR) models on five "
                        "public Danish test sets, scored identically for Word Error Rate, "
                        "Character Error Rate and speed."),
        "url": f"https://huggingface.co/spaces/{SPACE_REPO_ID}",
        "inLanguage": ["en", "da"],
        "license": "https://opensource.org/licenses/MIT",
        "creator": {"@type": "Organization", "name": "Rye AI"},
        "dateModified": iso,
        "variableMeasured": ["Word Error Rate", "Character Error Rate", "Speed"],
        "mainEntity": {"@type": "ItemList", "numberOfItems": len(items),
                       "itemListElement": items},
    }
    json_ld = ('<script type="application/ld+json">'
               + json.dumps(ld, ensure_ascii=False) + "</script>")

    def name_of(r):
        return html_escape(str(r.get("name", "")))

    top = rows[0]
    best_open = next((r for r in rows if r.get("access") == "open"), None)
    parts = [
        f"As of {html_escape(updated)}, the most accurate Danish speech-to-text model "
        f"measured here is <strong>{name_of(top)}</strong> at "
        f"{_fmt_pct(top.get('mean_wer'))} WER"
    ]
    runners = [f"{name_of(r)} ({_fmt_pct(r.get('mean_wer'))})" for r in rows[1:3]]
    if runners:
        parts.append(", ahead of " + " and ".join(runners))
    parts.append(". ")
    if best_open is not None and best_open is not top:
        parts.append(f"The most accurate open-weight model is <strong>{name_of(best_open)}</strong> "
                     f"at {_fmt_pct(best_open.get('mean_wer'))} WER. ")
    parts.append(f"{len(rows)} models are compared across "
                 f"{_count_datasets(data)} public Danish test sets.")
    summary = '<p class="seo-summary">' + "".join(parts) + "</p>"
    return json_ld, summary


def bake_seo(html: str, data: dict) -> str:
    """Put the structured data in <head> and the summary at the SEO marker."""
    json_ld, summary = build_seo_payload(data)
    if not json_ld:
        return html
    if SEO_MARKER not in html:
        raise ValueError(f"index.html no longer contains {SEO_MARKER!r} to inject the summary into")
    if "</head>" not in html:
        raise ValueError("index.html has no </head> to inject structured data into")
    return html.replace("</head>", json_ld + "</head>", 1).replace(SEO_MARKER, summary, 1)


def _count_datasets(data: dict) -> int:
    """Distinct test sets = per-dataset WER columns (excludes the macro mean)."""
    rows = data.get("wer", [])
    if not rows:
        return 5
    n = sum(1 for k in rows[0] if k.endswith("_wer") and k != "mean_wer")
    return n or 5


def generate_cover_image(data: dict, out_path: Path = THUMBNAIL_OUT) -> Path:
    """Generate the social thumbnail. Model count, dataset count and the leading
    score come from live data; the layout is centred so it survives a square crop
    in messenger link cards."""
    ss = THUMBNAIL_SS
    width, height = THUMBNAIL_SIZE[0] * ss, THUMBNAIL_SIZE[1] * ss

    # Background is finished first, at final size: the grain has to land as 1px
    # texture, and it must not settle on the type. Artwork goes on a separate
    # transparent layer that is composited over it afterwards, so the lettering
    # stays clean while the field behind it stays gritty.
    background = _apply_grain(_apply_vignette(_mesh_gradient(THUMBNAIL_SIZE))).convert("RGBA")
    image = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    draw = ImageDraw.Draw(image)
    cx = width / 2

    f_title = _load_font(FONT_BOLD, 82 * ss)
    f_sub = _load_font(FONT_REGULAR, 25 * ss)
    f_label = _load_font(FONT_MEDIUM, 16 * ss)

    flag = _dannebrog(78 * ss, radius=9 * ss)
    image.alpha_composite(flag, (int(cx - flag.width / 2), 88 * ss))

    # Tight tracking and tight leading are what make the title read as display
    # type rather than as a heading scaled up.
    for i, line in enumerate(("Open Danish ASR", "Leaderboard")):
        _tracked(draw, (cx, (268 + i * 84) * ss), line, f_title, THUMBNAIL_TEXT, tracking=-1.6 * ss)
    _tracked(draw, (cx, 400 * ss), "Consistent WER and CER evaluation across Danish test sets.",
             f_sub, THUMBNAIL_MUTED, tracking=0.2 * ss)

    cards = [(str(len(data.get("wer", []))), "MODELS"),
             (str(_count_datasets(data)), "DATASETS")]

    # Sized to sit inside the centred square-crop safe zone, so no card is cut
    # off when a messenger renders the link as a square thumbnail.
    cw, ch, gap = 200 * ss, 120 * ss, 20 * ss
    total = len(cards) * cw + (len(cards) - 1) * gap
    x0, y0 = int(cx - total / 2), 450 * ss
    for i, (value, label) in enumerate(cards):
        x = x0 + i * (cw + gap)
        image.alpha_composite(_metric_card(cw, ch, radius=18 * ss), (x, y0))
        mid = x + cw / 2
        size = 54
        f_value = _load_font(FONT_BOLD, size * ss)
        while size > 30 and _tracked_width(draw, value, f_value, -0.5 * ss) > cw - 34 * ss:
            size -= 2
            f_value = _load_font(FONT_BOLD, size * ss)
        _tracked(draw, (mid, y0 + 70 * ss), value, f_value, THUMBNAIL_STAT, tracking=-0.5 * ss)
        _tracked(draw, (mid, y0 + 100 * ss), label, f_label, THUMBNAIL_STAT_LABEL, tracking=2.2 * ss)

    # Downsample through premultiplied alpha ("RGBa"), or LANCZOS averages the
    # black of the transparent pixels into every glyph edge and haloes the type.
    background.alpha_composite(
        image.convert("RGBa").resize(THUMBNAIL_SIZE, Image.LANCZOS).convert("RGBA"))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    background.convert("RGB").save(
        out_path, format="JPEG", quality=94, subsampling=0, optimize=True)
    return out_path


def main() -> None:
    token = os.environ.get("HF_TOKEN") or get_token()
    if not token:
        print(
            "ERROR: no HF credentials found. "
            "Set HF_TOKEN or run `huggingface-cli login`.",
            file=sys.stderr,
        )
        sys.exit(1)

    print("Building leaderboard.json …")
    df = load_leaderboard_df()
    validate_entry_profiles(df)
    data = build_leaderboard_json(df)
    unannotated = [r["name"] for r in data["wer"]
                   if not all(k in MODEL_METADATA.get(r["name"], {})
                              for k in ANNOTATED_OPENNESS_KEYS)]
    if unannotated:
        print(f"  no openness annotations for {len(unannotated)} model(s) — add "
              f"{', '.join(ANNOTATED_OPENNESS_KEYS)} to model_metadata.json: "
              f"{', '.join(unannotated)}")
    missing = [r["name"] for r in data["wer"] if not r["released"]]
    if missing:
        print(f"  no release date for {len(missing)} model(s) — add them to "
              f"model_metadata.json to plot them on the Over Time chart: "
              f"{', '.join(missing)}")
    out = SPACE_DIR / "leaderboard.json"
    out.write_text(json.dumps(data, ensure_ascii=False, indent=2))
    print(f"  {out}  ({len(data['wer'])} WER rows, {len(data['cer'])} CER rows)")

    cover_out = generate_cover_image(data)
    print(f"  {cover_out}")

    models_out = SPACE_DIR / "models.py"
    models_out.write_text(build_models_py(data), encoding="utf-8")
    print(f"  {models_out}")

    api = HfApi(token=token)

    # index.html is uploaded with the rankings baked in; the repo copy stays the
    # JS-only source so there is one renderer to maintain, not two.
    tmp = tempfile.TemporaryDirectory()
    baked_index = Path(tmp.name) / "index.html"
    source_html = (SPACE_DIR / "index.html").read_text(encoding="utf-8")
    baked_index.write_text(bake_seo(source_html, data), encoding="utf-8")
    print(f"  baked structured data for {len(data['wer'])} models into index.html "
          f"(+{len(baked_index.read_text(encoding='utf-8')) - len(source_html)} bytes)")

    print("\nUploading static files …")
    for name in UPLOAD:
        path = baked_index if name == "index.html" else SPACE_DIR / name
        if not path.exists():
            print(f"  skip (missing): {name}")
            continue
        api.upload_file(
            path_or_fileobj=str(path),
            path_in_repo=name,
            repo_id=SPACE_REPO_ID,
            repo_type="space",
            commit_message=f"Update {name}",
        )
        print(f"  ✓ {name}")

    audio_dir = SPACE_DIR / "audio" / "fleurs_da"
    if audio_dir.is_dir():
        api.upload_folder(
            folder_path=str(audio_dir),
            path_in_repo="audio/fleurs_da",
            repo_id=SPACE_REPO_ID,
            repo_type="space",
            allow_patterns=["*.m4a", "manifest.json", "README.md"],
            commit_message="Update FLEURS playback clips",
        )
        print("  ✓ FLEURS playback clips")

    print("\nRemoving obsolete gradio files …")
    space_files = set(api.list_repo_files(repo_id=SPACE_REPO_ID, repo_type="space"))
    for name in OBSOLETE:
        if name in space_files:
            api.delete_file(
                path_in_repo=name,
                repo_id=SPACE_REPO_ID,
                repo_type="space",
                commit_message=f"Remove {name} (static rewrite)",
            )
            print(f"  ✓ deleted {name}")
        else:
            print(f"  (not present) {name}")

    print(f"\nDone → https://huggingface.co/spaces/{SPACE_REPO_ID}")


if __name__ == "__main__":
    main()
