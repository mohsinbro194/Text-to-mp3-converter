from __future__ import annotations

import io
import os
import re
import shutil
from dataclasses import dataclass
from datetime import datetime
from typing import Callable, Iterable

import streamlit as st
from gtts import gTTS
from groq import Groq
from pydub import AudioSegment

# ---------------------------------------------------------------------------
# Constants & Model Catalog
# ---------------------------------------------------------------------------

SUPPORTED_UPLOAD_TYPES = ["txt", "md", "vtt", "srt"]

MODEL_VOICES: dict[str, list[str]] = {
    "canopylabs/orpheus-v1-english": [
        "troy",
        "diana",
        "hannah",
        "autumn",
        "austin",
        "daniel",
    ],
    "canopylabs/orpheus-arabic-saudi": [
        "fahad",
        "sultan",
        "lulwa",
        "noura",
        "aisha",
        "abdullah",
    ],
}

DEFAULT_MODEL = "canopylabs/orpheus-v1-english"
DEFAULT_CHUNK_LIMIT = 200  # Conservative default matching Orpheus per-request guidance


@dataclass(frozen=True)
class SynthesisResult:
    """Container for generated audio output and metadata."""

    mp3_bytes: bytes
    chunks_processed: int
    provider_used: str
    filename: str


# ---------------------------------------------------------------------------
# Configuration & Auth Helpers
# ---------------------------------------------------------------------------


def get_groq_api_key() -> str | None:
    """Retrieve GROQ_API_KEY from st.secrets first, falling back to os.getenv."""
    try:
        secret_key = st.secrets.get("GROQ_API_KEY")
        if isinstance(secret_key, str) and secret_key.strip():
            return secret_key.strip()
    except Exception:
        # st.secrets can raise if no secrets.toml exists locally.
        pass

    env_key = os.getenv("GROQ_API_KEY")
    if env_key and env_key.strip():
        return env_key.strip()
    return None


def ffmpeg_available() -> bool:
    """Check whether ffmpeg is available on PATH for pydub MP3 encoding/stitching."""
    return shutil.which("ffmpeg") is not None


# ---------------------------------------------------------------------------
# Transcript Cleaning & Chunking
# ---------------------------------------------------------------------------


def clean_subtitle_text(raw_text: str) -> str:
    """Strip WebVTT/SRT headers, timestamps, cue settings, and formatting tags."""
    text = raw_text.replace("\r\n", "\n").replace("\r", "\n")

    # Remove WEBVTT header block and NOTE/STYLE metadata blocks
    text = re.sub(r"^WEBVTT[^\n]*\n(?:[^\n]+\n)*?\n", "\n", text, flags=re.IGNORECASE)
    text = re.sub(r"^(?:NOTE|STYLE|REGION)\b[^\n]*\n(?:[^\n]+\n)*?(?=\n|$)", "", text, flags=re.MULTILINE)

    cleaned_lines: list[str] = []
    timestamp_re = re.compile(
        r"^\s*(?:\d{1,2}:)?\d{2}:\d{2}[.,]\d{3}\s*-->\s*(?:\d{1,2}:)?\d{2}:\d{2}[.,]\d{3}.*$"
    )
    cue_index_re = re.compile(r"^\s*\d+\s*$")
    cue_id_re = re.compile(r"^\s*[\w-]+\s*$")

    lines = text.split("\n")
    for idx, line in enumerate(lines):
        stripped = line.strip()
        if not stripped:
            cleaned_lines.append("")
            continue
        if timestamp_re.match(stripped):
            continue
        if cue_index_re.match(stripped):
            continue
        # Drop standalone cue identifiers immediately preceding a timestamp line
        if idx + 1 < len(lines) and timestamp_re.match(lines[idx + 1].strip()) and cue_id_re.match(stripped):
            continue

        # Strip inline VTT/SRT tags like <c>, </c>, <00:01:02.000>, <b>, <i>
        line = re.sub(r"<[^>]+>", "", stripped)
        # Strip WebVTT voice spans like "- Speaker:" only if desired; keep readable text
        line = re.sub(r"\{[^}]+\}", "", line).strip()
        if line:
            cleaned_lines.append(line)

    normalized = "\n".join(cleaned_lines)
    normalized = re.sub(r"\n{3,}", "\n\n", normalized)
    return normalized.strip()


def load_transcript_from_upload(file_name: str, raw_bytes: bytes) -> str:
    """Decode and normalize uploaded .txt, .md, .vtt, or .srt content."""
    ext = file_name.rsplit(".", 1)[-1].lower() if "." in file_name else ""
    if ext not in SUPPORTED_UPLOAD_TYPES:
        raise ValueError(
            f"Unsupported file format '.{ext}'. Allowed formats: {', '.join(SUPPORTED_UPLOAD_TYPES)}."
        )

    try:
        decoded = raw_bytes.decode("utf-8")
    except UnicodeDecodeError:
        decoded = raw_bytes.decode("latin-1")

    if ext in {"vtt", "srt"}:
        return clean_subtitle_text(decoded)
    return decoded.strip()


def chunk_transcript(text: str, max_chars: int = DEFAULT_CHUNK_LIMIT) -> list[str]:
    """Split text at sentence or newline boundaries while staying under max_chars."""
    normalized = re.sub(r"[ \t]+", " ", text.strip())
    if not normalized:
        return []
    if max_chars < 20:
        raise ValueError("Chunk character limit must be at least 20 characters.")

    # Split into paragraphs/lines first, then sentences
    segments: list[str] = []
    for paragraph in normalized.split("\n"):
        paragraph = paragraph.strip()
        if not paragraph:
            continue
        sentences = re.split(r"(?<=[.!?।])\s+", paragraph)
        for sentence in sentences:
            sentence = sentence.strip()
            if not sentence:
                continue
            if len(sentence) <= max_chars:
                segments.append(sentence)
            else:
                # Hard-wrap overly long clauses at word boundaries
                words = sentence.split(" ")
                buf = ""
                for word in words:
                    candidate = f"{buf} {word}".strip()
                    if len(candidate) <= max_chars:
                        buf = candidate
                    else:
                        if buf:
                            segments.append(buf)
                        buf = word[:max_chars]
                if buf:
                    segments.append(buf)

    chunks: list[str] = []
    current = ""
    for seg in segments:
        if not current:
            current = seg
        elif len(current) + 1 + len(seg) <= max_chars:
            current = f"{current} {seg}"
        else:
            chunks.append(current)
            current = seg
    if current:
        chunks.append(current)
    return chunks


# ---------------------------------------------------------------------------
# Audio Extraction, Conversion & Stitching
# ---------------------------------------------------------------------------


def _response_to_bytes(response: object) -> bytes:
    """Extract raw audio bytes from a Groq speech SDK response object."""
    if hasattr(response, "read") and callable(response.read):
        data = response.read()
        if isinstance(data, bytes):
            return data
    if hasattr(response, "content") and isinstance(response.content, bytes):
        return response.content
    raise RuntimeError("Unexpected audio response object returned by Groq SDK.")


def _audio_bytes_to_segment(audio_bytes: bytes, fmt: str) -> AudioSegment:
    """Load encoded audio bytes into a pydub AudioSegment."""
    return AudioSegment.from_file(io.BytesIO(audio_bytes), format=fmt)


def stitch_segments_to_mp3(segments: Iterable[AudioSegment], bitrate: str = "192k") -> bytes:
    """Concatenate AudioSegment chunks with brief silence gaps and export as MP3."""
    segment_list = list(segments)
    if not segment_list:
        raise ValueError("No audio segments available to stitch.")

    pause = AudioSegment.silent(duration=250)
    combined = segment_list[0]
    for seg in segment_list[1:]:
        combined = combined + pause + seg

    out_buf = io.BytesIO()
    combined.export(out_buf, format="mp3", bitrate=bitrate)
    return out_buf.getvalue()


def _groq_chunk_to_segment(
    client: Groq,
    model: str,
    voice: str,
    chunk: str,
    allow_wav_fallback: bool,
) -> AudioSegment:
    """Synthesize a single chunk via Groq API, preferring MP3 with WAV->MP3 fallback."""
    try:
        resp = client.audio.speech.create(
            model=model,
            voice=voice,
            input=chunk,
            response_format="mp3",
        )
        return _audio_bytes_to_segment(_response_to_bytes(resp), fmt="mp3")
    except Exception as mp3_err:
        if not allow_wav_fallback:
            raise mp3_err
        resp = client.audio.speech.create(
            model=model,
            voice=voice,
            input=chunk,
            response_format="wav",
        )
        return _audio_bytes_to_segment(_response_to_bytes(resp), fmt="wav")


def _gtts_chunk_to_segment(chunk: str, lang: str = "en") -> AudioSegment:
    """Synthesize a single chunk via gTTS and return a pydub AudioSegment."""
    buf = io.BytesIO()
    tts = gTTS(text=chunk, lang=lang)
    tts.write_to_fp(buf)
    buf.seek(0)
    return AudioSegment.from_file(buf, format="mp3")


def synthesize_transcript_to_mp3(
    transcript: str,
    model: str,
    voice: str,
    max_chars: int,
    api_key: str | None,
    allow_wav_fallback: bool = True,
    use_gtts_fallback: bool = False,
    gtts_lang: str = "en",
    progress_callback: Callable[[int, int, str], None] | None = None,
) -> SynthesisResult:
    """Generate a single stitched MP3 from transcript text using Groq TTS (with optional gTTS)."""
    chunks = chunk_transcript(transcript, max_chars=max_chars)
    if not chunks:
        raise ValueError("Transcript is empty after normalization.")

    if not ffmpeg_available():
        raise RuntimeError(
            "ffmpeg was not found on your system PATH. Install ffmpeg so pydub can stitch and export MP3 audio."
        )

    segments: list[AudioSegment] = []
    provider_used = f"Groq ({model})"

    if use_gtts_fallback or not api_key:
        if not api_key and not use_gtts_fallback:
            raise RuntimeError("GROQ_API_KEY is missing. Add it to .streamlit/secrets.toml or environment variables.")
        provider_used = f"gTTS ({gtts_lang})"
        for idx, chunk in enumerate(chunks, start=1):
            if progress_callback:
                progress_callback(idx - 1, len(chunks), f"Synthesizing chunk {idx}/{len(chunks)} via gTTS...")
            segments.append(_gtts_chunk_to_segment(chunk, lang=gtts_lang))
    else:
        client = Groq(api_key=api_key)
        for idx, chunk in enumerate(chunks, start=1):
            if progress_callback:
                progress_callback(idx - 1, len(chunks), f"Synthesizing chunk {idx}/{len(chunks)} via Groq...")
            try:
                seg = _groq_chunk_to_segment(
                    client=client,
                    model=model,
                    voice=voice,
                    chunk=chunk,
                    allow_wav_fallback=allow_wav_fallback,
                )
                segments.append(seg)
            except Exception as groq_err:
                err_msg = str(groq_err).lower()
                if "429" in err_msg or "rate limit" in err_msg:
                    raise RuntimeError(f"Groq rate limit reached on chunk {idx}/{len(chunks)}: {groq_err}") from groq_err
                if use_gtts_fallback:
                    provider_used = f"gTTS fallback ({gtts_lang})"
                    segments.append(_gtts_chunk_to_segment(chunk, lang=gtts_lang))
                else:
                    raise RuntimeError(f"Groq TTS failed on chunk {idx}/{len(chunks)}: {groq_err}") from groq_err

    if progress_callback:
        progress_callback(len(chunks), len(chunks), "Stitching audio chunks into MP3...")

    mp3_bytes = stitch_segments_to_mp3(segments)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    safe_voice = re.sub(r"[^a-zA-Z0-9_-]+", "_", voice)
    filename = f"voiceover_{safe_voice}_{timestamp}.mp3"

    return SynthesisResult(
        mp3_bytes=mp3_bytes,
        chunks_processed=len(chunks),
        provider_used=provider_used,
        filename=filename,
    )


# ---------------------------------------------------------------------------
# Streamlit UI
# ---------------------------------------------------------------------------


def init_session_state() -> None:
    """Initialize required Streamlit session state keys."""
    st.session_state.setdefault("transcript", "")
    st.session_state.setdefault("last_uploaded_signature", None)
    st.session_state.setdefault("audio_bytes", None)
    st.session_state.setdefault("audio_filename", "voiceover.mp3")
    st.session_state.setdefault("audio_meta", None)


def clear_workspace() -> None:
    """Reset transcript, upload signature, and generated audio state."""
    st.session_state.transcript = ""
    st.session_state.last_uploaded_signature = None
    st.session_state.audio_bytes = None
    st.session_state.audio_filename = "voiceover.mp3"
    st.session_state.audio_meta = None


def main() -> None:
    st.set_page_config(
        page_title="Groq Text-to-MP3 Voice Generator",
        page_icon="🎙️",
        layout="wide",
    )
    init_session_state()

    api_key = get_groq_api_key()

    # Sidebar Controls
    with st.sidebar:
        st.header("Voice & API Settings")

        model_options = list(MODEL_VOICES.keys())
        selected_model_preset = st.selectbox("TTS Model", options=model_options, index=0)
        custom_model = st.text_input(
            "Custom Model Override (optional)",
            value="",
            placeholder="Leave blank to use selected model",
        ).strip()
        active_model = custom_model or selected_model_preset

        available_voices = MODEL_VOICES.get(active_model, ["troy", "diana", "hannah"])
        selected_voice = st.selectbox("Voice", options=available_voices, index=0)

        max_chars = st.slider(
            "Max Chars per Chunk",
            min_value=80,
            max_value=2000,
            value=DEFAULT_CHUNK_LIMIT,
            step=20,
            help="Chunks split cleanly at sentence/newline boundaries before synthesis.",
        )

        allow_wav_fallback = st.checkbox(
            "Fallback WAV → MP3 if MP3 rejected",
            value=True,
        )

        st.divider()
        st.subheader("Fallback Provider")
        use_gtts_fallback = st.checkbox(
            "Use gTTS fallback (if Groq TTS unavailable)",
            value=False,
        )
        gtts_lang = st.text_input("gTTS Language Code", value="en", disabled=not use_gtts_fallback).strip() or "en"

        st.divider()
        if st.button("Clear Workspace", use_container_width=True, type="secondary"):
            clear_workspace()
            st.rerun()

    # Main Workspace
    st.title("🎙️ Text-to-MP3 Voice Generator")
    st.caption("Upload a transcript or subtitle file, edit your script, and generate a stitched MP3 via Groq.")

    if not api_key and not use_gtts_fallback:
        st.error(
            "Missing `GROQ_API_KEY`. Add it to `.streamlit/secrets.toml` or your environment variables, "
            "or enable the **gTTS fallback** toggle in the sidebar."
        )

    uploaded_file = st.file_uploader(
        "Upload transcript (.txt, .md, .vtt, .srt)",
        type=SUPPORTED_UPLOAD_TYPES,
    )

    if uploaded_file is not None:
        raw_bytes = uploaded_file.getvalue()
        signature = f"{uploaded_file.name}:{len(raw_bytes)}"
        if signature != st.session_state.last_uploaded_signature:
            try:
                cleaned = load_transcript_from_upload(uploaded_file.name, raw_bytes)
                st.session_state.transcript = cleaned
                st.session_state.last_uploaded_signature = signature
                if uploaded_file.name.lower().endswith((".vtt", ".srt")):
                    st.info("Subtitle timestamps, cue IDs, and formatting tags were automatically cleaned.")
            except ValueError as exc:
                st.error(str(exc))

    transcript_value = st.text_area(
        "Transcript (editable)",
        value=st.session_state.transcript,
        height=260,
        placeholder="Paste your script or transcript here...",
    )
    st.session_state.transcript = transcript_value

    # Metrics Row
    char_count = len(st.session_state.transcript.strip())
    estimated_chunks = len(chunk_transcript(st.session_state.transcript, max_chars=max_chars)) if char_count else 0

    col1, col2, col3 = st.columns(3)
    col1.metric("Characters", f"{char_count:,}")
    col2.metric("Estimated Chunks", f"{estimated_chunks:,}")
    col3.metric("ffmpeg Ready", "Yes" if ffmpeg_available() else "Missing")

    # Generate Button & Progress
    generate_clicked = st.button(
        "Generate MP3",
        type="primary",
        disabled=(char_count == 0),
    )

    if generate_clicked:
        progress_bar = st.progress(0.0, text="Preparing synthesis...")
        try:
            def on_progress(done: int, total: int, message: str) -> None:
                ratio = min(max(done / max(total, 1), 0.0), 1.0)
                progress_bar.progress(ratio, text=message)

            with st.spinner("Generating voiceover..."):
                result = synthesize_transcript_to_mp3(
                    transcript=st.session_state.transcript,
                    model=active_model,
                    voice=selected_voice,
                    max_chars=max_chars,
                    api_key=api_key,
                    allow_wav_fallback=allow_wav_fallback,
                    use_gtts_fallback=use_gtts_fallback,
                    gtts_lang=gtts_lang,
                    progress_callback=on_progress,
                )

            progress_bar.progress(1.0, text="Complete.")
            st.session_state.audio_bytes = result.mp3_bytes
            st.session_state.audio_filename = result.filename
            st.session_state.audio_meta = (
                f"Generated {result.chunks_processed} chunk(s) using **{result.provider_used}**."
            )
        except Exception as exc:
            progress_bar.empty()
            st.error(f"Audio generation failed: {exc}")

    # Output Player & Download
    if st.session_state.audio_bytes:
        st.divider()
        st.subheader("Preview & Export")
        if st.session_state.audio_meta:
            st.success(st.session_state.audio_meta)
        st.audio(st.session_state.audio_bytes, format="audio/mp3")
        st.download_button(
            label="Download MP3 (.mp3)",
            data=st.session_state.audio_bytes,
            file_name=st.session_state.audio_filename,
            mime="audio/mpeg",
        )


if __name__ == "__main__":
    main()
