"""Text-to-MP3 Generator powered by Streamlit and Groq Orpheus TTS.

Features:
- Input text via direct paste or .txt / .md file upload.
- Synthesize natural speech using Groq's Orpheus TTS models
  (`canopylabs/orpheus-v1-english` and `canopylabs/orpheus-arabic-saudi`),
  automatically chunking text to stay within Groq's 200-character-per-request
  limit and concatenating the resulting WAV audio segments.
- Optionally convert the combined audio to MP3 if `ffmpeg` / `pydub` is
  available, OR download as WAV directly.
- Includes a lightweight gTTS fallback mode to generate direct MP3 files
  without character limits or ffmpeg.
"""

from __future__ import annotations

import io
import os
import re
import shutil
import subprocess
import tempfile
import wave
from typing import List

import streamlit as st
from groq import Groq

# ---------------------------------------------------------------------------
# Configuration & Constants
# ---------------------------------------------------------------------------

GROQ_TTS_MODELS = {
    "English (canopylabs/orpheus-v1-english)": {
        "model_id": "canopylabs/orpheus-v1-english",
        "voices": ["troy", "austin", "daniel", "autumn", "diana", "hannah"],
        "default_voice": "troy",
    },
    "Arabic Saudi (canopylabs/orpheus-arabic-saudi)": {
        "model_id": "canopylabs/orpheus-arabic-saudi",
        "voices": ["abdullah", "fahad", "sultan", "lulwa", "noura", "aisha"],
        "default_voice": "abdullah",
    },
}

MAX_GROQ_CHARS = 190  # Stay safely under Groq Orpheus's 200-character request limit


# ---------------------------------------------------------------------------
# API Key & Client Utilities
# ---------------------------------------------------------------------------


def get_groq_api_key() -> str | None:
    """Retrieve GROQ_API_KEY from st.secrets with os.getenv fallback."""
    try:
        secret_key = st.secrets.get("GROQ_API_KEY")
        if secret_key and str(secret_key).strip():
            return str(secret_key).strip()
    except Exception:
        pass

    env_key = os.getenv("GROQ_API_KEY")
    if env_key and env_key.strip():
        return env_key.strip()
    return None


def get_groq_client() -> Groq | None:
    """Initialize and return a Groq client if an API key is configured."""
    api_key = get_groq_api_key()
    if not api_key:
        st.error(
            "**Missing `GROQ_API_KEY`.** "
            "Add it to `.streamlit/secrets.toml` as `GROQ_API_KEY = "gsk_..."` "
            "or set the `GROQ_API_KEY` environment variable."
        )
        return None
    return Groq(api_key=api_key)


# ---------------------------------------------------------------------------
# Text Chunking & Audio Helpers
# ---------------------------------------------------------------------------


def split_text_for_groq(text: str, max_chars: int = MAX_GROQ_CHARS) -> List[str]:
    """Split text into chunks <= max_chars along sentence or word boundaries."""
    cleaned = re.sub(r"\s+", " ", text).strip()
    if not cleaned:
        return []
    if len(cleaned) <= max_chars:
        return [cleaned]

    chunks: List[str] = []
    sentences = re.split(r"(?<=[.!?])\s+", cleaned)
    current = ""

    for sentence in sentences:
        if not sentence:
            continue
        if len(sentence) <= max_chars:
            if len(current) + len(sentence) + (1 if current else 0) <= max_chars:
                current = f"{current} {sentence}".strip()
            else:
                if current:
                    chunks.append(current)
                current = sentence
        else:
            # Flush current chunk first
            if current:
                chunks.append(current)
                current = ""
            # Split long sentence by words
            words = sentence.split(" ")
            for word in words:
                if len(word) > max_chars:
                    # Hard-split single oversized token
                    for i in range(0, len(word), max_chars):
                        chunks.append(word[i : i + max_chars])
                elif len(current) + len(word) + (1 if current else 0) <= max_chars:
                    current = f"{current} {word}".strip()
                else:
                    if current:
                        chunks.append(current)
                    current = word

    if current:
        chunks.append(current)

    return chunks


def concatenate_wav_bytes(wav_parts: List[bytes]) -> bytes:
    """Concatenate multiple PCM WAV byte strings into a single WAV file."""
    if len(wav_parts) == 1:
        return wav_parts[0]

    output = io.BytesIO()
    params = None
    with wave.open(output, "wb") as out_wav:
        for part in wav_parts:
            with wave.open(io.BytesIO(part), "rb") as in_wav:
                if params is None:
                    params = in_wav.getparams()
                    out_wav.setparams(params)
                out_wav.writeframes(in_wav.readframes(in_wav.getnframes()))
    return output.getvalue()


def convert_wav_to_mp3(wav_bytes: bytes) -> bytes | None:
    """Convert WAV bytes to MP3 using ffmpeg if installed on the system."""
    ffmpeg_path = shutil.which("ffmpeg")
    if not ffmpeg_path:
        return None

    with tempfile.TemporaryDirectory() as tmpdir:
        wav_path = os.path.join(tmpdir, "input.wav")
        mp3_path = os.path.join(tmpdir, "output.mp3")
        with open(wav_path, "wb") as f:
            f.write(wav_bytes)

        result = subprocess.run(
            [
                ffmpeg_path,
                "-y",
                "-i",
                wav_path,
                "-codec:a",
                "libmp3lame",
                "-qscale:a",
                "2",
                mp3_path,
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        if result.returncode != 0 or not os.path.exists(mp3_path):
            return None

        with open(mp3_path, "rb") as f:
            return f.read()


def synthesize_with_groq(
    client: Groq,
    text: str,
    model_id: str,
    voice: str,
) -> tuple[bytes, int]:
    """Synthesize text via Groq Orpheus TTS (auto-chunked) and return WAV bytes."""
    chunks = split_text_for_groq(text, MAX_GROQ_CHARS)
    if not chunks:
        raise ValueError("No valid text to synthesize.")

    wav_parts: List[bytes] = []
    progress = st.progress(0, text=f"Synthesizing {len(chunks)} chunk(s) with Groq Orpheus...")

    for idx, chunk in enumerate(chunks, start=1):
        progress.progress(
            (idx - 1) / len(chunks),
            text=f"Generating audio chunk {idx} of {len(chunks)}...",
        )
        response = client.audio.speech.create(
            model=model_id,
            voice=voice,
            input=chunk,
            response_format="wav",
        )
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
            tmp_path = tmp.name
        try:
            response.write_to_file(tmp_path)
            with open(tmp_path, "rb") as f:
                wav_parts.append(f.read())
        finally:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)

    progress.progress(1.0, text="Combining audio chunks...")
    combined_wav = concatenate_wav_bytes(wav_parts)
    progress.empty()
    return combined_wav, len(chunks)


def synthesize_with_gtts(text: str, lang: str = "en", tld: str = "com.pk") -> bytes:
    """Synthesize text directly to MP3 using gTTS."""
    from gtts import gTTS

    fp = io.BytesIO()
    tts = gTTS(text=text, lang=lang, tld=tld)
    tts.write_to_fp(fp)
    fp.seek(0)
    return fp.read()


# ---------------------------------------------------------------------------
# Main Streamlit UI
# ---------------------------------------------------------------------------


def main() -> None:
    st.set_page_config(
        page_title="Text to MP3 Studio (Groq + gTTS)",
        page_icon="🎙️",
        layout="wide",
    )

    if "audio_bytes" not in st.session_state:
        st.session_state.audio_bytes = None
    if "audio_mime" not in st.session_state:
        st.session_state.audio_mime = "audio/mpeg"
    if "audio_ext" not in st.session_state:
        st.session_state.audio_ext = "mp3"
    if "source_text" not in st.session_state:
        st.session_state.source_text = ""

    with st.sidebar:
        st.header("⚙️ TTS Settings")
        engine = st.radio(
            "Synthesis Engine",
            options=["Groq Orpheus TTS", "gTTS (Direct MP3)"],
            index=0,
            help="Groq Orpheus generates high-quality expressive speech (200-char chunks). gTTS generates direct MP3 without ffmpeg.",
        )

        if engine == "Groq Orpheus TTS":
            model_label = st.selectbox("Model", list(GROQ_TTS_MODELS.keys()))
            model_cfg = GROQ_TTS_MODELS[model_label]
            voice = st.selectbox("Voice", model_cfg["voices"], index=0)
            st.caption(
                "Tip: With `orpheus-v1-english`, you can include bracketed vocal cues "
                "like `[cheerful]`, `[whisper]`, or `[professionally]`."
            )
            if shutil.which("ffmpeg"):
                st.success("`ffmpeg` detected — output will be converted to **MP3**.")
            else:
                st.info(
                    "`ffmpeg` not found — Groq audio will download as **WAV** "
                    "(or install `ffmpeg` for automatic MP3 conversion)."
                )

            st.divider()
            if get_groq_api_key():
                st.success("`GROQ_API_KEY` detected.")
            else:
                st.error("`GROQ_API_KEY` missing.")
        else:
            gtts_accent = st.selectbox(
                "Accent / TLD",
                options=["com.pk (Pakistan English)", "com (US English)", "co.uk (UK English)"],
                index=0,
            )
            tld = gtts_accent.split(" ")[0]

    st.title("🎙️ Text to MP3 Studio")
    st.caption(
        "Paste text or upload a `.txt` / `.md` file, generate speech with Groq Orpheus "
        "or gTTS, preview it in the browser, and download the audio file."
    )

    tab_paste, tab_upload = st.tabs(["✍️ Paste Text", "📄 Upload Text File"])

    with tab_paste:
        pasted = st.text_area(
            "Enter text to convert to speech",
            value=st.session_state.source_text,
            height=220,
            placeholder="[professionally] Good morning team. Today we are reviewing the electrical maintenance schedule for Line 1...",
        )
        if pasted != st.session_state.source_text:
            st.session_state.source_text = pasted

    with tab_upload:
        uploaded = st.file_uploader("Upload a .txt or .md file", type=["txt", "md"])
        if uploaded is not None:
            if st.button("Load File Text", type="secondary"):
                try:
                    st.session_state.source_text = uploaded.read().decode("utf-8", errors="replace").strip()
                    st.success(f"Loaded `{uploaded.name}` ({len(st.session_state.source_text):,} characters).")
                    st.rerun()
                except Exception as exc:
                    st.error(f"Failed to read file: {exc}")

    char_count = len(st.session_state.source_text.strip())
    est_chunks = len(split_text_for_groq(st.session_state.source_text)) if char_count else 0
    st.caption(f"Characters: {char_count:,} | Groq Orpheus chunks: {est_chunks}")

    output_name = st.text_input("Output filename (without extension)", value="meeting_audio").strip() or "meeting_audio"

    generate_clicked = st.button(
        "🔊 Generate Audio",
        type="primary",
        use_container_width=True,
        disabled=(char_count == 0),
    )

    if generate_clicked:
        try:
            if engine == "Groq Orpheus TTS":
                client = get_groq_client()
                if client:
                    with st.spinner("Synthesizing audio with Groq Orpheus..."):
                        wav_bytes, n_chunks = synthesize_with_groq(
                            client=client,
                            text=st.session_state.source_text,
                            model_id=model_cfg["model_id"],
                            voice=voice,
                        )
                    mp3_bytes = convert_wav_to_mp3(wav_bytes)
                    if mp3_bytes is not None:
                        st.session_state.audio_bytes = mp3_bytes
                        st.session_state.audio_mime = "audio/mpeg"
                        st.session_state.audio_ext = "mp3"
                        st.success(f"Generated MP3 successfully ({n_chunks} chunk(s) synthesized).")
                    else:
                        st.session_state.audio_bytes = wav_bytes
                        st.session_state.audio_mime = "audio/wav"
                        st.session_state.audio_ext = "wav"
                        st.warning(
                            f"Generated WAV successfully ({n_chunks} chunk(s) synthesized). "
                            "Install `ffmpeg` or switch to the `gTTS` engine for direct `.mp3` export."
                        )
            else:
                with st.spinner("Generating MP3 with gTTS..."):
                    mp3_bytes = synthesize_with_gtts(
                        text=st.session_state.source_text,
                        lang="en",
                        tld=tld,
                    )
                st.session_state.audio_bytes = mp3_bytes
                st.session_state.audio_mime = "audio/mpeg"
                st.session_state.audio_ext = "mp3"
                st.success("Generated MP3 successfully!")
        except Exception as exc:
            st.error(f"Audio generation failed: {exc}")

    if st.session_state.audio_bytes is not None:
        st.divider()
        st.subheader("Preview & Download")
        st.audio(st.session_state.audio_bytes, format=st.session_state.audio_mime)
        ext = st.session_state.audio_ext
        st.download_button(
            label=f"⬇️ Download {ext.upper()} ({output_name}.{ext})",
            data=st.session_state.audio_bytes,
            file_name=f"{output_name}.{ext}",
            mime=st.session_state.audio_mime,
            use_container_width=True,
        )


if __name__ == "__main__":
    main()
