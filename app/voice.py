from __future__ import annotations

import base64
import binascii
import os
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

import httpx
from google import genai
from google.genai import types
from google.genai.errors import APIError
from google.genai.live import AsyncSession
from websockets.exceptions import WebSocketException


class VoiceConfigurationError(RuntimeError):
    pass


class VoiceProviderError(RuntimeError):
    pass


def _client(api_version: str = "v1beta") -> genai.Client:
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise VoiceConfigurationError(
            "Gemini voice is not configured. Set GEMINI_API_KEY on the server."
        )
    return genai.Client(
        api_key=api_key,
        http_options={"api_version": api_version},
    )


def transcribe_audio(audio: bytes, mime_type: str) -> str:
    client = _client("v1")
    try:
        result = client.models.generate_content(
            model=os.getenv("GEMINI_AUDIO_MODEL", "gemini-3.5-flash-lite"),
            contents=[
                (
                    "Transcribe the speaker's request for food ordering. "
                    "Preserve Hindi-English code-switching and exact meaning. "
                    "Return only the transcript."
                ),
                types.Part.from_bytes(data=audio, mime_type=mime_type),
            ],
            config=types.GenerateContentConfig(
                temperature=0,
                max_output_tokens=128,
            ),
        )
    except (APIError, httpx.HTTPError) as exc:
        raise VoiceProviderError("Gemini could not transcribe the audio.") from exc

    transcript = (result.text or "").strip()
    if not transcript:
        raise VoiceProviderError("Gemini returned an empty audio transcript.")
    return transcript


@asynccontextmanager
async def live_transcription() -> AsyncIterator[AsyncSession]:
    client = _client()
    try:
        async with client.aio.live.connect(
            model=os.getenv("GEMINI_LIVE_AUDIO_MODEL", "gemini-transcribe-live-1"),
            config=types.LiveConnectConfig(
                response_modalities=["TEXT"],
                input_audio_transcription=types.AudioTranscriptionConfig(
                    language_codes=[],
                    mode="VERBATIM",
                    custom_vocabulary=[
                        "Twiggy",
                        "paneer",
                        "Jain",
                        "biryani",
                        "dosa",
                        "masala",
                        "peanuts",
                    ],
                ),
            ),
        ) as session:
            yield session
    except (APIError, httpx.HTTPError, WebSocketException) as exc:
        raise VoiceProviderError("Gemini live transcription failed.") from exc
    finally:
        await client.aio.aclose()


@asynccontextmanager
async def live_speech() -> AsyncIterator[AsyncSession]:
    client = _client()
    try:
        async with client.aio.live.connect(
            model=os.getenv("GEMINI_LIVE_SPEECH_MODEL", "gemini-live-1"),
            config=types.LiveConnectConfig(
                response_modalities=["AUDIO"],
                thinking_config=types.ThinkingConfig(thinking_level="minimal"),
                system_instruction=(
                    "You are Twiggy's speech renderer. Speak each incoming "
                    "response in natural, friendly Indian Hinglish, translating "
                    "ordinary English phrases into conversational Hindi when "
                    "helpful. Preserve every fact, dish name, amount, status, "
                    "diet or allergen warning, and explicit confirmation "
                    "instruction. Do not add, omit, or change information, "
                    "answer independently, or take actions. You have no "
                    "ordering tools."
                ),
                speech_config=types.SpeechConfig(
                    language_code=os.getenv("GEMINI_TTS_LANGUAGE_CODE", "hi-IN"),
                    voice_config=types.VoiceConfig(
                        prebuilt_voice_config=types.PrebuiltVoiceConfig(
                            voice_name=os.getenv("GEMINI_TTS_VOICE", "Kore")
                        )
                    )
                ),
            ),
        ) as session:
            yield session
    except (APIError, httpx.HTTPError, WebSocketException) as exc:
        raise VoiceProviderError("Gemini live speech failed.") from exc
    finally:
        await client.aio.aclose()


async def stream_live_speech(session: AsyncSession, text: str) -> AsyncIterator[bytes]:
    try:
        await session.send_realtime_input(text=text)
        produced_audio = False
        async for response in session.receive():
            content = response.server_content
            if content and content.model_turn:
                for part in content.model_turn.parts:
                    if part.inline_data and part.inline_data.data:
                        audio_data = part.inline_data.data
                        if isinstance(audio_data, str):
                            audio_data = base64.b64decode(audio_data, validate=True)
                        if not isinstance(audio_data, bytes):
                            raise VoiceProviderError(
                                "Gemini returned an unsupported audio chunk."
                            )
                        produced_audio = True
                        yield audio_data
            if content and content.turn_complete:
                break
        if not produced_audio:
            raise VoiceProviderError("Gemini returned no spoken audio.")
    except (APIError, httpx.HTTPError, WebSocketException) as exc:
        raise VoiceProviderError("Gemini could not generate spoken audio.") from exc
    except (binascii.Error, ValueError) as exc:
        raise VoiceProviderError("Gemini returned invalid spoken audio.") from exc


def synthesize_speech(text: str) -> bytes:
    client = _client()
    try:
        result = client.interactions.create(
            model=os.getenv("GEMINI_TTS_MODEL", "gemini-3.8-flash-lite-tts"),
            input=[
                {
                    "type": "user_input",
                    "content": [
                        {
                            "type": "text",
                            "text": text,
                            "annotations": [
                                {
                                    "type": "speech_metadata",
                                    "style": (
                                        "Speak clearly and warmly in natural "
                                        "Indian Hinglish, matching the language "
                                        "and wording of the supplied text."
                                    ),
                                }
                            ],
                        }
                    ],
                }
            ],
            response_format={"type": "audio"},
            generation_config={
                "speech_config": [
                    {"voice": os.getenv("GEMINI_TTS_VOICE", "Kore")}
                ]
            },
        )
    except (APIError, httpx.HTTPError) as exc:
        raise VoiceProviderError("Gemini could not generate spoken audio.") from exc

    audio_data = getattr(getattr(result, "output_audio", None), "data", None)
    if not audio_data:
        raise VoiceProviderError("Gemini returned no spoken audio.")
    try:
        return base64.b64decode(audio_data, validate=True)
    except (binascii.Error, ValueError) as exc:
        raise VoiceProviderError("Gemini returned invalid spoken audio.") from exc
