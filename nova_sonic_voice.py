"""Amazon Nova Sonic voice demo: talk to Nova through your mic and hear it answer.

Streams 16 kHz mic audio to Bedrock's bidirectional stream API and plays back the
24 kHz speech Nova returns. Supports barge-in: start talking and Nova stops.
Use headphones, otherwise Nova hears itself through the speakers and interrupts itself.
"""

import asyncio
import base64
import json
import os
import sys
import threading
import uuid
from datetime import datetime
from pathlib import Path

import boto3
from dotenv import load_dotenv
import sounddevice as sd
from smithy_http.aio.crt import AWSCRTHTTPClient
from aws_sdk_bedrock_runtime.client import AsyncBedrockRuntimeClient
from aws_sdk_bedrock_runtime.config import AsyncBedrockRuntimeConfig
from aws_sdk_bedrock_runtime.models import (
    BidirectionalInputPayloadPart,
    InvokeModelWithBidirectionalStreamInputChunk,
    InvokeModelWithBidirectionalStreamOperationInput,
)

from scenarios import DEFAULT_SCENARIO, SCENARIOS

load_dotenv()  # reads AWS keys and options from .env in this folder

REGION = os.getenv("AWS_REGION", "us-east-1")
MODEL_ID = os.getenv("NOVA_SONIC_MODEL_ID", "amazon.nova-2-sonic-v1:0")  # or amazon.nova-sonic-v1:0
VOICE_ID = os.getenv("NOVA_VOICE", "matthew")
FEEDBACK_MODEL_ID = os.getenv("NOVA_FEEDBACK_MODEL_ID", "us.amazon.nova-pro-v1:0")

# `python nova_sonic_voice.py` runs the default scenario; `... chat` is a plain assistant.
SCENARIO_NAME = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_SCENARIO
if SCENARIO_NAME == "chat":
    SCENARIO = None
    SYSTEM_PROMPT = (
        "You are a friendly voice assistant. Keep answers short and conversational, "
        "usually two or three sentences."
    )
elif SCENARIO_NAME in SCENARIOS:
    SCENARIO = SCENARIOS[SCENARIO_NAME]
    SYSTEM_PROMPT = SCENARIO["system_prompt"]
else:
    raise SystemExit(f"Unknown scenario '{SCENARIO_NAME}'. Options: chat, {', '.join(SCENARIOS)}")

TRANSCRIPT: list[dict] = []  # {"time", "speaker", "text"}: used for feedback and saved to logs/
STARTED_AT = datetime.now()
LOG_DIR = Path(__file__).parent / "logs"

IN_RATE, OUT_RATE = 16000, 24000
CHUNK_FRAMES = 512  # 32 ms of 16 kHz mono audio


class Player:
    """Plays queued 16-bit PCM through the speakers; can be flushed on barge-in."""

    def __init__(self) -> None:
        self._buf = bytearray()
        self._lock = threading.Lock()
        self._stream = sd.RawOutputStream(
            samplerate=OUT_RATE, channels=1, dtype="int16", callback=self._callback
        )

    def _callback(self, outdata, frames, _time, _status) -> None:
        n = frames * 2
        with self._lock:
            chunk = bytes(self._buf[:n])
            del self._buf[:n]
        outdata[: len(chunk)] = chunk
        outdata[len(chunk):] = b"\x00" * (n - len(chunk))

    def add(self, pcm: bytes) -> None:
        with self._lock:
            self._buf.extend(pcm)

    def clear(self) -> None:
        with self._lock:
            self._buf.clear()

    def start(self) -> None:
        self._stream.start()
    
    def stop(self) -> None:
        self._stream.stop()
        self._stream.close()


class SonicSession:
    def __init__(self) -> None:
        self.prompt = str(uuid.uuid4())
        self.audio_content = str(uuid.uuid4())
        self.stream = None
        self.player = Player()
        self.active = True
        self.role = None
        self.stage = None

    async def send(self, event: dict) -> None:
        chunk = InvokeModelWithBidirectionalStreamInputChunk(
            value=BidirectionalInputPayloadPart(bytes_=json.dumps({"event": event}).encode())
        )
        await self.stream.input_stream.send(chunk)

    async def start(self) -> None:
        # Resolve credentials with boto3 (env vars, ~/.aws profiles, SSO) so a missing
        # setup fails fast here instead of hanging inside the experimental SDK.
        creds = boto3.Session().get_credentials()
        if creds is None:
            raise RuntimeError("No AWS credentials found (set AWS_ACCESS_KEY_ID/AWS_SECRET_ACCESS_KEY or AWS_PROFILE).")
        creds = creds.get_frozen_credentials()
        config = await AsyncBedrockRuntimeConfig.resolve(
            region=REGION,
            aws_access_key_id=creds.access_key,
            aws_secret_access_key=creds.secret_key,
            aws_session_token=creds.token,
            transport=AWSCRTHTTPClient(),  # CRT supports duplex streaming; aiohttp doesn't
        )
        client = AsyncBedrockRuntimeClient(config=config)
        self.stream = await client.invoke_model_with_bidirectional_stream(
            InvokeModelWithBidirectionalStreamOperationInput(model_id=MODEL_ID)
        )

        session_start = {"inferenceConfiguration": {"maxTokens": 1024, "topP": 0.9, "temperature": 0.7}}
        if "nova-2" in MODEL_ID:
            session_start["turnDetectionConfiguration"] = {"endpointingSensitivity": "MEDIUM"}
        await self.send({"sessionStart": session_start})

        await self.send({"promptStart": {
            "promptName": self.prompt,
            "textOutputConfiguration": {"mediaType": "text/plain"},
            "audioOutputConfiguration": {
                "mediaType": "audio/lpcm", "sampleRateHertz": OUT_RATE, "sampleSizeBits": 16,
                "channelCount": 1, "voiceId": VOICE_ID, "encoding": "base64", "audioType": "SPEECH",
            },
        }})

        system_content = str(uuid.uuid4())
        await self.send({"contentStart": {
            "promptName": self.prompt, "contentName": system_content, "type": "TEXT",
            "interactive": False, "role": "SYSTEM",
            "textInputConfiguration": {"mediaType": "text/plain"},
        }})
        await self.send({"textInput": {
            "promptName": self.prompt, "contentName": system_content, "content": SYSTEM_PROMPT,
        }})
        await self.send({"contentEnd": {"promptName": self.prompt, "contentName": system_content}})

        await self.send({"contentStart": {
            "promptName": self.prompt, "contentName": self.audio_content, "type": "AUDIO",
            "interactive": True, "role": "USER",
            "audioInputConfiguration": {
                "mediaType": "audio/lpcm", "sampleRateHertz": IN_RATE, "sampleSizeBits": 16,
                "channelCount": 1, "audioType": "SPEECH", "encoding": "base64",
            },
        }})

    async def stream_mic(self) -> None:
        loop = asyncio.get_running_loop()
        queue: asyncio.Queue[bytes] = asyncio.Queue()

        def on_audio(indata, _frames, _time, _status) -> None:
            loop.call_soon_threadsafe(queue.put_nowait, bytes(indata))

        with sd.RawInputStream(samplerate=IN_RATE, channels=1, dtype="int16",
                               blocksize=CHUNK_FRAMES, callback=on_audio):
            while self.active:
                pcm = await queue.get()
                await self.send({"audioInput": {
                    "promptName": self.prompt, "contentName": self.audio_content,
                    "content": base64.b64encode(pcm).decode(),
                }})

    async def receive(self) -> None:
        _, output = await self.stream.await_output()
        async for chunk in output:
            payload = getattr(chunk.value, "bytes_", None)
            if not payload:
                # Error variants (throttling, validation, ...) carry a message instead of bytes.
                print(f"\n[Bedrock error] {chunk.value}")
                self.active = False
                return
            event = json.loads(payload.decode()).get("event", {})

            if "userSpeechStart" in event:
                print("   (hearing you...)")
            elif "contentStart" in event:
                start = event["contentStart"]
                self.role = start.get("role")
                fields = start.get("additionalModelFields")
                self.stage = json.loads(fields).get("generationStage") if fields else None
            elif "textOutput" in event:
                text = event["textOutput"]["content"]
                if '{ "interrupted" : true }' in text:
                    self.player.clear()
                    print("   (interrupted)")
                elif self.role == "USER":
                    print(f"You:  {text}")
                    add_turn("Learner", text)
                elif self.role == "ASSISTANT" and self.stage == "SPECULATIVE":
                    print(f"{SPEAKER}: {text}")
                elif self.role == "ASSISTANT" and self.stage == "FINAL":
                    add_turn(SPEAKER, text)
            elif "audioOutput" in event:
                self.player.add(base64.b64decode(event["audioOutput"]["content"]))
            elif "contentEnd" in event and event["contentEnd"].get("stopReason") == "INTERRUPTED":
                self.player.clear()

    async def close(self) -> None:
        self.active = False
        try:
            await self.send({"contentEnd": {"promptName": self.prompt, "contentName": self.audio_content}})
            await self.send({"promptEnd": {"promptName": self.prompt}})
            await self.send({"sessionEnd": {}})
            await self.stream.input_stream.close()
        except Exception:
            pass
        self.player.stop()


async def main() -> None:
    session = SonicSession()
    try:
        await asyncio.wait_for(session.start(), timeout=20)
    except Exception as e:
        session.player.stop()
        raise SystemExit(
            f"Could not start a Nova Sonic session: {e}\n"
            "Check your AWS credentials, region, and Bedrock model access."
        ) from e

    session.player.start()
    print(f"Connected to {MODEL_ID} in {REGION} (voice: {VOICE_ID}).")
    if SCENARIO:
        print("Start talking. Press Ctrl+C once you've made your decision to get feedback.\n")
    else:
        print("Start talking. Press Ctrl+C to quit. Headphones recommended.\n")

    tasks = [asyncio.create_task(session.stream_mic()), asyncio.create_task(session.receive())]
    try:
        done, _ = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
        for t in done:
            if t.exception():
                print(f"\nSession ended with an error: {t.exception()}")
    finally:
        tasks[0].cancel()  # stop the mic first
        await session.close()  # tell Bedrock the session is over, which ends the output stream
        try:
            await asyncio.wait_for(tasks[1], timeout=3)
        except BaseException:
            pass


SPEAKER = "Sam" if SCENARIO else "Nova"


def show_briefing() -> None:
    line = "=" * 72
    print(f"{line}\nSCENARIO: {SCENARIO['title']}\n{line}\n{SCENARIO['briefing']}\n")
    print(f"{SCENARIO['chart']}\n{line}\n")
    input("Read the briefing, then press Enter to step up to the tool... ")


def add_turn(speaker: str, text: str) -> None:
    TRANSCRIPT.append({"time": datetime.now().isoformat(timespec="seconds"), "speaker": speaker, "text": text})


def give_feedback() -> str | None:
    """Grade the conversation against the scenario rubric with a Nova text model."""
    if not SCENARIO or not any(t["speaker"] == "Learner" for t in TRANSCRIPT):
        return None
    print("\nGenerating feedback...\n")
    conversation = "\n".join(f"{t['speaker']}: {t['text']}" for t in TRANSCRIPT)
    prompt = (
        f"{SCENARIO['rubric']}\n\nTRANSCRIPT (speech-to-text, may contain small errors):\n{conversation}\n\n"
        "Write short feedback addressed to the learner as 'you', in plain text with no markdown:\n"
        "1. Decision: what they decided and whether it contained the problem.\n"
        "2. What went well (2-3 points, quote them where possible).\n"
        "3. What to improve (2-3 points, with what a strong engineer would have said).\n"
        "4. Likely outcome in the fab given their choices.\n"
        "5. Overall score out of 10."
    )
    try:
        client = boto3.client("bedrock-runtime", region_name=REGION)
        response = client.converse(
            modelId=FEEDBACK_MODEL_ID,
            messages=[{"role": "user", "content": [{"text": prompt}]}],
            inferenceConfig={"maxTokens": 800, "temperature": 0.3},
        )
        feedback = response["output"]["message"]["content"][0]["text"]
        print(feedback)
        return feedback
    except Exception as e:
        print(f"Could not generate feedback: {e}")
        return None


def save_session(feedback: str | None) -> None:
    """Write the transcript and feedback to logs/ as a readable .txt and a .json for analysis."""
    if not TRANSCRIPT:
        return
    LOG_DIR.mkdir(exist_ok=True)
    stem = LOG_DIR / f"{STARTED_AT:%Y-%m-%d_%H%M%S}_{SCENARIO_NAME}"
    record = {
        "scenario": SCENARIO_NAME,
        "started_at": STARTED_AT.isoformat(timespec="seconds"),
        "ended_at": datetime.now().isoformat(timespec="seconds"),
        "voice_model": MODEL_ID,
        "feedback_model": FEEDBACK_MODEL_ID if feedback else None,
        "transcript": TRANSCRIPT,
        "feedback": feedback,
    }
    stem.with_suffix(".json").write_text(json.dumps(record, indent=2))
    lines = [f"Scenario: {SCENARIO_NAME}", f"Started:  {record['started_at']}", f"Ended:    {record['ended_at']}",
             "", "TRANSCRIPT", ""]
    lines += [f"[{t['time'][11:]}] {t['speaker']}: {t['text']}" for t in TRANSCRIPT]
    if feedback:
        lines += ["", "FEEDBACK", "", feedback]
    stem.with_suffix(".txt").write_text("\n".join(lines) + "\n")
    print(f"\nSaved transcript and feedback to {stem.relative_to(Path.cwd()) if stem.is_relative_to(Path.cwd()) else stem}.txt (and .json)")


if __name__ == "__main__":
    if SCENARIO:
        show_briefing()
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        print("\nSession ended.")
    save_session(give_feedback())
