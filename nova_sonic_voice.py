"""Amazon Nova Sonic voice demo: talk to Nova through your mic and hear it answer.

Streams 16 kHz mic audio to Bedrock's bidirectional stream API and plays back the
24 kHz speech Nova returns. Supports barge-in: start talking and Nova stops.
Use headphones, otherwise Nova hears itself through the speakers and interrupts itself.
"""

import asyncio
import base64
import json
import os
import threading
import uuid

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

load_dotenv()  # reads AWS keys and options from .env in this folder

REGION = os.getenv("AWS_REGION", "us-east-1")
MODEL_ID = os.getenv("NOVA_SONIC_MODEL_ID", "amazon.nova-2-sonic-v1:0")  # or amazon.nova-sonic-v1:0
VOICE_ID = os.getenv("NOVA_VOICE", "matthew")
SYSTEM_PROMPT = (
    "You are a friendly voice assistant. Keep answers short and conversational, "
    "usually two or three sentences."
)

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
                elif self.role == "ASSISTANT" and self.stage == "SPECULATIVE":
                    print(f"Nova: {text}")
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
    print("Start talking. Press Ctrl+C to quit. Headphones recommended.\n")

    tasks = [asyncio.create_task(session.stream_mic()), asyncio.create_task(session.receive())]
    try:
        done, _ = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
        for t in done:
            if t.exception():
                print(f"\nSession ended with an error: {t.exception()}")
    finally:
        for t in tasks:
            t.cancel()
        await session.close()


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        print("\nBye!")
