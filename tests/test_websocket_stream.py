import asyncio
import json
from pathlib import Path

import librosa
import websockets


PROJECT_ROOT = Path(__file__).resolve().parents[1]
AUDIO_PATH = PROJECT_ROOT / "audio" / "identity_clone_eval" / "identity_clone_02.wav"

WS_URL = "ws://127.0.0.1:8000/ws/stream?context_risk=0.8"


async def main():
    print("Loading:", AUDIO_PATH)

    audio, sample_rate = librosa.load(
        str(AUDIO_PATH),
        sr=16000,
        mono=True,
    )

    print(f"Audio: {len(audio) / 16000:.2f}s")
    print("Sample rate:", sample_rate)
    print("Connecting to:", WS_URL)

    async with websockets.connect(WS_URL) as websocket:

        status = await websocket.recv()
        print("\nSERVER STATUS:")
        print(status)

        chunk_size = 16000  # 1 second
        analysis_count = 0

        # Send audio chunks.
        for start in range(0, len(audio), chunk_size):
            chunk = audio[start:start + chunk_size]

            await websocket.send(chunk.astype("float32").tobytes())

            print(
                f"Sent audio: "
                f"{min(start + len(chunk), len(audio)) / 16000:.2f}s"
            )

        print("\nAll audio sent.")
        print("Waiting for analysis responses...\n")

        # Allow plenty of time for GPU inference.
        while True:
            try:
                message = await asyncio.wait_for(
                    websocket.recv(),
                    timeout=10.0,
                )

                data = json.loads(message)

                print("SERVER MESSAGE:")
                print(json.dumps(data, indent=2))

                if data.get("type") == "analysis":
                    analysis_count += 1

            except asyncio.TimeoutError:
                print("\nNo more server messages for 10 seconds.")
                break

            except websockets.exceptions.ConnectionClosed:
                print("\nWebSocket closed by server.")
                break

        print("\n================================")
        print("TOTAL ANALYSIS RESULTS:", analysis_count)
        print("================================")


if __name__ == "__main__":
    asyncio.run(main())
