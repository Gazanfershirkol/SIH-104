import asyncio
import numpy as np
import websockets

async def main():
    ws = await websockets.connect(
        "ws://127.0.0.1:8000/ws/stream?context_risk=0.0"
    )

    print("SERVER:", await ws.recv())

    silence = np.zeros(16000, dtype=np.float32)

    for i in range(6):
        await ws.send(silence.tobytes())
        print(f"Sent silence: {i + 1}s")

    await asyncio.sleep(2)

    try:
        while True:
            msg = await asyncio.wait_for(ws.recv(), timeout=1)
            print("SERVER MESSAGE:")
            print(msg)
    except asyncio.TimeoutError:
        print("No more messages.")

    await ws.close()

asyncio.run(main())
