import asyncio
import os
from dotenv import load_dotenv

load_dotenv()

async def main():
    try:
        from livekit.plugins import cartesia
        print("Using Cartesia API Key:", os.getenv("CARTESIA_API_KEY")[:10] + "...")
        tts = cartesia.TTS(
            voice=os.getenv("TTS_VOICE"),
            speed=1.0,
        )
        print("TTS initialized.", type(tts))
        print("Synthesizing...")
        audio = tts.synthesize("Namaste! Kaise ho aap?")
        async for chunk in audio:
            print("Got an audio frame from Cartesia!")
            break
        print("Success.")
    except Exception as e:
        print("Failed:")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    asyncio.run(main())
