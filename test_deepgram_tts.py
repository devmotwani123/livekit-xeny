import asyncio
import os
from dotenv import load_dotenv

load_dotenv()

async def main():
    try:
        from livekit.plugins import deepgram
        print("Using Deepgram API Key:", os.getenv("DEEPGRAM_API_KEY")[:10] + "...")
        tts = deepgram.TTS(model="aura-asteria-en")
        print("TTS initialized.", type(tts))
        print("Synthesizing...")
        audio = tts.synthesize("Namaste! Kaise ho aap?")
        async for chunk in audio:
            print("Got an audio frame from Deepgram!")
            break
        print("Success.")
    except Exception as e:
        print("Failed:")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    asyncio.run(main())
