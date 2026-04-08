import asyncio
import os
from dotenv import load_dotenv

load_dotenv()

async def test_provider(model_name, provider_name, voice_name=None):
    from livekit.agents import inference
    print(f"\n--- Testing {provider_name} ({model_name}) ---")
    try:
        if voice_name:
            tts = inference.TTS(model=model_name, voice=voice_name)
        else:
            tts = inference.TTS(model=model_name)
        
        audio = tts.synthesize("Hello world!")
        async for chunk in audio:
            print("SUCCESS! Got audio.")
            return True
    except Exception as e:
        print(f"FAILED: {type(e).__name__}: {e}")
        return False

async def main():
    models = [
        ("cartesia/sonic-3", "Cartesia Default", None),
        ("cartesia/sonic", "Cartesia Sonic Default", None),
        ("cartesia/sonic-3", "Cartesia Indian Lady", "3b554273-4299-48b9-9aaf-eefd438e3941"),
        ("elevenlabs/eleven_multilingual_v2", "ElevenLabs Default", None),
        ("elevenlabs/eleven_turbo_v2", "ElevenLabs Turbo", None),
        ("deepgram/aura-asteria-en", "Deepgram Aura Asteria", None),
        ("google/tts-1", "Google TTS", None)
    ]
    for m in models:
        await test_provider(m[0], m[1], m[2])

if __name__ == "__main__":
    asyncio.run(main())
