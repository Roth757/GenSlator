"""
GenSlator core pipeline package.

Steps & Utilities:
    1. transcriber    - MP4 -> English SRT (faster-whisper)
    2. translator     - English SRT -> Khmer SRT (Gemini)
    3. tts_engine     - Khmer SRT -> synced clips / dubbed MP3 / podcast MP3 (Edge TTS)
    4. video_merger   - Original MP4 + TTS manifest -> zero-drift Khmer dubbed MP4
    5. video_splitter - Silence-aware lossless long-video splitter & dubbed clip merger
"""
