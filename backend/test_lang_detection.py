import os
import sys
import ssl
import logging
from pathlib import Path
import torchaudio

# Patch torchaudio for SpeechBrain compatibility
if not hasattr(torchaudio, "list_audio_backends"):
    torchaudio.list_audio_backends = lambda: []

# Bypass SSL verification for model downloads
ssl._create_default_https_context = ssl._create_unverified_context

# Add current directory to path
sys.path.append(os.getcwd())

from main import SpeechRecognizer, WHISPER_AVAILABLE, SPEECHBRAIN_AVAILABLE

def test_language_detection():
    print("="*60)
    print("Testing Multi-Model Language Detection")
    print("="*60)
    
    print(f"Whisper Available: {WHISPER_AVAILABLE}")
    print(f"SpeechBrain Available: {SPEECHBRAIN_AVAILABLE}")
    
    recognizer = SpeechRecognizer()
    print(f"Active Method: {recognizer.method}")
    
    # Check if SpeechBrain model loaded
    if hasattr(recognizer, 'lang_id_model') and recognizer.lang_id_model:
        print("✓ SpeechBrain LangID model loaded")
    else:
        print("✗ SpeechBrain LangID model NOT loaded")

    # Test with a dummy file if available, or just check initialization
    # We can use the file from reproduce_issue.py if it exists
    test_file = "uploads/20251123_124923_sneha _20251114_071317.wav"
    
    if os.path.exists(test_file):
        print(f"\nTesting with file: {test_file}")
        text, lang = recognizer.transcribe(test_file)
        print(f"\nFinal Result:")
        print(f"Language: {lang}")
        print(f"Text: {text[:100]}...")
    else:
        print(f"\nTest file not found: {test_file}")
        print("Skipping actual transcription test.")

if __name__ == "__main__":
    test_language_detection()
