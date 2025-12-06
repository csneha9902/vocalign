import os
import sys
import warnings
import logging

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Add current directory to path so we can import main
sys.path.append(os.getcwd())

print("--- Environment Check ---")
try:
    import whisper
    print(f"Whisper importable: Yes")
except ImportError as e:
    print(f"Whisper importable: No ({e})")

try:
    import speech_recognition as sr
    print(f"SpeechRecognition importable: Yes")
except ImportError as e:
    print(f"SpeechRecognition importable: No ({e})")

try:
    import librosa
    print(f"Librosa importable: Yes")
except ImportError as e:
    print(f"Librosa importable: No ({e})")

print("\n--- Importing Backend ---")
from main import SpeechRecognizer, GenderClassifier, AudioPreprocessor, WHISPER_AVAILABLE, SPEECH_RECOGNITION_AVAILABLE

print(f"WHISPER_AVAILABLE in main: {WHISPER_AVAILABLE}")
print(f"SPEECH_RECOGNITION_AVAILABLE in main: {SPEECH_RECOGNITION_AVAILABLE}")

def test_recognition(file_path):
    if not os.path.exists(file_path):
        print(f"File not found: {file_path}")
        return

    print(f"\n--- Testing File: {file_path} ---")
    
    # Preprocess (convert to wav if needed)
    preprocessor = AudioPreprocessor()
    wav_path, duration = preprocessor.load_and_convert_audio(file_path)
    print(f"Converted to: {wav_path} (Duration: {duration:.2f}s)")

    # Test Language Detection
    print("\nTesting Language Detection...")
    recognizer = SpeechRecognizer()
    print(f"Recognizer Method: {recognizer.method}")
    text, lang = recognizer.transcribe(wav_path)
    print(f"Detected Language: {lang}")
    print(f"Transcription Preview: {text[:50]}...")

    # Test Gender Detection
    print("\nTesting Gender Detection...")
    gender_classifier = GenderClassifier()
    # Create a dummy segment for the whole file
    segments = [{'start': 0, 'end': min(duration, 10), 'speaker': 'TEST'}]
    gender = gender_classifier.detect(wav_path, segments)
    print(f"Detected Gender: {gender}")

if __name__ == "__main__":
    # Use one of the uploaded files
    test_file = "uploads/20251123_124923_sneha _20251114_071317.wav"
    test_recognition(test_file)
