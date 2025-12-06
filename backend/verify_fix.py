
import sys
import os

# Add backend to path
sys.path.append(os.getcwd())

print("Importing main module...")
try:
    from main import detect_language_with_lingua
    print("Import successful.")
except ImportError as e:
    print(f"Import failed: {e}")
    sys.exit(1)

# Test cases
test_cases = [
    ("Hello how are you", "English"),
    ("Hola como estas", "Spanish"),
    ("Bonjour comment allez vous", "French"),
    ("नमस्ते आप कैसे हैं", "Hindi"),
    ("你好", "Chinese"),
]

print("\nTesting detect_language_with_lingua:")
for text, expected in test_cases:
    result = detect_language_with_lingua(text)
    print(f"'{text}' -> {result} (Expected: {expected})")
    if expected in result: # result might be "Chinese" or "Mandarin Chinese" etc.
        print("  PASS")
    else:
        print("  FAIL (or mismatch)")

print("\nVerification complete.")
