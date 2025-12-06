
from lingua import Language, LanguageDetectorBuilder

SUPPORTED_LANGUAGES = [
    Language.ENGLISH,
    Language.HINDI,
    Language.TAMIL,
    Language.TELUGU,
]

detector = LanguageDetectorBuilder.from_languages(*SUPPORTED_LANGUAGES).build()

texts = [
    "Hello how are you",
    "Hola como estas",
    "Bonjour comment allez vous",
    "नमस्ते आप कैसे हैं",
]

print("Restricted Detector Results:")
for text in texts:
    lang = detector.detect_language_of(text)
    print(f"'{text}' -> {lang}")

print("\nAll Languages Detector Results:")
all_detector = LanguageDetectorBuilder.from_all_languages().build()
for text in texts:
    lang = all_detector.detect_language_of(text)
    print(f"'{text}' -> {lang}")
