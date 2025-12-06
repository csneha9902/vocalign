
from lingua import Language, IsoCode639_1

try:
    code = IsoCode639_1.FR
    lang = Language.from_iso_code_639_1(code)
    print(f"FR -> {lang.name}")
except Exception as e:
    print(f"Error: {e}")
