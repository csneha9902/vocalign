
import sys
import os
sys.path.append(os.getcwd())

try:
    import main
    print("Imported main successfully")
    print("Attributes in main:")
    print([x for x in dir(main) if "detect" in x])
except Exception as e:
    print(f"Import failed: {e}")
