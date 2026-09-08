import subprocess
import sys

from starDictionary import stars
starsKeys = list(stars.keys())
starsKeys = ['G']
for key in starsKeys:
    result = subprocess.run([sys.executable, r"C:\Users\adamc\DaMaGE\damage_core\entire_simulation.py", key], check=True)
    print("Script finished with return code:", result.returncode)