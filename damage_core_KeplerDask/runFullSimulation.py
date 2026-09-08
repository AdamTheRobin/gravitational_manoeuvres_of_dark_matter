import subprocess
import sys
import multiprocessing as mp
from starDictionary import stars

# starKeys = list(stars.keys())
starKeys = ["G"]
for key in starKeys:
    print(f"Now the {key} is given")
    print(f"####################################################")
    result = subprocess.run([sys.executable, "fluxOfSystem_repair.py", key])
    print(f"####################################################")
    print(f"System {key} is done")