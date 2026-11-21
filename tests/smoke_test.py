import sys
from pathlib import Path

def main():
    print("================================")
    print("VeriRAG Environment Smoke Test")
    print("================================")

    print(f"Python version: {sys.version}")
    print(f"Python executable: {sys.executable}")
    print(f"Project directory: {Path.cwd()}")

    assert sys.version_info.major == 3
    assert sys.version_info.minor == 12

    print("\nEnvironment verification: PASSED")

if __name__ == "__main__":
    main()
