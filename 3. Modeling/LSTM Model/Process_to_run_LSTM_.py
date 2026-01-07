# Process_to_run_LSTM_.py
# Driver script: unzips project (optional), installs requirements, runs training + evaluation.

import os
import subprocess
import sys


def run(cmd):
    print(f"\n>>> Running: {cmd}\n")
    subprocess.run(cmd, shell=True, check=False)


def main():
    # Unzip any uploaded project zip into project/
    for f in os.listdir("."):
        if f.endswith(".zip"):
            print("Unzipping:", f)
            run(f'unzip -o "{f}" -d project/')

    # Install requirements
    if os.path.exists("requirements.txt"):
        run("pip install -r requirements.txt")
    elif os.path.exists("project/requirements.txt"):
        run("pip install -r project/requirements.txt")
    else:
        print("No requirements.txt found – skipping install.")

    # Change directory into project if available
    if os.path.exists("project"):
        os.chdir("project")

    print("\nContents of current directory:")
    run("ls -lha")

    print("\n=== Running LSTM Training ===")
    run("python main_train.py")

    print("\n=== Running LSTM Evaluation ===")
    run("python main_eval.py")


if __name__ == "__main__":
    main()
