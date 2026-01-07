# run_all.py
# Run training + evaluation for the LSTM project.

import os
import subprocess
import sys


def run(cmd):
    print(f"\n>>> Running: {cmd}\n")
    result = subprocess.run(cmd, shell=True)
    if result.returncode != 0:
        print(f"Error running command: {cmd}")
        sys.exit(1)


def main():
    ROOT = os.path.dirname(os.path.abspath(__file__))
    req_path = os.path.join(ROOT, "requirements.txt")
    train_path = os.path.join(ROOT, "main_train.py")
    eval_path = os.path.join(ROOT, "main_eval.py")

    # 1 — Install requirements if they exist
    if os.path.exists(req_path):
        print("Installing dependencies from requirements.txt...")
        run(f"pip install -r \"{req_path}\"")
    else:
        print("No requirements.txt found — skipping installation.")

    # 2 — Train model
    if os.path.exists(train_path):
        print("\n=== Starting Training (main_train.py) ===")
        run(f"python \"{train_path}\"")
    else:
        print("main_train.py not found.")
        sys.exit(1)

    # 3 — Evaluate model
    if os.path.exists(eval_path):
        print("\n=== Starting Evaluation (main_eval.py) ===")
        run(f"python \"{eval_path}\"")
    else:
        print("main_eval.py not found.")
        sys.exit(1)

    print("\n\n>>> All tasks completed successfully! <<<\n")


if __name__ == "__main__":
    main()
