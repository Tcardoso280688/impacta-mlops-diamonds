import subprocess
import sys


def test_train_script_runs():
    cmd = [sys.executable, "train.py", "--n_estimators", "10"]
    result = subprocess.run(cmd, capture_output=True, text=True)
    assert result.returncode == 0