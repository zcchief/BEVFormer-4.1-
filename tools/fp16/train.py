"""Compatibility wrapper for OpenMMLab 2.x AMP training.

Use `tools/train.py --amp` directly in new workflows. This wrapper is kept to
avoid breaking existing shell scripts.
"""

import os
import subprocess
import sys


if __name__ == '__main__':
    train_py = os.path.join(os.path.dirname(__file__), '..', 'train.py')
    cmd = [sys.executable, train_py, *sys.argv[1:]]
    if '--amp' not in cmd:
        cmd.append('--amp')
    raise SystemExit(subprocess.call(cmd))
