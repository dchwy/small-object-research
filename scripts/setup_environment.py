"""Run on Kaggle: install dependencies and pin the upstream YOLOX checkout."""
from pathlib import Path
import subprocess
import sys

COMMIT = '6ddff4824372906469a7fae2dc3206c7aa4bbaee'
ROOT = Path(__file__).resolve().parents[1]
YOLOX = Path('/kaggle/working/huy-demo-YOLOX')

def run(*args):
    subprocess.run(list(args), check=True)

if __name__ == '__main__':
    if not Path('/kaggle/working').is_dir():
        raise SystemExit('Run this script on Kaggle.')
    if not YOLOX.exists():
        run('git', 'clone', 'https://github.com/Megvii-BaseDetection/YOLOX.git', str(YOLOX))
    status = subprocess.check_output(['git', '-C', str(YOLOX), 'status', '--porcelain'], text=True)
    if status.strip():
        raise SystemExit('YOLOX has local edits; save them before changing its version.')
    run('git', '-C', str(YOLOX), 'checkout', '--detach', COMMIT)
    run(sys.executable, '-m', 'pip', 'install', '-r', str(ROOT / 'requirements.txt'))
    print('Setup finished. PyTorch was kept as supplied by Kaggle.')
