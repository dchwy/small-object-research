"""GPU/model smoke test without loading any dataset or training."""
from pathlib import Path
import argparse
import json
import platform
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
YOLOX = Path('/kaggle/working/huy-demo-YOLOX')
sys.path.insert(0, str(YOLOX))
import torch
from yolox.exp import Exp

def git(*args):
    return subprocess.check_output(['git', *args], text=True).strip()

if __name__ == '__main__':
    assert torch.cuda.is_available(), 'Enable a GPU in Kaggle settings.'
    exp = Exp()
    exp.depth, exp.width, exp.num_classes = 0.33, 0.50, 8
    model = exp.get_model().cuda().eval()
    with torch.inference_mode():
        result = model(torch.zeros(1, 3, 800, 800, device='cuda'))
    assert tuple(result.shape) == (1, 13125, 13), result.shape
    report = {
        'status': 'PASS', 'test': 'random-weight forward only; no training or AP',
        'python': platform.python_version(), 'torch': str(torch.__version__),
        'cuda_runtime': torch.version.cuda, 'gpu': torch.cuda.get_device_name(0),
        'gpu_memory_gib': torch.cuda.get_device_properties(0).total_memory / 2**30,
        'yolox_commit': git('-C', str(YOLOX), 'rev-parse', 'HEAD'),
        'project_commit': git('-C', str(ROOT), 'rev-parse', 'HEAD'),
        'project_dirty': bool(git('-C', str(ROOT), 'status', '--porcelain')),
        'output_shape': list(result.shape),
        'command': 'python scripts/check_environment.py',
    }
    parser = argparse.ArgumentParser()
    parser.add_argument('--output-dir', default=str(ROOT / 'reports'))
    args = parser.parse_args()
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / 'environment.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    (out / 'pip-freeze.txt').write_text(subprocess.check_output([sys.executable, '-m', 'pip', 'freeze'], text=True), encoding='utf-8')
    (out / 'nvidia-smi.txt').write_text(subprocess.check_output(['nvidia-smi'], text=True), encoding='utf-8')
    print(json.dumps(report, indent=2))
