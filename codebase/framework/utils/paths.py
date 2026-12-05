import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
PKGS_ROOT = ROOT / 'third_party'
DEFAULT_RESULTS_ROOT = Path(os.environ.get('CODE2RSI_OUTPUT', ROOT / 'outputs'))
DEFAULT_OMNIWEAVING_REPO = Path(os.environ.get('OMNIWEAVING_REPO', PKGS_ROOT / 'OmniWeaving'))
DEFAULT_OMNIWEAVING_MODEL_PATH = Path(os.environ.get('OMNIWEAVING_MODEL_PATH', ROOT / 'checkpoints/OmniWeaving'))
OMNIWEAVING_PYTHON = Path(os.environ.get('OMNIWEAVING_PYTHON', sys.executable))
APPTAINER_IMAGE = Path(os.environ.get('OMNIWEAVING_APPTAINER_IMAGE', ROOT / 'runtime/omniweaving.sif'))
APPTAINER_BIND_ROOT = Path(os.environ.get('OMNIWEAVING_BIND_ROOT', ROOT))
HF_HOME = Path(os.environ.get('HF_HOME', Path.home() / '.cache/huggingface'))
BLENDER_TOOLS_ROOT = Path(os.environ.get('BLENDER_TOOLS_ROOT', ROOT / 'runtime'))
BLENDER_BIN_PATTERNS = (str(BLENDER_TOOLS_ROOT / 'blender/blender'), str(BLENDER_TOOLS_ROOT / 'blender*/blender'))
