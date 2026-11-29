import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent

DATA_DIR = PROJECT_ROOT / "assets"
FASTA_DIR = PROJECT_ROOT / "fasta-file"
MMSEQS2_DIR = PROJECT_ROOT / "MMseqs2"
EMBEDDINGS_DIR = PROJECT_ROOT / "embeddings"
FIGURES_DIR = PROJECT_ROOT / "figures"

for d in (DATA_DIR, FASTA_DIR, MMSEQS2_DIR, EMBEDDINGS_DIR, FIGURES_DIR):
    d.mkdir(parents=True, exist_ok=True)

src_path = str(PROJECT_ROOT / "src")
if src_path not in sys.path:
    sys.path.append(src_path)

os.environ["JAX_DISABLE_JIT"] = "True"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
