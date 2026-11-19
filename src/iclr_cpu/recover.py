"""Local data helpers only. Network recovery and private repository access omitted."""
import hashlib
import pickle
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
WORK = ROOT / "local_analysis/iclr_2027_cpu_20260915"
SOURCE = WORK / "source"


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for part in iter(lambda: f.read(1024 * 1024), b""):
            h.update(part)
    return h.hexdigest()


class PlainUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        import numpy as np
        if (module, name) == ("torch.torch_version", "TorchVersion"):
            return str
        if module in {"numpy.core.multiarray", "numpy._core.multiarray"}:
            if name in {"_reconstruct", "scalar"}:
                return getattr(np.core.multiarray, name)
        if module == "numpy" and name in {"dtype", "ndarray"}:
            return getattr(np, name)
        raise pickle.UnpicklingError("Non-allowlisted pickle global prohibited")


def plain_load(path):
    with Path(path).open("rb") as f:
        return PlainUnpickler(f).load()
