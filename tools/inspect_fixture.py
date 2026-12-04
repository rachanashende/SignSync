"""Print file names, array names, shapes and dtypes only (no landmark values)."""
import sys
from pathlib import Path

import numpy as np

case = Path(sys.argv[1])
for path in sorted(case.iterdir()):
    print(path.name)
    if path.suffix == ".npy":
        a = np.load(path, allow_pickle=False)
        print("   ", a.shape, a.dtype)
    elif path.suffix == ".npz":
        with np.load(path, allow_pickle=False) as z:
            for key in z.files:
                print("   ", key, z[key].shape, z[key].dtype)
