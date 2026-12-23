import numpy as np, pandas as pd
def load_pcd_ascii(path):
    with open(path, "rb") as f:
        n = 0
        while True:
            n += 1
            if f.readline().decode("ascii", "replace").startswith("DATA"): break
    df = pd.read_csv(path, skiprows=n, sep=" ", header=None, names=["x","y","z","i"], dtype=np.float32, engine="c", na_filter=False)
    return df[["x","y","z"]].to_numpy()
