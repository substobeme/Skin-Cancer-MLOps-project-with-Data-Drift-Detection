import numpy as np
from numpy.linalg import norm
from scipy import linalg
import json, os, time

BASE = "/shared/embeddings/base_embeds.npy"
FUTURE = "/shared/embeddings/future_embeds.npy"
OUT = "/shared/drift.json"

# ---- wait for embeddings ----
while not (os.path.exists(BASE) and os.path.exists(FUTURE)):
    print("Waiting for embeddings...")
    time.sleep(2)

b = np.load(BASE)
f = np.load(FUTURE)

# 1. cosine drift
mu_b, mu_f = b.mean(0), f.mean(0)
cos_sim = np.dot(mu_b, mu_f) / (norm(mu_b)*norm(mu_f) + 1e-8)
cos_drift = 1.0 - cos_sim

# 2. FID
sigma_b = np.cov(b, rowvar=False)
sigma_f = np.cov(f, rowvar=False)
diff = mu_b - mu_f

covmean, _ = linalg.sqrtm(sigma_b @ sigma_f, disp=False)
if np.iscomplexobj(covmean):
    covmean = covmean.real

fid = diff @ diff + np.trace(sigma_b + sigma_f - 2 * covmean)

# 3. symmetric KL
def sym_kl(p, q, eps=1e-10):
    p, q = p + eps, q + eps
    return 0.5 * (np.sum(p*np.log(p/q)) + np.sum(q*np.log(q/p)))

kl_vals = []
for d in range(b.shape[1]):
    lo = min(b[:,d].min(), f[:,d].min())
    hi = max(b[:,d].max(), f[:,d].max())
    if lo == hi:
        continue
    pb,_ = np.histogram(b[:,d], bins=30, range=(lo,hi), density=True)
    pf,_ = np.histogram(f[:,d], bins=30, range=(lo,hi), density=True)
    pb /= pb.sum() + 1e-10
    pf /= pf.sum() + 1e-10
    kl_vals.append(sym_kl(pb, pf))

kl_drift = float(np.mean(kl_vals)) if kl_vals else 0.0

retrain = bool(
    cos_drift > 0.2 or
    fid > 50.0 or
    kl_drift > 0.1
)

# ---- atomic JSON write ----
tmp = OUT + ".tmp"
with open(tmp, "w") as f:
    json.dump({
        "cosine_drift": float(cos_drift),
        "fid": float(fid),
        "kl": float(kl_drift),
        "retrain": retrain
    }, f, indent=2)

os.replace(tmp, OUT)

print("Drift decision written")
