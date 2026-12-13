import json, numpy as np, pandas as pd, sys
sys.path.insert(0, ".")  # run from the folder with features_v2.py
from features_v2 import LIMINAL, VP, BRIGHT
from scipy.stats import spearmanr
from sklearn.svm import SVR
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import f1_score, cohen_kappa_score
from sklearn.model_selection import LeaveOneGroupOut
lab = pd.read_csv("labels_round2.csv", encoding="utf-8-sig", index_col=0)
Z = np.load("features_v2.npz")
idx = {n: i for i, n in enumerate(Z["names"])}
S = pd.DataFrame(Z["scalar"][[idx[n] for n in lab.index]], columns=Z["scalar_cols"], index=lab.index)
COLS = LIMINAL + VP + BRIGHT
X = S[COLS].values; s = lab.adj_mean.values; y = lab.cls.astype(int).values
print("n", len(y), "classes", np.bincount(y), "raters-era n mean", lab.n.mean().round(2))
mk = lambda: make_pipeline(StandardScaler(), SVR(kernel="rbf", C=1.0, epsilon=0.2, gamma="scale"))
def cut(m, Xtr, ytr, Xte):
    ptr = m.predict(Xtr); share = np.cumsum(np.bincount(ytr, minlength=3))[:2] / len(ytr)
    return np.digitize(m.predict(Xte), np.quantile(ptr, share))
# Test 3 check: leave one photographer out
pref = np.array([g[:3] for g in lab.group])
p = np.zeros(len(y), int); mu = np.zeros(len(y))
for tr, te in LeaveOneGroupOut().split(X, y, pref):
    m = mk().fit(X[tr], s[tr]); p[te] = cut(m, X[tr], y[tr], X[te]); mu[te] = m.predict(X[te])
print("Test3  QWK %.3f  macroF1 %.3f  rho %.3f  LowHigh %.3f" % (cohen_kappa_score(y, p, weights="quadratic"), f1_score(y, p, average="macro"), spearmanr(mu, s).statistic, (abs(p - y) == 2).mean()))
# final model on all photos
m = mk().fit(X, s)
sc, svr = m[0], m[1]
ptr = m.predict(X); share = np.cumsum(np.bincount(y, minlength=3))[:2] / len(y)
cuts = np.quantile(ptr, share)
Xs = sc.transform(X)
gamma = 1.0 / (Xs.shape[1] * Xs.var())
# check our own formula equals sklearn predict
K = np.exp(-gamma * ((Xs[:, None, :] - svr.support_vectors_[None]) ** 2).sum(-1))
mine = K @ svr.dual_coef_[0] + svr.intercept_[0]
print("max diff own vs sklearn:", np.abs(mine - ptr).max(), "n SV", len(svr.support_vectors_), "cuts", cuts.round(3))
# reference distribution for percentiles shown in the demo (real photos only)
real = (lab.kind == "real").values
ref = {c: np.round(np.sort(S[c].values[real]), 6).tolist() for c in ["flat_block_share", "repetition_peak", "glcm_energy", "edge_density", "B_Lmean"]}
json.dump({"cols": COLS, "mean": sc.mean_.tolist(), "scale": sc.scale_.tolist(), "gamma": float(gamma),
           "sv": np.round(svr.support_vectors_, 6).tolist(), "coef": np.round(svr.dual_coef_[0], 6).tolist(),
           "intercept": float(svr.intercept_[0]), "cuts": cuts.tolist(), "ref": ref,
           "note": "SVR (RBF, C=1, epsilon=0.2) on 20 standardized features, trained on all 434 photos (final labels)"},
          open("static/demo/model.json", "w"))
print("in-sample class counts", np.bincount(np.digitize(ptr, cuts)))
