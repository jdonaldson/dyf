"""Descriptive, development only: identify dyf's largest stuck leaf, and compare ways of cutting stuck leaves.

A stuck leaf is one with far more than 2 * min_leaf points that the tree still did not split.
A. Is the biggest leaf just "close to its centre"? AUC of cosine-to-centre; memory-gain R2 of cosine vs the flag.
B. Cut that leaf into 8 pieces several ways. Outcomes: (1) neighbours kept together beyond chance on warm-up states;
   (2) held-out R2 on per-token kNN gain added by piece identity, over all controls plus the leaf flag.
   Nulls: random directions through the mean, and random assignment, 20 seeds each.
C. For the 12 largest stuck leaves: is there a valley along the top centred PC, against a Gaussian of the same n?
"""

import contextlib
import io
import pickle

import numpy as np
from stream_memory_arms import C, Tree, leaf_centres, load, pieces, tree_leaves  # noqa: F401

with contextlib.redirect_stdout(io.StringIO()):
    import flicker_bridges_confound_controls as ctl

X, _, _, mean = load("news_fit")
tree = pickle.load(open(C / "fits.pkl", "rb"))["tree1"]
leaves = [np.asarray(v["indices"]) for v in tree_leaves(tree)]
order = np.argsort([-len(v) for v in leaves])
big = int(order[0])
B = X[leaves[big]]
centre = B.mean(0)


class Router(Tree):
    def start(self, X, y):
        pass


rt = Router(tree, None, None)
own = rt.route(X[leaves[big]])
assert len(set(own)) == 1
blob_node = own[0]


# ---- 1-D cut points ----
def otsu(p):
    s = np.sort(p)
    n = len(s)
    k = np.arange(1, n)
    c = np.cumsum(s)
    a, b = c[:-1] / k, (c[-1] - c[:-1]) / (n - k)
    i = int(np.argmax(k * (n - k) * (a - b) ** 2))
    return (s[i] + s[i + 1]) / 2


def density(p):
    grid = np.linspace(*np.quantile(p, [0.02, 0.98]), 128)
    bw = 0.9 * min(p.std(), np.subtract(*np.quantile(p, [0.75, 0.25])) / 1.34) * len(p) ** -0.2
    h, e = np.histogram(p, 1024)
    m = (e[1:] + e[:-1]) / 2
    return grid, (np.exp(-0.5 * ((grid[:, None] - m) / bw) ** 2) * h).sum(1)


def valley(p):
    """Deepest point relative to the lower of the peaks on either side; depth 0 = unimodal."""
    g, f = density(p)
    low = np.minimum(np.maximum.accumulate(f), np.maximum.accumulate(f[::-1])[::-1])
    i = int(np.argmax(1 - f / low))
    return (g[i] if f[i] < low[i] else p.mean()), float(1 - f[i] / low[i])


CUTS = {"mean": np.mean, "median": np.median, "2-means": otsu, "valley": lambda p: valley(p)[0]}


def bisect(Z, cut, direction, levels=3):
    """Recursive cuts; returns a function giving piece ids 0..2^levels-1."""
    if levels == 0 or len(Z) < 16:
        return lambda Q: np.zeros(len(Q), int)
    w = direction(Z)
    b = cut(Z @ w)
    up = Z @ w > b
    lo, hi = bisect(Z[~up], cut, direction, levels - 1), bisect(Z[up], cut, direction, levels - 1)

    def f(Q):
        u = Q @ w > b
        out = np.empty(len(Q), int)
        out[~u], out[u] = lo(Q[~u]), hi(Q[u]) + 2 ** (levels - 1)
        return out

    return f


def top_pc(Z):
    Y = Z - Z.mean(0)
    return np.linalg.eigh(Y.T @ Y)[1][:, -1]


def kmeans8(Z, seed=0):
    from sklearn.cluster import KMeans

    m = KMeans(8, n_init=4, random_state=seed).fit(Z).cluster_centers_
    return lambda Q: ((m**2).sum(1) - 2 * Q @ m.T).argmin(1)


def shells(Z):
    e = np.quantile(Z @ centre, np.arange(1, 8) / 8)
    return lambda Q: np.searchsorted(e, Q @ centre)


methods = {f"centred PC, cut at {k}": bisect(B, c, top_pc) for k, c in CUTS.items()}
methods |= {"k-means 8": kmeans8(B), "8 shells round centre": shells(B)}
nulls = {"random direction via mean": [], "random assignment": []}
for s in range(20):
    g = np.random.default_rng(s)
    nulls["random direction via mean"].append(
        bisect(B, np.mean, lambda Z, g=g: g.standard_normal(Z.shape[1]).astype(np.float32))
    )
    nulls["random assignment"].append(lambda Q, g=g: g.integers(0, 8, len(Q)))

# ---- development tokens: which are in the leaf, and their states ----
where, cosc, states = {}, {}, {}
for p in np.unique(np.r_[ctl.tr["piece"], ctl.te["piece"]]):
    x = load(str(p), mean)[0][ctl.z[f"{p}/pos"]]
    where[p] = rt.route(x) == blob_node
    cosc[p] = x @ (centre / np.linalg.norm(centre))
    states[p] = x[where[p]]


def attach(name, per_piece):
    for d, s in ((ctl.tr, 0), (ctl.te, 1)):
        d[name] = np.concatenate([per_piece[p].astype(float) for o in ctl.ORDERS for p in pieces(f"{o}-{s}")])


attach("blob", where)
attach("cos_centre", cosc)
ctrl = ctl.base + ["dX", "dP", "tokgain"]


def add_r2(keys, extra):
    d = (ctl.y - ctl.predict(keys)) ** 2 - (ctl.y - ctl.predict(keys + extra)) ** 2
    v = 1000 * (ctl.wts @ np.bincount(ctl.block, d)) / (ctl.wts @ ctl.den)
    return 1000 * d.sum() / ctl.tss.sum(), *np.quantile(v, [0.025, 0.975])


rk = np.argsort(np.argsort(X @ centre)) + 1.0
lab = np.zeros(len(X), bool)
lab[leaves[big]] = True
n1 = lab.sum()
auc = (rk[lab].sum() - n1 * (n1 + 1) / 2) / (n1 * (len(X) - n1))
top = np.argsort(-(X @ centre))[:n1]
print(
    f"A. leaf n={n1}; cosine-to-centre AUC {auc:.4f}; of the {n1} states nearest the centre, {lab[top].mean():.3f} are in the leaf"
)
near = [where[p] for p in where]
print("   share of sampled dev tokens in leaf", round(float(np.concatenate(near).mean()), 3))
for n, k, e in (
    ("leaf flag", ctrl, ["blob"]),
    ("cosine", ctrl, ["cos_centre"]),
    ("flag after cosine", ctrl + ["cos_centre"], ["blob"]),
    ("cosine after flag", ctrl + ["blob"], ["cos_centre"]),
):
    print("   gain R2 x1000 added by %-18s %+.2f [%+.2f, %+.2f]" % (n, *add_r2(k, e)))  # noqa: UP031

# ---- B ----
S = B @ B.T
np.fill_diagonal(S, -9)
nn = np.argpartition(-S, 32, 1)[:, :32]


def score(f, boot=True):
    c = f(B)
    kept = (c[nn] == c[:, None]).mean()
    sh = np.bincount(c, minlength=8) / len(c)
    adj = (kept - (sh**2).sum()) / (1 - (sh**2).sum())
    ids = {p: f(states[p]) for p in states}
    names = []
    for j in range(1, 8):
        col = {}
        for p in states:
            v = np.zeros(len(where[p]))
            v[where[p]] = ids[p] == j
            col[p] = v
        attach(f"pc{j}", col)
        names.append(f"pc{j}")
    return adj, sh.min(), sh.max(), add_r2(ctrl + ["blob"], names)


print("B. method | neighbours kept beyond chance (1 = all) | smallest, largest piece | gain R2 x1000 added")
for n, f in methods.items():
    a, lo, hi, r = score(f)
    print(f"   {n:27s} {a:.3f} | {lo:.3f} {hi:.3f} | {r[0]:+.2f} [{r[1]:+.2f}, {r[2]:+.2f}]")
for n, fs in nulls.items():
    v = [score(f) for f in fs]
    a, r = np.array([x[0] for x in v]), np.array([x[3][0] for x in v])
    print(f"   {n:27s} {a.mean():.3f} (max {a.max():.3f}) | | {r.mean():+.2f} (range {r.min():+.2f} to {r.max():+.2f})")

# ---- C ----
print(
    "C. stuck leaf n | valley depth on top centred PC (Gaussian 95th pct) | share below the cut: mean, 2-means, valley"
)
for j in order[:12]:
    Z = X[leaves[j]]
    p = Z @ top_pc(Z)
    g = np.random.default_rng(0)
    null = np.quantile([valley(g.standard_normal(len(p)))[1] for _ in range(200)], 0.95)
    print(
        f"   {len(p):5d} | {valley(p)[1]:.3f} ({null:.3f}) | "
        + " ".join(f"{(p <= CUTS[k](p)).mean():.2f}" for k in ("mean", "2-means", "valley"))
    )
