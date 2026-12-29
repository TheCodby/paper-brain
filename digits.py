"""MNIST, turned into shaded squares the way the paper rules ask for."""
import gzip, os, urllib.request
import numpy as np

W, H = 14, 16                      # squares across and down
URL = "https://ossci-datasets.s3.amazonaws.com/mnist/"


def load(split):
    """split is 'train' or 't10k'. Returns images (n, 28, 28) and labels."""
    os.makedirs("data", exist_ok=True)
    out = []
    for kind, skip in (("images-idx3", 16), ("labels-idx1", 8)):
        path = f"data/{split}-{kind}-ubyte.gz"
        if not os.path.exists(path):
            urllib.request.urlretrieve(URL + os.path.basename(path), path)
        out.append(np.frombuffer(gzip.open(path).read(), np.uint8, offset=skip))
    return out[0].reshape(-1, 28, 28), out[1].astype(int)


def shade(images, min_ink=.2, thin=.45):
    """Stretch each digit to touch all four edges, then shade every square with enough ink.
    Thin digits (mostly 1s) are not stretched sideways; they stay in the middle."""
    out = np.zeros((len(images), H * W), np.float32)
    for n, x in enumerate(images):
        r = np.where(x.max(1) > 60)[0]
        c = np.where(x.max(0) > 60)[0]
        x = x[r[0]:r[-1] + 1, c[0]:c[-1] + 1].astype(np.float64) / 255
        h, w = x.shape
        S = np.zeros((h + 1, w + 1))
        S[1:, 1:] = x.cumsum(0).cumsum(1)
        sy = h / H
        sx = w / W if w >= thin * h else sy * H / W
        ye = np.clip((np.arange(H + 1) - H / 2) * sy + h / 2, 0, h)
        xe = np.clip((np.arange(W + 1) - W / 2) * sx + w / 2, 0, w)
        i = np.minimum(ye.astype(int), h - 1)
        f = (ye - i)[:, None]
        M = S[i] * (1 - f) + S[i + 1] * f
        i = np.minimum(xe.astype(int), w - 1)
        f = (xe - i)[None]
        M = M[:, i] * (1 - f) + M[:, i + 1] * f
        out[n] = ((M[1:, 1:] - M[:-1, 1:] - M[1:, :-1] + M[:-1, :-1]) / (sy * sx) > min_ink).ravel()
    return out


def shift(X, dy, dx):
    G = X.reshape(-1, H, W)
    Z = np.zeros_like(G)
    Z[:, max(0, dy):H + min(0, dy), max(0, dx):W + min(0, dx)] = \
        G[:, max(0, -dy):H + min(0, -dy), max(0, -dx):W + min(0, -dx)]
    return Z.reshape(len(X), -1)


def with_sloppy_copies(X, y, rng, moved=.3, flipped=.02):
    """Add a copy where some digits sit one square off and a few squares are shaded wrongly."""
    O = X.copy()
    which = rng.integers(0, 8, len(X))
    use = rng.random(len(X)) < moved
    for i, (a, b) in enumerate([(0, 1), (0, -1), (1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (-1, -1)]):
        m = use & (which == i)
        O[m] = shift(X[m], a, b)
    O = np.abs(O - (rng.random(O.shape) < flipped)).astype(np.float32)
    return np.concatenate([X, O]), np.concatenate([y, y])
