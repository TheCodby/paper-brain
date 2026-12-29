"""Learn the ten cards by moving one dot at a time. Writes trained.json and compares it with cards.json."""
import json
import numpy as np
from digits import H, W, load, shade

DOTS, SHARP, MOVES = 76, .9, 2024            # dots per card, softness of the score, where the published run stops
rng = np.random.default_rng(7)


def shift(X, dy, dx):
    G = X.reshape(-1, H, W)
    Z = np.zeros_like(G)
    Z[:, max(0, dy):H + min(0, dy), max(0, dx):W + min(0, dx)] = \
        G[:, max(0, -dy):H + min(0, -dy), max(0, -dx):W + min(0, -dx)]
    return Z.reshape(len(X), -1)


def with_sloppy_copies(X, y, moved=.3, flipped=.02):
    """Add a copy where some digits sit one square off and a few squares are shaded wrongly."""
    O = X.copy()
    which = rng.integers(0, 8, len(X))
    use = rng.random(len(X)) < moved
    for i, (a, b) in enumerate([(0, 1), (0, -1), (1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (-1, -1)]):
        m = use & (which == i)
        O[m] = shift(X[m], a, b)
    O = np.abs(O - (rng.random(O.shape) < flipped)).astype(np.float32)
    return np.concatenate([X, O]), np.concatenate([y, y])


def loss(S, k):
    z = S * SHARP
    z = z - z.max(1, keepdims=True)
    return -(z[np.arange(len(k)), k] - np.log(np.exp(z).sum(1))).mean()


images, y = load("train")
X = shade(images)
Xa, ya = with_sloppy_copies(X[:50000], y[:50000])
V, yv = X[50000:], y[50000:]                 # practice digits: watched, never learned from

Q = np.zeros((H * W, 10), np.float32)
for d in range(10):
    Q[rng.choice(H * W, DOTS, False), d] = 1
moves = 0
print(f"start {((V @ Q).argmax(1) == yv).mean():.1%}")
while moves < MOVES:
    B = 24000 if moves > DOTS * 8 else 8000
    j = rng.choice(len(Xa), B, False)
    x, k = Xa[j], ya[j]
    S = x @ Q
    L = loss(S, k)
    for d in rng.permutation(10):
        z = S * SHARP
        z -= z.max(1, keepdims=True)
        p = np.exp(z)
        p /= p.sum(1, keepdims=True)
        g = x.T @ (p[:, d] - (k == d)) / B * SHARP          # which squares help or hurt card d
        on, off = np.where(Q[:, d] > 0)[0], np.where(Q[:, d] == 0)[0]
        on, off = on[np.argsort(-g[on])[:3]], off[np.argsort(g[off])[:3]]
        best = (L - 2e-5,)
        for a in on:                                        # try the most promising moves for real
            for b in off:
                if g[a] - g[b] <= 0:
                    continue
                keep = S[:, d].copy()
                S[:, d] += x[:, b] - x[:, a]
                new = loss(S, k)
                S[:, d] = keep
                if new < best[0]:
                    best = (new, a, b)
        if len(best) > 1:
            L, a, b = best
            Q[a, d], Q[b, d] = 0, 1
            S[:, d] += x[:, b] - x[:, a]
            moves += 1
            if moves % 200 == 0:
                print(f"{moves} moves {((V @ Q).argmax(1) == yv).mean():.1%}", flush=True)
            if moves == MOVES:
                break
cards = ["".join(str(int(v)) for v in Q[:, d]) for d in range(10)]
json.dump(cards, open("trained.json", "w"))
print(f"{moves} moves {((V @ Q).argmax(1) == yv).mean():.1%} | same as cards.json: {cards == json.load(open('cards.json'))}")
