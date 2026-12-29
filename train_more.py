"""Learn 20, 30 or 50 cards by moving one dot at a time: python train_more.py 50
Each digit gets several cards and its best one counts. Writes trained-50.json and compares it with cards-50.json."""
import json
import sys
import numpy as np
from digits import H, W, load, shade, with_sloppy_copies

CARDS = int(sys.argv[1])
K, M = CARDS // 10, CARDS                        # cards per digit, cards in total. Card c belongs to digit c // K
DOTS, SHARP = 76, .6
rng = np.random.default_rng({20: 7, 30: 7, 50: 3}[CARDS])

images, y = load("train")
X = shade(images)
Xa, ya = with_sloppy_copies(X[:50000], y[:50000], rng)
V, yv = X[50000:], y[50000:]                     # practice digits: watched, never learned from

# Split each digit's examples into K handwriting styles, so every card starts out with its own style.
style = np.zeros(len(Xa), int)
for d in range(10):
    P = X[:50000][y[:50000] == d]
    mid = P[rng.choice(len(P), K, False)].copy()
    for _ in range(15):
        near = (-2 * P @ mid.T + (mid ** 2).sum(1)).argmin(1)
        mid = np.stack([P[near == k].mean(0) if (near == k).any() else P[rng.integers(len(P))] for k in range(K)])
    m = ya == d
    style[m] = d * K + (-2 * Xa[m] @ mid.T + (mid ** 2).sum(1)).argmin(1)

Q = np.zeros((H * W, M), np.float32)
for c in range(M):
    Q[rng.choice(H * W, DOTS, False), c] = 1
practice = lambda: f"{((V @ Q).argmax(1) // K == yv).mean():.1%}"
print("start", practice())

moves = quiet = 0
while quiet < 2:                                 # stop after two rounds with nothing left to improve
    warm = moves < M * DOTS * .45                # early on, a digit is only scored on the card for its style
    n = moves / (M * DOTS)
    B, need = (8000, 6e-5) if n < .6 else (30000, 3e-5) if n < 1.4 else (len(Xa), 4e-6)
    if B < len(Xa):
        j = rng.choice(len(Xa), B, False)
        x, k, st = Xa[j], ya[j], style[j]
    else:
        x, k, st = Xa, ya, style
    S, rows, moved = x @ Q, np.arange(B), 0
    for c in rng.permutation(M):
        d = c // K
        D = S.reshape(B, 10, K).max(2)           # each digit's best card
        own = k == d
        others = np.delete(S[:, d * K:d * K + K], c - d * K, 1).max(1)
        if warm:
            D[rows, k] = S[rows, st]
        ref = D.max(1)
        E = np.exp((D - ref[:, None]) * SHARP)
        rest = E.sum(1) - E[:, d]
        target = D[rows, k]

        def loss(s):
            v = np.maximum(others, s)
            if warm:
                v = np.where(own, np.where(st == c, s, D[:, d]), v)
            return ((ref - np.where(own, v, target)) * SHARP + np.log(rest + np.exp((v - ref) * SHARP))).mean()

        s0 = S[:, c]
        l0 = loss(s0)
        counts = s0 >= others
        if warm:
            counts = np.where(own, st == c, counts)
        p = E[:, d] / (rest + E[:, d])
        g = x.T @ (((p - own) * counts).astype(np.float32)) / B * SHARP     # which squares help or hurt this card
        on, off = np.where(Q[:, c] > 0)[0], np.where(Q[:, c] == 0)[0]
        on, off = on[np.argsort(-g[on])[:4]], off[np.argsort(g[off])[:4]]
        best = (l0 - need / K,)
        for a in on:                             # try the most promising moves for real
            for b in off:
                if g[a] - g[b] > 0:
                    new = loss(s0 + x[:, b] - x[:, a])
                    if new < best[0]:
                        best = (new, a, b)
        if len(best) > 1:
            _, a, b = best
            Q[a, c], Q[b, c] = 0, 1
            S[:, c] += x[:, b] - x[:, a]
            moves += 1
            moved += 1
            if moves % 500 == 0:
                print(moves, "moves", practice(), flush=True)
    quiet = 0 if moved else quiet + 1

cards = ["".join(str(int(v)) for v in Q[:, c]) for c in range(M)]
json.dump(cards, open(f"trained-{CARDS}.json", "w"))
print(f"{moves} moves {practice()} | same as cards-{CARDS}.json: {cards == json.load(open(f'cards-{CARDS}.json'))}")
