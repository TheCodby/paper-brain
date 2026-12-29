"""Play the paper rules on the 10,000 MNIST test digits: count covered dots, highest wins, ties go to the smaller digit."""
import json
import numpy as np
from digits import load, shade

cards = np.array([[int(c) for c in card] for card in json.load(open("cards.json"))])
images, labels = load("t10k")
covered = shade(images) @ cards.T            # dots covered on each of the ten cards
guess = covered.argmax(1)                    # argmax takes the first, so the smaller digit wins a tie
print(f"{(guess == labels).mean():.2%} of {len(labels)} right")
for d in range(10):
    print(d, f"{(guess[labels == d] == d).mean():.1%}")
