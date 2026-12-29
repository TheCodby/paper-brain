"""Play the paper rules on the 10,000 MNIST test digits: count covered dots, highest wins, ties go to the smaller digit."""
import json
import numpy as np
from digits import load, shade

images, labels = load("t10k")
squares = shade(images)
for name in ("cards", "cards-20", "cards-30", "cards-50"):
    cards = np.array([[int(c) for c in card] for card in json.load(open(name + ".json"))])
    per_digit = len(cards) // 10                 # cards are stored digit by digit
    covered = squares @ cards.T                  # dots covered on every card
    guess = covered.argmax(1) // per_digit       # argmax takes the first, so the smaller digit wins a tie
    print(f"{len(cards)} cards: {(guess == labels).mean():.2%} right, about {covered.sum(1).mean():.0f} dots to count")
    print("   " + "  ".join(f"{d}: {(guess[labels == d] == d).mean():.1%}" for d in range(10)))
