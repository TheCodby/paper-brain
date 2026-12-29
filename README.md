# paper-brain

Ten paper cards that read handwritten digits. You lay a drawing on each card, count the dots it covers, and the highest count is the answer.

**[Watch them learn and try your own digit](https://thecodby.github.io/paper-brain/)** · **[Print the cards (PDF)](https://thecodby.github.io/paper-brain/paper-cards.pdf)**

![The finished cards for 2, 3, 5, 7 and 0](share.png)

The cards get **91.28%** of the 10,000 MNIST test digits right. A computer did that counting, following the paper rules.

## How it works

1. Draw a digit on a 14 × 16 grid so it touches all four edges. A thin digit such as 1 goes down the middle, full height.
2. Shade every square the line clearly passes through.
3. On each card, count the dots under shaded squares.
4. The highest count wins. If two tie, take the smaller digit.

Each card is one artificial neuron. It has 224 weights, and each weight is a dot or no dot. Every card has 76 dots. Together the ten cards are a one-layer neural network, and the counting is the network running.

## How the cards learned

They start with dots in random places and get about 4% right. Training looks at handwritten digits and moves one dot on one card to the empty square that helps most. After 2,024 moves the cards are finished. The web page replays every one of those moves.

## Check it

You need Python and NumPy. The first run downloads MNIST.

```
python evaluate.py   # 91.28% of 10000 right
python train.py      # learns the cards again and compares them with cards.json
```

| Digit | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 |
|---|---|---|---|---|---|---|---|---|---|---|
| Right | 98.2% | 96.2% | 90.8% | 91.7% | 92.7% | 86.3% | 95.4% | 92.9% | 80.8% | 86.7% |

## Limits

- Nobody has measured the accuracy with real paper and real people.
- By hand it takes patience: roughly 350 covered dots to count per digit.
- I scored several versions on the MNIST test set while building this. This was the fourth scoring, so 91.28% may be slightly flattering. Settings were chosen on 10,000 separate training images, where the cards get 92.1%.
- 8 is the weakest digit, and is most often read as 5.
- A normal one-layer network with decimal weights reaches about 92% on MNIST, and larger networks pass 99%. This project is about how little you need, not the best score.

## Related work

- [MENACE](https://en.wikipedia.org/wiki/Matchbox_Educable_Noughts_and_Crosses_Engine), Donald Michie's matchboxes that learn noughts and crosses.
- [All-optical diffractive networks](https://arxiv.org/abs/1804.08711), 3D-printed layers that read digits with light.

## Licence

MIT. MNIST is by Yann LeCun, Corinna Cortes and Christopher Burges.
