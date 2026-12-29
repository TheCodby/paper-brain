# paper-brain

**An AI in 0 bytes.** It's a neural network made of paper cards. You lay a handwritten digit on each card, count the dots it covers, and the highest count is the answer.

**[Watch it learn and try your own digit](https://thecodby.github.io/paper-brain/)**

![Paper cards covered in red dots](share-0.png)

| Set | Right on the MNIST test | Dots to count by hand | Print it |
|---|---|---|---|
| 10 cards | 91.28% | about 350 | [PDF](https://thecodby.github.io/paper-brain/paper-cards.pdf) |
| 20 cards | 92.72% | about 710 | [PDF](https://thecodby.github.io/paper-brain/paper-cards-20.pdf) |
| 30 cards | 94.12% | about 1,070 | [PDF](https://thecodby.github.io/paper-brain/paper-cards-30.pdf) |
| 50 cards | 94.42% | about 1,790 | [PDF](https://thecodby.github.io/paper-brain/paper-cards-50.pdf) |

A computer did the counting for these scores, following the paper rules.

## What "0 bytes" means

Running it takes no file, no program and no computer. The dots still hold information: typed into a file at one bit per square, ten cards would take 280 bytes and 50 would take 1,400.

## How it works

1. Draw a digit on a 14 × 16 grid so it touches all four edges. A thin digit such as 1 goes down the middle, full height.
2. Shade every square the line clearly passes through.
3. On each card, count the dots under shaded squares.
4. The digit on the card with the highest count wins. If two tie, take the smaller digit.

Each card is one artificial neuron. It has 224 weights, and each weight is a dot or no dot. Every card has 76 dots. In the bigger sets each digit has several cards, which start out on different styles of writing it, and only its best card counts.

## How the cards learned

They start with dots in random places. Training looks at handwritten digits and moves one dot on one card to an empty square where it helps. The 50-card set is finished after 5,718 moves. The web page replays every move, in order.

## Check it

You need Python and NumPy. The first run downloads MNIST.

```
python evaluate.py        # scores all four sets
python train.py           # learns the ten cards again and compares them with cards.json
python train_more.py 50   # the same for 20, 30 or 50 cards
```

## Limits

- Nobody has measured the accuracy with real paper and real people.
- I scored several ten-card and earlier versions on the MNIST test set while building this. The published ten cards were the fourth scoring, so 91.28% may be slightly flattering. The 20, 30 and 50-card sets were each scored once, after they were final.
- Settings were chosen on 10,000 separate training images. The web page shows the score on those, which is a little higher: 92.1%, 93.0%, 94.3% and 95.3%.
- 8 is the weakest digit in every set.
- Larger networks pass 99% on MNIST. This project is about how little you need, not the best score.

## Related work

- [MENACE](https://en.wikipedia.org/wiki/Matchbox_Educable_Noughts_and_Crosses_Engine), Donald Michie's matchboxes that learn noughts and crosses.
- [All-optical diffractive networks](https://arxiv.org/abs/1804.08711), 3D-printed layers that read digits with light.
- [A 154-byte MNIST classifier](https://x.com/MilesCranmer/status/2137236204248764563) by Miles Cranmer.

## Licence

MIT. MNIST is by Yann LeCun, Corinna Cortes and Christopher Burges.
