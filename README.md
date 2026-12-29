# clip-from-scratch

A picture encoder and a sentence encoder trained from scratch to agree with each other, the way CLIP is, on a world
small enough to say exactly what the model learned and what it did not: pictures of coloured shapes and the
sentences that describe them.

Trained the usual way, the model names a single shape perfectly, and names combinations of colour and shape that it
never once saw together 81.8% of the time, where chance is 3.3%. But it cannot tell "a red circle left of a blue
square" from "a blue circle left of a red square": it prefers the true sentence 49.9% of the time, a coin toss, and
does no better on "left of" against "right of". Nothing was broken. The sentence encoder had learned to ignore word
order, because nothing in its training ever asked for it. Shown each sentence's rearrangements as wrong answers
during training, the same model tells them apart 100% of the time.

## Results

![Six example pictures with their sentences; naming a single shape for seen and unseen combinations; preferring the
true sentence to its rearrangements; and finding a picture's sentence among 1,125](docs/overview.png)

Pictures are 32 by 32 pixels and hold one shape ("a red circle") or two ("a red circle left of a blue square").
There are 6 colours and 5 shapes; 6 of the 30 combinations are never drawn during training, in any picture. Every
model has 0.39 million parameters and trains for 4,000 steps.

| | Trained the usual way | Also shown the swapped sentences | Batches of 32, not 256 | Similarities not sharpened |
|---|---|---|---|---|
| Names one shape, combination seen in training | 100% | 100% | 100% | 43.1% |
| Names one shape, combination never seen | 81.8% | 84.7% | 84.3% | 13.0% |
| ... its colour | 100% | 100% | 100% | 100% |
| ... its shape | 81.8% | 84.7% | 84.3% | 13.0% |
| Prefers the true sentence to the colours swapped | 49.9% | **100%** | 51.3% | 50.0% |
| Prefers it to the relation reversed | 49.7% | **100%** | 47.4% | 49.0% |
| Finds a two-shape picture's sentence first, of 1,125 | 24.7% | **64.8%** | 24.1% | 3.5% |
| ... in the first five | 91.9% | 100% | 89.9% | 15.6% |

Naming is a choice among 30 sentences, one for each combination. The swapped sentences use exactly the words of
the true one. Scores are over 1,200 and 600 one-shape pictures and 2,000 two-shape pictures, none seen in training.

- **It puts together what it never saw together.** No picture of a red square was ever drawn, yet shown one the
  model picks "a red square" over the 29 other sentences about four times in five. It learned red from red
  circles and square from blue squares. When it is wrong, it has the colour right every time and the shape wrong:
  it falls back on a shape it has seen in that colour.
- **It reads a sentence as a bag of words.** For a picture of two shapes, the true sentence and the one with the
  colours exchanged score the same to four decimal places. The transformer that reads the sentence has positions
  and could use them, as a test checks; after training it does not.
- **The cause is in the training, not the model.** A picture has to be matched to its own sentence against the
  other sentences in the batch. Those are about other shapes in other colours, so knowing which words are there is
  enough to win, and that is all that gets learned. This is the failure reported for full-size models of this kind
  by Yuksekgonul et al. (2023).
- **Asking for it fixes it.** Adding each two-shape sentence's two rearrangements to the wrong answers makes
  position and order matter. The model then prefers the true sentence every time, for combinations it never saw
  as well, and finds the exact sentence first 64.8% of the time in place of 24.7%.
- **24.7% is one in four.** The model trained the usual way narrows 1,125 sentences down to the four that use the
  right words (colours either way round, relation either way round) and has no way to choose among them. Its
  right sentence is in the first five 91.9% of the time.
- **Fewer wrong answers per step made no difference here.** Batches of 32 do as well as batches of 256. With 24
  possible one-shape sentences, a batch of 256 holds many pictures with the same sentence, each a wrong answer that
  is in fact right.
- **Without sharpening it barely learns.** Similarities are cosines, between -1 and 1. Compared as they are, the
  right pair can never stand far above the rest, and the model learns the colours and little else. The others
  divide by a temperature that starts at 0.07 and is learned; it ends near 0.04.

Each model took between one and four minutes to train on a laptop's GPU.

## How it works

1. **The world** ([`clip/data.py`](clip/data.py)). Five shapes in six colours on a dark background with a little
   noise, one or two to a picture, at random places and sizes. A two-shape picture's sentence says where the first
   shape mentioned lies relative to the second, and either shape may be mentioned first. Pictures are drawn as
   training goes, so none is seen twice.
2. **Two encoders** ([`clip/model.py`](clip/model.py)). Pictures go through four convolutional layers; the last
   4 by 4 grid is kept, not averaged, so that where things are survives. Sentences go through a two-layer
   transformer with a learned vector for each position and are read off at a start token. Both end as 64 numbers
   scaled to length 1.
3. **Training** is the contrastive objective of CLIP (Radford et al., 2021). In a batch of 256 pictures and their
   sentences, the similarity of every picture to every sentence is computed; each picture must pick its own
   sentence and each sentence its own picture.
4. **Hard negatives** ([`train.py`](train.py)). For the second model, every two-shape sentence in the batch also
   contributes the same sentence with its colours exchanged and with its relation reversed. No picture matches
   them; they are only there to be refused.
5. **The tests of what was learned** ([`evaluate.py`](evaluate.py)) are choices between sentences, scored on the
   CPU: 30 candidates for a one-shape picture, and the true sentence against each rearrangement for a two-shape
   one.

## Limits

- **A toy world.** Thirty combinations, 17 words, sentences of one fixed form. It shows the mechanism cleanly; it
  says nothing about how large the effect is in a model trained on photographs and captions.
- **The fix is specific.** The rearrangements shown in training are the same two kinds that are tested. Whether a
  model taught these would handle a kind of rearrangement it was not taught was not tested.
- **One run of each model, and runs differ.** Training on this laptop's GPU does not repeat exactly. A second
  run of the usual training, kept in `results/repeat_of_main.json`, named unseen combinations 75.7% of the time
  where the first managed 81.8%. Its other scores moved by a point or two, and its coin toss on rearranged
  sentences stayed a coin toss: 48.8% and 51.3%.
- **Many pictures in a batch share a sentence,** which puts a floor under the training loss and is not corrected
  for.
- **No comparison with a classifier.** A network trained to name the 24 seen combinations could not answer with an
  unseen one at all, so the comparison would be trivial; it is stated here, not run.

## Run it

Python 3.9 or later. Nothing to download.

```bash
pip install -r requirements.txt
python3 -m unittest discover -s tests -t .
python3 train.py --run main        # or hard-negatives, small-batch, temperature-1; a few minutes each
python3 evaluate.py                # every trained model
python3 scripts/plot.py
```

## Tests

20 tests. The world: the shapes; colour where the shape is; held-out combinations never drawn in training while
every colour and shape is; two shapes that differ and do not touch; sentences that say where things are; swapped
sentences using the same words; tokens. The model: embeddings of length 1; padding changing nothing; word order
and position reaching the encoders; the loss before training and for a perfect match; extra wrong sentences only
adding to the loss; the temperature learned, held or capped; learning to name single shapes; saving. Scoring: the
test sets; an untrained model at chance; identical sentences counted once; the runs.

## Where the numbers come from

Every number in this README comes from running the code in this repository.

## License

MIT, see [LICENSE](LICENSE). The method is from Radford et al., "Learning Transferable Visual Models From Natural
Language Supervision" (2021); the bag-of-words failure and the fix by hard negatives from Yuksekgonul et al., "When
and why vision-language models behave like bags-of-words, and what to do about it?" (2023).
