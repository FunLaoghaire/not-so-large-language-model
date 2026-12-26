# Roger's Not-So-Large Language Model

**Try it in your browser: <https://funlaoghaire.github.io/not-so-large-language-model/>**

A tiny neural network that predicts the next character.

This project trains a very small neural network on one novel
(*Alice's Adventures in Wonderland*) to do one thing: look at the last few
characters of a piece of text and guess the character that comes next.
A second set of models, trained on six novels, is what runs on the web page
(see [section 6](#6-results-of-the-four-model-comparison)).

It exists to be understood, not to be good. Everything is in one Python file,
[char_model.py](char_model.py), written to be read from top to bottom.

All numbers quoted in this README are real results from running the program
on a Dell XPS 13 laptop (Intel i7-10510U, no graphics card) with the default settings. Your timings will vary a little;
losses and accuracies should match closely because the random seed is fixed.

## Contents

1. [Installation](#1-installation)
2. [Quick start](#2-quick-start)
3. [The commands](#3-the-commands)
4. [How the model works](#4-how-the-model-works)
5. [The context window](#5-the-context-window)
6. [Results of the four-model comparison](#6-results-of-the-four-model-comparison)
7. [Learning experiments](#7-learning-experiments)
8. [How this relates to a modern LLM](#8-how-this-relates-to-a-modern-llm)
9. [What has and has not been verified](#9-what-has-and-has-not-been-verified)

## Project layout

```
char_model.py          the whole program
requirements.txt       the one dependency (PyTorch)
README.md              this file
data/alice.txt         the training text, exactly as downloaded
models/                one .pt file per trained model
results/experiments.csv     one row per training run
results/epoch_history.csv   one row per epoch of every run
docs/                  the web page (see below)
```

### The web page

`docs/` holds a static page that runs the trained models in the browser, with
no server. It is separate from the main program and not needed to learn from it.

```
docs/index.html          the page
docs/model.js            the network's forward pass, in plain JavaScript
docs/export_weights.py   copies trained models into a form the page can read
docs/models/             the exported weights
```

To put different models on the page, then preview it locally:

```powershell
python docs/export_weights.py --hidden 256 --tag sixbooks
cd docs
python -m http.server 8000        # then open http://localhost:8000
```

---

## 1. Installation

### Python

1. Go to <https://www.python.org/downloads/windows/> and download the current
   64-bit Windows installer.
2. Run it. On the first screen, tick **"Add python.exe to PATH"**, then click
   **Install Now**.
3. Open a new PowerShell window (Start menu, type `powershell`) and check:

   ```powershell
   python --version
   ```

### PyTorch (CPU version)

```powershell
cd path\to\not-so-large-language-model
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
```

The `--index-url` part asks for the CPU-only build, which is a much smaller
download than the default build with graphics-card support. Check it worked:

```powershell
python -c "import torch; print(torch.__version__)"
```

The results in this README were produced with Python 3.13.7 and PyTorch 2.14.0.

### The training text

```powershell
python char_model.py download
```

This fetches the plain-text edition of *Alice's Adventures in Wonderland* from
Project Gutenberg (<https://www.gutenberg.org/ebooks/11>) and saves it,
unchanged, as `data/alice.txt`. A copy is already included in this repository. You can
also save the "Plain Text UTF-8" file from that page by hand.

The file is never modified. Cleaning happens in memory each time the program
runs, so you can always compare the raw file with what the model sees.

---

## 2. Quick start

Run these from the project folder:

```powershell
python char_model.py data                 # see how text becomes training examples
python char_model.py train-all            # train the 4 models (about 4 minutes)
python char_model.py compare              # type a sentence, compare all 4 models
python char_model.py generate --start "Once upon a time"
```

Trained models are included in `models/`, so `compare`,
`predict`, `generate` and `inspect` work immediately.

---

## 3. The commands

Every command accepts `--help`, for example `python char_model.py train --help`.

### `data` - look at the training data

```powershell
python char_model.py data
python char_model.py data --context 10
```

Prints each preparation step with real samples: the cleaned text, the
vocabulary with its numbering, the training/validation split, the first eight
sliding-window examples, and a one-hot vector.

### `train` - train one model

```powershell
python char_model.py train                                # all defaults
python char_model.py train --context 10
python char_model.py train --context 20 --hidden 128 --epochs 20 --learning-rate 0.0005
```

| Option | Default | Meaning |
|---|---|---|
| `--context` | 50 | characters the model sees |
| `--hidden` | 64 | neurons in the hidden layer |
| `--batch-size` | 64 | examples per weight update |
| `--learning-rate` | 0.001 | Adam step size |
| `--epochs` | 10 | passes through the training text |
| `--seed` | 1234 | random seed |
| `--train-fraction` | 1.0 | use only part of the training text |
| `--data` | `data/alice.txt` | one or more text files |
| `--tag` | (none) | extra word in the saved filename |

The model is saved as `models/char_model_context{C}_hidden{H}.pt`. Training a
model of the same context and hidden size again **overwrites** that file. To
keep an experiment separate, give it a tag:
`--tag lr01` saves `char_model_context50_hidden64_lr01.pt`.

During training you see one line per epoch. Epoch 0 is the model before any
training, with its random starting weights:

```
epoch   train loss   val loss   train acc   val acc   elapsed
    0       4.1528     4.1519        0.6%      0.6%      0.0s  (before training: random weights)
    1       1.9956     2.0195       43.9%     43.4%      4.2s
    ...
   10       1.5387     1.6684       55.0%     52.4%     36.7s
```

"Elapsed" counts time spent learning. The evaluation passes that produce each
line are not included.

### `train-all` - train the four comparison models

```powershell
python char_model.py train-all
python char_model.py train-all --epochs 4 --tag 4epochs
```

Trains context windows 5, 10, 20 and 50 one after another with otherwise
identical settings, then prints the summary table.

### `summary` - the comparison table

```powershell
python char_model.py summary
```

Lists every model in `models/` with its parameters, training time, losses,
validation accuracy and file size, followed by the counting baselines.

### `predict` - sentence completion with one model

```powershell
python char_model.py predict                       # the context-50 model
python char_model.py predict --context 5
python char_model.py predict --model models\char_model_context5_hidden64.pt
python char_model.py predict --sentence "The cat sat on the ma"
```

Without `--sentence` it prompts you repeatedly; press Enter on an empty line to
quit. For each entry it shows which model is in use, the exact text inside the
context window, the five most probable next characters with probabilities, and
your text with the top character appended. Spaces are drawn as `·`.

### `compare` - all four models side by side

```powershell
python char_model.py compare
python char_model.py compare --sentence "The Queen of Hear"
```

### `generate` - let a model write

```powershell
python char_model.py generate --start "Once upon a time" --length 100 --temperature 0.8
python char_model.py generate --context 5 --start "Alice said" --length 300 --temperature 0.5
```

Add `--sample-seed 1` to get the same "random" text every time. Leave out
`--start` to be prompted.

### `inspect` - look inside a model

```powershell
python char_model.py inspect --context 10
```

Shows every weight tensor's shape and statistics before training and after,
eight individual weights before and after, and a chart of how strongly the
model relies on each position in its context window.

### Loading a saved model in your own code

```python
import char_model

model, saved = char_model.load_model("models/char_model_context50_hidden64.pt")
probabilities, visible_text, blanks, unknown = char_model.predict_next(model, saved, "The Queen of Hear")
print(char_model.top_predictions(probabilities, saved["vocabulary"]))
print(saved["configuration"])     # training settings
print(saved["results"])           # final losses, accuracy, timings
```

Each `.pt` file holds the weights and biases, the context window, the hidden
size, the vocabulary, the character-to-number mapping, the training settings,
the results, and the per-epoch history. A model does not need the training
text to make predictions.

---

## 4. How the model works

### 4.1 Preparing the text

`clean_text()` does six things, each documented in the code:

1. Keeps only what lies between Project Gutenberg's `*** START OF` and
   `*** END OF` lines. The rest is licence text.
2. Skips the title page and contents by starting at the last occurrence of
   `CHAPTER I.`.
3. Removes `[bracketed notes]`.
4. Replaces curly quotes with `"` and `'`, and the long dash with `--`.
5. Deletes any character that is not a letter, a digit, a space or one of
   `. , ; : ! ? ' " ( ) -`. This removes the underscores Gutenberg uses for
   italics.
6. Collapses line breaks and repeated spaces into one space. The line breaks
   only wrap the page; they mean nothing.

Capital letters are kept. The result is one string of **141,757 characters**.

### 4.2 Characters become numbers

The text contains **64 distinct characters**. They are sorted and numbered:
space is 0, `!` is 1, ... `A` is 12, ... `a` is 38, ... `z` is 63. This list is
the model's **vocabulary**.

### 4.3 Training and validation split

Before any examples are made, the text is cut in two:

- the first 90% (127,581 characters) is the **training** section;
- the last 10% (14,176 characters) is the **validation** section.

With several books, each book is cut 90/10 separately and the pieces are
joined, so the validation section contains the ending of every book.

The model only ever learns from the training section. The validation section
is text it has never seen, so its score there shows whether it has learned
patterns of English or merely memorised the training text.

### 4.4 Sliding window

A training example is a run of C characters (the input) and the one character
that follows (the target). Sliding along by one character gives the next
example. These are the real first examples for C = 5:

| Input | Target |
|---|---|
| `CHAPT` | `E` |
| `HAPTE` | `R` |
| `APTER` | space |
| `PTER·` | `I` |
| `TER·I` | `.` |

The training section yields about 127,500 examples.

### 4.5 One-hot encoding

The network needs each character as a row of numbers. One-hot means a row of
zeros with a single 1 at the character's index. With a four-character
vocabulary `a b c d`:

```
a -> 1 0 0 0
b -> 0 1 0 0
c -> 0 0 1 0
d -> 0 0 0 1
```

Feeding the index itself (0, 1, 2, 3) would tell the network that `d` is three
times `b`, which is nonsense. One-hot makes every character equally different
from every other.

Here V = 64, so each character is 64 numbers. A context of 50 characters is
50 × 64 = **3,200 numbers**, of which exactly 50 are 1.

One-hot data is bulky. All 127,531 examples at context 50 would be
127,531 × 3,200 numbers × 4 bytes = about 1.6 GB. So the text stays in memory
as plain character numbers (about 1 MB), and `make_batch()` one-hot encodes
only the 64 examples needed for the current step.

### 4.6 The network

```
input (C×V numbers) --> hidden layer (64 neurons, ReLU) --> output (V scores) --> softmax --> V probabilities
```

For the default model:

| Stage | Size | What it is |
|---|---|---|
| Input | 3,200 | 50 one-hot characters laid end to end |
| Hidden layer | 64 | 64 neurons |
| Output | 64 | one score per character in the vocabulary |

**A neuron** multiplies each of its inputs by a **weight**, adds the results,
adds its **bias**, and outputs the total. A weight says how strongly one input
pushes that neuron up or down. The bias is the neuron's starting value before
it looks at anything.

Because the input is one-hot, most inputs are 0 and contribute nothing. A
hidden neuron therefore just adds up 50 of its weights, one per position,
chosen by which character is there. Its weights act as a table: "if character
k is at position p, add this much".

**ReLU** turns any negative total into 0 and leaves positive totals alone.
Without it, the two layers would be mathematically equivalent to a single
layer, and the hidden layer would be pointless.

**The output layer** has 64 neurons, one per character. Each combines the 64
hidden values into a score. A higher score means "more likely next".

**Softmax** turns scores into probabilities:

```
probability of character i  =  exp(score_i) / (sum of exp(score_j) over all characters j)
```

`exp` makes every value positive, and dividing by the sum makes them add up
to 1.

### 4.7 Counting the parameters

Every weight and every bias is a trainable parameter. For context C,
vocabulary V and H hidden neurons:

```
hidden weights  (C × V) × H
hidden biases   H
output weights  H × V
output biases   V
```

For the default model: 3,200 × 64 + 64 + 64 × 64 + 64 = 204,800 + 64 + 4,096 + 64
= **209,024**. The `train` and `inspect` commands print this breakdown.

### 4.8 Loss: measuring how wrong the model is

For one example, the **cross-entropy loss** is

```
loss = -ln(probability the model gave to the correct character)
```

| Probability given to the right answer | Loss |
|---|---|
| 1.00 | 0.00 |
| 0.50 | 0.69 |
| 0.10 | 2.30 |
| 0.01 | 4.61 |

Being confidently wrong is punished heavily. The reported loss is the average
over many examples.

A model that knows nothing gives each of 64 characters probability 1/64, for a
loss of ln(64) = **4.159**. The untrained models score 4.14 to 4.17, as
expected. `exp(loss)` is a useful way to read the number: a loss of 1.67 means
the model is, on average, as uncertain as if choosing evenly among
exp(1.67) = 5.3 characters, down from 64.

**Accuracy** is simpler: the fraction of examples where the top-scoring
character was the right one.

### 4.9 Backpropagation: finding out which way to adjust each weight

The loss is the result of a chain of simple calculations: multiply, add, ReLU,
softmax, logarithm. For each of those steps the rule for "how does the output
change when the input changes a little" is known. Backpropagation applies
these rules one after another, starting at the loss and working backwards to
the input (the chain rule from calculus).

The result is a **gradient** for every parameter: a number that says how much
the loss would rise if that parameter were increased slightly. A positive
gradient means "increasing this weight makes things worse".

In the code this is the single line `loss.backward()`. PyTorch recorded every
calculation made during the forward pass and replays it in reverse.

### 4.10 Optimisation: adjusting the weights

The simplest rule is

```
new weight = old weight - learning rate × gradient
```

Each weight takes a small step in the direction that lowers the loss. The
learning rate sets the step size.

This project uses **Adam**, a refinement of that rule. For each weight, Adam
keeps a running average of its recent gradients and of their sizes. It uses
them to smooth out noisy steps and to give each weight its own effective step
size. It is less sensitive to the choice of learning rate than the plain rule.

### 4.11 The training loop

The loop in `train_model()` is five lines, repeated:

```python
scores = model(inputs)                    # 1. forward propagation
loss = F.cross_entropy(scores, targets)   # 2. how wrong were we?
optimiser.zero_grad()                     # 3. clear old gradients
loss.backward()                           # 4. backpropagation
optimiser.step()                          # 5. adjust the weights
```

- A **mini-batch** is 64 examples processed together. The gradient is averaged
  over them. This is far faster than one example at a time, and the slight
  noise from using a small sample helps rather than hurts.
- An **epoch** is one pass through all training examples, in a freshly shuffled
  order. With 127,531 examples and batches of 64, one epoch is 1,993 weight
  updates.

### 4.12 Training versus inference

| | Training | Inference |
|---|---|---|
| Purpose | change the weights | use the weights |
| Needs the right answer | yes | no |
| Steps | forward, loss, backward, update | forward only |
| Commands | `train`, `train-all` | `predict`, `compare`, `generate` |

During inference the weights are frozen. Typing a sentence into `predict` does
not teach the model anything.

### 4.13 Overfitting

A model can lower its training loss in two ways: by learning general patterns
of English, or by memorising quirks of the particular training text. Only the
first helps on new text.

Overfitting is visible when **training loss keeps falling while validation
loss stops falling or rises**. The context-50 model shows it clearly:

| Epoch | Train loss | Validation loss |
|---|---|---|
| 1 | 1.978 | 2.129 |
| 4 | 1.512 | **1.973** (best) |
| 7 | 1.273 | 2.020 |
| 10 | 1.121 | 2.145 |

After epoch 4, further training made the model better at the text it had seen
and worse at text it had not. The program prints a note when this happens.

### 4.14 Temperature

When generating text, the scores are divided by the temperature before softmax.

| Temperature | Effect | Real output from the context-5 model after "Once upon a time" |
|---|---|---|
| 0 | always the top character | ` so the said the said the said the said the said...` |
| 0.8 | mildly random | ` the way of ghore Alice had halking an in she soon af his the all speacund the Mock Turtle,` |
| 1.5 | very random | ` lie wayce Doncl, Alice boutes." "You'ry sore so?" Alice. PNow Bilup, out whe neto the tylfoyed` |

A temperature below 1 stretches the gaps between scores, so likely characters
become even more likely. A temperature above 1 shrinks the gaps, so unlikely
characters get more of a chance. At 0 there is no randomness, and the text
falls into a loop.

The generated text has the look of English because the model has learned which
letter sequences are common. It has no notion of words, grammar or meaning.

---

## 5. The context window

The context window C is how many preceding characters the model can see. It
is the only thing that differs between the four comparison models.

| Effect of a larger window | Explanation |
|---|---|
| **More information** | With 5 characters the model sees about one word. With 50 it sees about ten words. |
| **More parameters** | The hidden layer has C × V × H weights, so they grow in direct proportion to C. Each extra character of context costs 64 × 64 = 4,096 weights. |
| **More memory** | The saved model grows from 102 KB to 822 KB. A batch of inputs grows from 64 × 320 to 64 × 3,200 numbers. All of this is tiny for a 16 GB laptop. |
| **Longer training** | 37 s for context 5 against 80 s for context 50, for 10 epochs. |
| **Accuracy** | Not automatically better. Here it got worse. See below. |
| **Relationships between characters** | The model can only relate characters that are inside the window together. But this architecture learns a separate set of weights for every position, which limits what it gains from a wide window. |

### Why a larger window was not better here

Three reasons, all visible in the results.

1. **More weights, same amount of data.** The context-50 model has 209,024
   parameters and only 127,531 training examples: more adjustable numbers than
   examples. It has ample capacity to memorise, and it does.
2. **Distant characters carry little signal, and plenty of noise.** Knowing
   the character 40 places back barely helps predict the next one. But the
   model still has 4,096 weights attached to that position, and they fit
   coincidences in the training text.
3. **Nothing is shared between positions.** To this model, "the" at positions
   3-5 and "the" at positions 30-32 are unrelated inputs with unrelated
   weights. It has to learn the same fact separately at every position, and
   there is not enough text to do so.

`python char_model.py inspect --context 10` shows point 2 directly. After
training, the weights attached to the nearest character are about three times
larger than those attached to the furthest:

```
position   before    after
     -10   0.0197   0.1378  ##############
      -5   0.0198   0.1991  ####################
      -1   0.0197   0.3982  ########################################
```

Points 2 and 3 are the problems that embeddings, recurrent networks and
attention were invented to solve.

### Text shorter or longer than the window

The input layer has a fixed size, so the model always needs exactly C
characters.

- **Longer text:** only the last C characters are used. Anything earlier is
  invisible to that model. The display shows the exact text used.
- **Shorter text:** the text is placed at the right-hand end and the unused
  positions on the left are left blank (all zeros, no character). A blank
  position adds nothing to any neuron.
- **Unknown characters** (for example `@`, which never appears in the book):
  also left blank, and reported on screen.

The model never saw blank positions during training, so this is a
compromise. I measured its cost on the validation text by blanking out all
but the most recent characters:

| Model | Full window | Only last 20 visible | Only last 10 | Only last 5 |
|---|---|---|---|---|
| Context 20 | 49.5% | 49.5% | 48.5% | 43.9% |
| Context 50 | 43.1% | 43.1% | 42.8% | 40.4% |

Accuracy holds up well. Hiding 30 of the context-50 model's 50 characters cost
it nothing, which is more evidence that it gets very little from distant
characters. Filling the unused positions with spaces instead of blanks gave
similar figures (within about 3 percentage points, slightly better at the
shortest lengths). I kept blanks because they do not invent text you did not
type.

---

## 6. Results of the four-model comparison

Defaults: 64 hidden neurons, batch size 64, learning rate 0.001, 10 epochs,
seed 1234, CPU.

| Context | Parameters | Training time | Final train loss | Final validation loss | Validation accuracy | File size |
|---|---|---|---|---|---|---|
| 5 | 24,704 | 36.7 s | 1.5387 | **1.6684** | **52.4%** | 102 KB |
| 10 | 45,184 | 51.0 s | 1.4693 | 1.6947 | 52.0% | 182 KB |
| 20 | 86,144 | 56.8 s | 1.3849 | 1.8033 | 49.5% | 342 KB |
| 50 | 209,024 | 79.5 s | 1.1206 | 2.1448 | 43.1% | 822 KB |

Baselines on the same validation text, built by counting with no neural
network:

| Baseline | Validation loss | Validation accuracy |
|---|---|---|
| Uniform guessing | 4.1589 | 1.6% |
| Character frequency (always guesses space) | 3.0865 | 18.2% |
| Bigram (uses one preceding character) | 2.3744 | 31.8% |

What this shows:

- Every neural model beats the bigram baseline, so they have all learned more
  than "which character follows which".
- Training loss falls steadily as the window grows. Validation loss rises.
  The larger models fit the training text better and generalise worse. This is
  overfitting, and it is the main lesson of the comparison.
- The smallest model is the best on unseen text, with one-eighth of the
  parameters of the largest.

One small caveat on "same evaluation": a model with context C cannot predict
the first C characters of a section, so the context-50 model is scored on
14,126 validation examples and the context-5 model on 14,171. The difference
is 0.3% and does not affect the conclusions.

### An honest note on "The cat sat on the ma"

None of the models completes this as `mat`:

```
Context   5   predicts 'd'    d 25.1%   r 20.8%   n 15.5%   s 12.5%   k  3.8%
Context  10   predicts 'r'    r 41.8%   n 13.3%   d 11.2%   k  5.9%   t  5.2%
Context  20   predicts 'd'    d 30.3%   r 18.2%   m 11.9%   k  9.1%   n  8.4%
Context  50   predicts 'r'    r 45.2%   s 14.5%   d  9.5%   g  7.6%   c  5.5%
```

The model has read one book. In *Alice*, "ma" is most often followed by `d`
(mad, made) or `r` (March Hare, marked). It does not know what a cat or a mat
is.

Being confident is not the same as being right, even on the book's own text.
All four models complete "...sitting by her sister on the ban" with `d`, at
60% to 85%. The book says "bank". Words that recur often do better: the
context-5 model completes "The Queen of Hear" with `t` at 65%.

### More text: six books

The same four context windows, trained on six novels instead of one: *Alice*,
*Through the Looking-Glass*, *The Wonderful Wizard of Oz*, *Peter Pan*, *The
Wind in the Willows* and *The Secret Garden*. That is 1.51 million characters,
10.7 times as much, with a vocabulary of 73 characters. Each size was trained
with 64 and with 256 hidden neurons. Other settings are the defaults.

```powershell
python char_model.py train-all --hidden 256 --tag sixbooks --data data\alice.txt data\looking_glass.txt data\wizard_of_oz.txt data\peter_pan.txt data\wind_in_the_willows.txt data\secret_garden.txt
```

| Context | Neurons | Parameters | Train loss | Validation loss | Validation accuracy | File size |
|---|---|---|---|---|---|---|
| 5 | 64 | 28,169 | 1.5820 | 1.6131 | 53.2% | 116 KB |
| 10 | 64 | 51,529 | 1.5574 | 1.6038 | 53.6% | 207 KB |
| 20 | 64 | 98,249 | 1.5469 | 1.6245 | 53.1% | 389 KB |
| 50 | 64 | 238,409 | 1.5269 | 1.6853 | 51.5% | 937 KB |
| 5 | 256 | 112,457 | 1.3607 | 1.4370 | 57.8% | 445 KB |
| 10 | 256 | 205,897 | 1.2954 | 1.4422 | **58.4%** | 810 KB |
| 20 | 256 | 392,777 | 1.2530 | 1.5156 | 56.7% | 1,540 KB |
| 50 | 256 | 953,417 | 1.1500 | 1.7829 | 52.5% | 3,730 KB |

Baselines on this validation text: uniform guessing 1.4%, character frequency
18.6%, bigram 30.0%.

The validation text here is the last 10% of each of the six books, so these
accuracies are not directly comparable with the *Alice*-only table above.
The gap between training and validation loss is comparable, and it is the
clearer measure of overfitting.

What changed:

- **Overfitting shrank.** For context 10 with 64 neurons, the gap between
  training and validation loss fell from 0.23 to 0.05. For context 50 it fell
  from 1.02 to 0.16.
- **More neurons now pay off.** With 256 neurons instead of 64, accuracy rises
  by 4 to 5 points at context 5, 10 and 20.
- **The wide window improved most and still loses.** Context 50 with 64
  neurons went from the worst by nine points to the worst by two.
- **The largest model overfits again.** Context 50 with 256 neurons has
  953,417 parameters, close to one per training character. Its validation loss
  was lowest after epoch 2 (1.614) and rose every epoch after that, to 1.783.
  More text postponed the problem; it did not remove the cause, which is that
  this architecture learns every position separately.
- **"...on the ban"** is now completed as `k` by all four 256-neuron models,
  at 81% to 92%.
- **"The cat sat on the ma"** is still not completed as `mat`. `t` reaches the
  top five for two of the four models (11% and 16%).

Training took far longer: 9 to 40 minutes per model, against 37 to 80 seconds.
The two sets of four were trained at the same time on one processor, so these
timings overstate what a single run would take.

---

## 7. Learning experiments

Use `--tag` so an experiment does not overwrite a standard model. Afterwards,
`python char_model.py summary` lists everything side by side, and
`results/epoch_history.csv` opens in Excel if you want to chart the losses.

**1. Untrained against trained.**
```powershell
python char_model.py train --context 5 --epochs 0 --tag untrained
python char_model.py predict --context 5 --tag untrained --sentence "The Queen of Hear"
python char_model.py predict --context 5 --sentence "The Queen of Hear"
python char_model.py generate --context 5 --tag untrained --start "Alice "
```
*Teaches:* the architecture knows nothing by itself. The untrained model gives
every character roughly 1/64 and generates gibberish. All the knowledge is in
the weights, and training put it there.

**2. Change the context window.**
```powershell
python char_model.py train --context 1
python char_model.py train --context 3
python char_model.py summary
```
*Teaches:* how much each extra character of context is worth. Compare context
1 with the bigram baseline: both see one character. Find where more context
stops helping.

*What happened:* context 1 scored 31.7%, matching the bigram baseline (31.8%).
Context 3 scored 50.7% and context 5 scored 52.4%. Nearly all the benefit
comes from the first three characters.

**3. Change the number of hidden neurons.**
```powershell
python char_model.py train --context 10 --hidden 16
python char_model.py train --context 10 --hidden 256
```
*Teaches:* capacity. Too few neurons and the model cannot represent the
patterns (both losses stay high: underfitting). Many neurons and training loss
drops further, but watch whether validation loss follows.

*What happened:* 16 neurons: 45.6%, with training loss stuck at 1.86. 64
neurons: 52.0%. 256 neurons: 56.1%, but its validation loss was lowest at
epoch 7 and rose afterwards while training loss fell to 1.02.

**4. Change the learning rate.**
```powershell
python char_model.py train --context 10 --learning-rate 0.0001 --tag lr0001
python char_model.py train --context 10 --learning-rate 0.01 --tag lr01
python char_model.py train --context 10 --learning-rate 0.1 --tag lr1
```
*Teaches:* step size. Too small and learning is slow, so 10 epochs is not
enough. Too large and the steps overshoot, so the loss jumps about or gets
stuck at a poor value.

*What happened:* 0.0001 reached 43.1% and was still improving at epoch 10.
0.001 (the default) reached 52.0%. 0.01 reached 52.5% but its validation loss
was best at epoch 4. 0.1 never settled: its loss wandered around 2.6 and it
finished at 31.4%, no better than a model that sees one character.

**5. Change the number of epochs.**
```powershell
python char_model.py train --context 5 --epochs 30 --tag 30epochs
```
*Teaches:* diminishing returns. Watch the per-epoch lines: improvements shrink,
and at some point validation loss stops improving while training loss carries
on.

*What happened:* validation accuracy was 52.4% at epoch 10, 53.8% at epoch 20
and 54.3% at epoch 30. Validation loss was lowest at epoch 25 (1.618) and had
begun to rise by epoch 30, while training loss was still falling.

**6. More training data.** Download *Through the Looking-Glass* and train on
both books:
```powershell
python char_model.py download --url https://www.gutenberg.org/cache/epub/12/pg12.txt --output data\looking_glass.txt
python char_model.py train --context 50 --data data\alice.txt data\looking_glass.txt --tag twobooks
```
And the reverse, less data:
```powershell
python char_model.py train --context 50 --train-fraction 0.25 --tag quarter
```
*Teaches:* data is the cure for overfitting. The gap between training and
validation loss should narrow with two books and widen with a quarter of one.
Note that with two books the validation section is the last 10% of the
combined text, so compare the train/validation *gap* rather than the raw
validation numbers. `--train-fraction` keeps the validation text unchanged, so
those numbers compare directly.

*What happened:* these two commands were not run. The six-book results in
section 6 answer the same question on a larger scale.

**7. Familiar and unfamiliar words.**
```powershell
python char_model.py compare
```
Then try `the White Rabb`, `said the Mock Turt`, `Off with her hea` against
`the computer progr`, `my telephone numb`, `zebra crossi`.
*Teaches:* the model knows the statistics of its training text and nothing
else. It is confident about words from the book, and vague or wrong about
words it never saw.

*What happened* (the four *Alice*-only models; top prediction and its
probability):

| Text | Correct | Context 5 | Context 10 | Context 20 | Context 50 |
|---|---|---|---|---|---|
| the White Rabb | i | i 97% | i 92% | i 89% | i 63% |
| said the Mock Turt | l | l 92% | l 96% | l 96% | l 99% |
| Off with her hea | d | r 45% (wrong) | d 60% | d 77% | d 86% |
| the computer progr | a | e 45% (wrong) | e 25% (wrong) | i 37% (wrong) | i 25% (wrong) |
| my telephone numb | e | l 23% (wrong) | e 45% | e 49% | e 28% |
| zebra crossi | n | n 31% | n 67% | n 75% | d 30% (wrong) |

"Off with her hea" shows context helping: five characters show only `r hea`,
which looks like "hear"; ten show "with her". "zebra crossi" shows it hurting:
the context-50 model's answer changed with unrelated text placed 20 to 50
characters earlier, a sign that its distant weights have fitted noise.

**8. Generated text from different models.**
```powershell
python char_model.py generate --context 5  --start "Alice said" --length 300 --sample-seed 1
python char_model.py generate --context 50 --start "Alice said" --length 300 --sample-seed 1
```
*Teaches:* validation loss predicts the quality you can see. In my run the
context-5 model produced mostly real short words; the context-50 model
produced more invented ones.

**9. Overfitting on purpose.**
```powershell
python char_model.py train --context 50 --hidden 256 --epochs 20 --train-fraction 0.25 --tag overfit
```
*Teaches:* what memorisation looks like. A large model on a small amount of
text should drive training accuracy very high while validation accuracy falls.
Then generate from it: it may reproduce fragments of the book.

*What happened:* this command was not run. The context-50 results in section 6
show the same effect less dramatically.

**10. Temperature.**
```powershell
python char_model.py generate --context 5 --start "Once upon a time" --temperature 0
python char_model.py generate --context 5 --start "Once upon a time" --temperature 0.5
python char_model.py generate --context 5 --start "Once upon a time" --temperature 1.0
python char_model.py generate --context 5 --start "Once upon a time" --temperature 2.0
```
*Teaches:* the model outputs a probability distribution, not an answer. How
you pick from it is a separate decision, and it changes the character of the
text from repetitive to chaotic.

Experiments 1 to 5, 7, 8 and 10 were run as written. Experiments 6 and 9 were
not; for those, the "Teaches" text is what theory predicts.

---

## 8. How this relates to a modern LLM

**The same:**

- The task. An LLM is trained to predict the next piece of text from the
  preceding text, and generates by predicting, sampling, appending, repeating.
- Probabilities over a vocabulary, produced by softmax.
- Cross-entropy loss, backpropagation, and an optimiser from the Adam family.
- A context window, a temperature setting, training and validation data, and
  the risk of overfitting.

**Different:**

| | This model | A modern LLM |
|---|---|---|
| Unit of text | one character (64 of them) | a token, roughly a word fragment (tens of thousands or more) |
| Input encoding | one-hot | **embeddings**: each token is a learned list of numbers, so similar tokens get similar representations |
| Use of position | a separate set of weights per position | **attention**: the same weights are reused everywhere, and the model learns which earlier tokens matter for each prediction |
| Depth | 1 hidden layer | dozens of layers or more |
| Parameters | 24 thousand to 209 thousand | billions |
| Training text | 1 book, 0.14 MB | a large part of the written internet and more |
| Context | 5 to 50 characters | many thousands of tokens |

The weaknesses you can measure here are the reasons those differences exist.
This model wastes its wide context because it shares nothing between
positions; attention fixes that. It treats `A` and `a` as unrelated; embeddings
fix that. The suggested next steps follow that order: word or sub-word
tokens, then embeddings, then attention, then a transformer.

---

## 9. What has and has not been verified

**Run and checked (Windows 11, Python 3.13.7, PyTorch 2.14.0 CPU):**

- `download`: fetched *Alice* from Project Gutenberg (174,311 bytes).
- `data`: output inspected. The cleaned text starts at "CHAPTER I. Down the
  Rabbit-Hole" and ends at "THE END", with no licence text.
- `train-all`: all four models trained with the default settings. Every figure
  in section 6 is copied from that run.
- Untrained loss matched the theoretical ln(64) = 4.159 (measured 4.14 to
  4.17).
- `summary`, including both baselines.
- `predict` in both one-shot and interactive mode, including text shorter than
  the window, longer than the window, and containing an unknown character.
- `compare`, `generate` (temperatures 0, 0.8 and 1.5) and `inspect`.
- `--tag`, `--train-fraction`, `--epochs` and `--model`, in a short test run
  which I then deleted.
- Experiment 1 (`--epochs 0`): the untrained model gave every character about
  1.8% and stayed at loss 4.15. Also deleted afterwards.
- The padding measurements in section 5.
- Experiments 2, 3, 4, 5 and 7 in section 7.
- Training on six books at two hidden sizes (the second table in section 6).
- The web page: its JavaScript gives the same top-five probabilities as
  PyTorch, to four decimal places, for every model on the page across four
  test inputs. Typing, clicking a letter, generating text and the results
  table were checked in Chrome on a desktop-width window.

**Not verified:**

- The installation instructions for Python and PyTorch. Both were already
  installed, so I did not run a fresh install.
- Experiments 6 and 9 in section 7 were not run as written.
- The web page at phone width.
- The six-book models were each trained once. Differences of a point or less
  between them may not survive a different random seed.
- Exact reproducibility on another machine or PyTorch version. A fixed seed
  gives repeatable results on one setup; small differences elsewhere are
  normal.
- There are no automated tests.

**Known limitations:**

- Spaces are drawn as `·`. If you redirect output to a file or pipe it through
  another program, that character may display incorrectly. In a normal
  PowerShell window it is fine.
- Typed text is used as-is. The training text uses straight quotes, so curly
  quotes pasted from a word processor count as unknown characters.
- Three of the five extra books keep a few hundred characters of title page or
  contents list, because their headings do not match the "CHAPTER I." rule.
- The default 10 epochs is past the best point for the context-20 and
  context-50 models. The saved model is the one after the final epoch, not the
  best one. That is deliberate, so that overfitting stays visible.
