"""
char_model.py - a very small character-level neural language model.

The model reads a fixed number of characters (the "context window") and
predicts the character that comes next. It is a plain feedforward network:

    one-hot input  ->  hidden layer (ReLU)  ->  output scores  ->  softmax

No embeddings, no recurrence, no attention, no pretrained weights.
Everything is in this one file so it can be read from top to bottom.

Commands (run "python char_model.py <command> --help" for the options):

    download    fetch the training text (Alice's Adventures in Wonderland)
    data        show how the text is cleaned, encoded and turned into examples
    train       train one model
    train-all   train the four context-window models (5, 10, 20, 50)
    summary     table comparing every saved model, plus simple baselines
    predict     type an incomplete sentence, see the next-character prediction
    compare     the same, for all four models side by side
    generate    let a model write text one character at a time
    inspect     look at the weights before and after training

The file is organised in the same order as the journey of the data:

    1. Settings
    2. Preparing the text
    3. Turning text into numbers
    4. The neural network
    5. Evaluation and baselines
    6. Training
    7. Saving and loading
    8. Prediction and text generation
    9. Inspecting weights
   10. Command-line interface
"""

import argparse
import csv
import re
import sys
import time
import urllib.request
from datetime import datetime
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F


# =============================================================================
# 1. SETTINGS
# =============================================================================
# These are the defaults. Every one of them can be overridden on the command
# line (for example: python char_model.py train --context 10 --epochs 20),
# so you never need to edit this file to run an experiment.

DEFAULT_CONTEXT_WINDOW = 50      # how many preceding characters the model sees
DEFAULT_HIDDEN_NEURONS = 64      # size of the single hidden layer
DEFAULT_BATCH_SIZE = 64          # examples used for each weight update
DEFAULT_LEARNING_RATE = 0.001    # step size used by the Adam optimiser
DEFAULT_EPOCHS = 10              # complete passes through the training text
DEFAULT_SEED = 1234              # fixed random seed, for repeatable experiments
COMPARISON_CONTEXT_WINDOWS = [5, 10, 20, 50]

VALIDATION_FRACTION = 0.10       # the last 10% of the text is held back
EVALUATION_BATCH_SIZE = 2048     # only affects speed and memory, not results

PROJECT_FOLDER = Path(__file__).resolve().parent
DEFAULT_TEXT_FILE = PROJECT_FOLDER / "data" / "alice.txt"
MODELS_FOLDER = PROJECT_FOLDER / "models"
RESULTS_FOLDER = PROJECT_FOLDER / "results"
EXPERIMENTS_CSV = RESULTS_FOLDER / "experiments.csv"      # one row per training run
EPOCH_HISTORY_CSV = RESULTS_FOLDER / "epoch_history.csv"  # one row per epoch

ALICE_URL = "https://www.gutenberg.org/cache/epub/11/pg11.txt"

DEVICE = torch.device("cpu")     # this project is designed for CPU training

SPACE_MARKER = "·"               # how a space is drawn on screen so you can see it


# =============================================================================
# 2. PREPARING THE TEXT
# =============================================================================

def download_text(url, destination):
    """Download a plain-text book and store it unchanged."""
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    request = urllib.request.Request(url, headers={"User-Agent": "char-model-tutorial"})
    with urllib.request.urlopen(request, timeout=60) as response:
        raw_bytes = response.read()
    destination.write_bytes(raw_bytes)
    print(f"Saved {len(raw_bytes):,} bytes to {destination}")


# Characters the model is allowed to see. Anything else is removed.
ALLOWED_CHARACTERS = set(
    "abcdefghijklmnopqrstuvwxyz"
    "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
    "0123456789"
    " .,;:!?'\"()-"
)

# Typographic characters are replaced with plain keyboard equivalents, so that
# what you type at the prompt looks like what the model was trained on.
REPLACEMENTS = {
    "\u201c": '"', "\u201d": '"',    # curly double quotes  -> "
    "\u2018": "'", "\u2019": "'",    # curly single quotes  -> '
    "\u2014": "--", "\u2013": "-",   # em dash -> --, en dash -> -
}


def clean_text(raw_text):
    """
    Turn a raw Project Gutenberg file into one long clean string.

    Each step is deliberately simple:

      1. Keep only the book itself. Project Gutenberg marks the start and end
         of the book with lines beginning "*** START OF" and "*** END OF".
         Everything outside them is licence text.
      2. Skip the title page and table of contents by starting at the LAST
         occurrence of "CHAPTER I." (the first occurrence is in the contents).
      3. Remove [bracketed notes] such as [Illustration].
      4. Replace curly quotes and long dashes with plain ones.
      5. Delete every character that is not in ALLOWED_CHARACTERS. This removes
         the _underscores_ used for italics and decorative rows of asterisks.
      6. Collapse all runs of whitespace (including line breaks) into a single
         space. The line breaks in the file are only there to wrap the page;
         they carry no meaning, and predicting them would waste the model's
         effort.

    Upper and lower case are kept as they are.
    """
    text = raw_text

    start_marker = text.find("*** START OF")
    if start_marker != -1:
        text = text[text.find("\n", start_marker) + 1:]
    end_marker = text.find("*** END OF")
    if end_marker != -1:
        text = text[:end_marker]

    first_chapter = text.rfind("CHAPTER I.")
    if first_chapter != -1:
        text = text[first_chapter:]

    text = re.sub(r"\[[^\]]*\]", " ", text)

    for original, replacement in REPLACEMENTS.items():
        text = text.replace(original, replacement)

    text = re.sub(r"\s", " ", text)                       # tabs/newlines -> space
    text = "".join(character for character in text if character in ALLOWED_CHARACTERS)
    text = re.sub(r" +", " ", text).strip()
    return text


def load_clean_text(text_files):
    """Read one or more text files, clean each one, and join them together."""
    cleaned_parts = []
    for text_file in text_files:
        text_file = Path(text_file)
        if not text_file.exists():
            sys.exit(
                f"Cannot find the training text: {text_file}\n"
                f"Run this first:  python char_model.py download"
            )
        raw_text = text_file.read_text(encoding="utf-8-sig")
        cleaned_parts.append(clean_text(raw_text))
    return " ".join(cleaned_parts)


def load_and_split(text_files, train_fraction=1.0):
    """
    Load the text and split it into a training section and a validation section.

    The split happens BEFORE any training examples are made, and it is a
    simple cut: the first 90% of each book is for training, the last 10% for
    validation. The model never learns from the validation section, so its
    score there tells us how well it copes with text it has not seen.

    With several books, each book is cut separately and the pieces are joined,
    so the validation section contains the ending of every book rather than
    just the last book in the list.

    train_fraction lets an experiment use only the first part of the
    training section (for example 0.25 = a quarter of it). The validation
    section stays exactly the same, so results remain comparable.

    Returns (all_text, train_text, validation_text). all_text is used only to
    build the vocabulary.
    """
    cleaned_books = [load_clean_text([text_file]) for text_file in text_files]
    train_parts = []
    validation_parts = []
    for book in cleaned_books:
        split_position = int(len(book) * (1.0 - VALIDATION_FRACTION))
        train_parts.append(book[:split_position])
        validation_parts.append(book[split_position:])
    train_text = " ".join(train_parts)
    validation_text = " ".join(validation_parts)
    train_text = train_text[: int(len(train_text) * train_fraction)]
    return " ".join(cleaned_books), train_text, validation_text


# =============================================================================
# 3. TURNING TEXT INTO NUMBERS
# =============================================================================
# A neural network can only do arithmetic, so each character becomes a number,
# and each number becomes a "one-hot" vector.
#
# Suppose the vocabulary were just four characters:   a  b  c  d
# Their numbers (indices) would be:                   0  1  2  3
# One-hot means "a row of zeros with a single 1 at the character's index":
#
#       a -> [1, 0, 0, 0]
#       b -> [0, 1, 0, 0]
#       c -> [0, 0, 1, 0]
#       d -> [0, 0, 0, 1]
#
# Why not feed the index (0, 1, 2, 3) straight in? Because the network would
# then treat 'd' as "three times as much" as 'b', which is meaningless.
# One-hot vectors make every character equally different from every other.
#
# A context window of C characters becomes C one-hot vectors laid end to end:
# one long row of C x V numbers (V = vocabulary size), nearly all zero.

def build_vocabulary(text):
    """List every distinct character and give each one a number."""
    vocabulary = sorted(set(text))
    char_to_index = {character: index for index, character in enumerate(vocabulary)}
    return vocabulary, char_to_index


def encode_text(text, char_to_index):
    """Convert a string into a 1-D tensor of character numbers."""
    return torch.tensor([char_to_index[character] for character in text], dtype=torch.long)


def make_batch(section_ids, start_positions, context_window, vocabulary_size):
    """
    Build one mini-batch of training examples, one-hot encoded.

    The sliding window: an example that starts at position p uses characters
    p .. p+C-1 as the input and character p+C as the target. Sliding p along
    by one gives the next example.

    Only this one batch is one-hot encoded. The whole text stays in memory as
    compact character numbers; expanding all of it to one-hot at once would
    need gigabytes for the larger context windows.

    Shapes (B = batch size, C = context window, V = vocabulary size):
        inputs   B x (C*V)   floats, each row is C one-hot vectors joined up
        targets  B           the index of the correct next character
    """
    offsets = torch.arange(context_window + 1)
    windows = section_ids[start_positions[:, None] + offsets]       # B x (C+1)
    context_ids = windows[:, :context_window]                        # B x C
    targets = windows[:, context_window]                             # B
    one_hot = F.one_hot(context_ids, num_classes=vocabulary_size)    # B x C x V
    inputs = one_hot.float().reshape(len(start_positions), -1)       # B x (C*V)
    return inputs, targets


def number_of_examples(section_ids, context_window):
    """Each example needs C input characters plus 1 target character."""
    return len(section_ids) - context_window


def visible(text):
    """Draw spaces as a visible dot so they can be seen on screen."""
    return text.replace(" ", SPACE_MARKER)


def describe_character(character):
    """A quoted, unambiguous label for a single character."""
    if character == " ":
        return f"'{SPACE_MARKER}' (space)"
    return f"'{character}'"


# =============================================================================
# 4. THE NEURAL NETWORK
# =============================================================================

class CharacterPredictor(nn.Module):
    """
    A feedforward network with one hidden layer.

    Dimensions, using the defaults with Alice (C=50, V=vocabulary size, H=64):

        input          C*V numbers      the one-hot encoded context
        hidden layer   H numbers        each is a weighted sum of all inputs,
                                        plus a bias, passed through ReLU
        output layer   V numbers        one score ("logit") per character

    A layer computes:   output = input x weights + bias

      * A WEIGHT says how strongly one input pushes one neuron up or down.
        Because the input is one-hot, a hidden neuron's weights are really a
        lookup table: "if character k is at position p, add this much".
      * A BIAS is a neuron's starting value before it looks at any input.
      * ReLU replaces negative values with zero. Without it, two layers would
        collapse into a single weighted sum and the hidden layer would add
        nothing.

    The scores that come out are not probabilities yet. Softmax (applied in
    the loss during training, and explicitly during prediction) turns them
    into positive numbers that add up to 1.
    """

    def __init__(self, context_window, vocabulary_size, hidden_neurons):
        super().__init__()
        self.context_window = context_window
        self.vocabulary_size = vocabulary_size
        self.hidden_neurons = hidden_neurons
        input_size = context_window * vocabulary_size
        # nn.Linear creates the weight matrix and bias vector and fills them
        # with small random numbers. That randomness is the starting point.
        self.hidden_layer = nn.Linear(input_size, hidden_neurons)
        self.output_layer = nn.Linear(hidden_neurons, vocabulary_size)

    def forward(self, inputs):
        """Forward propagation: inputs (B x C*V) -> scores (B x V)."""
        hidden_values = torch.relu(self.hidden_layer(inputs))   # B x H
        scores = self.output_layer(hidden_values)               # B x V
        return scores


def count_parameters(model):
    """Total number of trainable numbers (weights and biases) in the model."""
    return sum(parameter.numel() for parameter in model.parameters())


def explain_parameters(model):
    """Print where every trainable parameter comes from."""
    C, V, H = model.context_window, model.vocabulary_size, model.hidden_neurons
    input_size = C * V
    print("Trainable parameters:")
    print(f"  input size            = context {C} x vocabulary {V} = {input_size:,}")
    print(f"  hidden layer weights  = {input_size:,} inputs x {H} neurons = {input_size * H:,}")
    print(f"  hidden layer biases   = {H}")
    print(f"  output layer weights  = {H} neurons x {V} characters = {H * V:,}")
    print(f"  output layer biases   = {V}")
    print(f"  total                 = {count_parameters(model):,}")


# =============================================================================
# 5. EVALUATION AND BASELINES
# =============================================================================

def evaluate(model, section_ids, context_window, vocabulary_size):
    """
    Measure average loss and accuracy over every example in a section.

    No learning happens here: torch.no_grad() tells PyTorch not to record
    the calculations for backpropagation, which makes this faster.

    loss      average cross-entropy (lower is better)
    accuracy  fraction of examples where the highest-scoring character
              was the correct one
    """
    model.eval()
    total_examples = number_of_examples(section_ids, context_window)
    all_positions = torch.arange(total_examples)
    total_loss = 0.0
    total_correct = 0
    with torch.no_grad():
        for batch_start in range(0, total_examples, EVALUATION_BATCH_SIZE):
            start_positions = all_positions[batch_start: batch_start + EVALUATION_BATCH_SIZE]
            inputs, targets = make_batch(section_ids, start_positions, context_window, vocabulary_size)
            scores = model(inputs)
            total_loss += F.cross_entropy(scores, targets, reduction="sum").item()
            total_correct += (scores.argmax(dim=1) == targets).sum().item()
    return total_loss / total_examples, total_correct / total_examples


def baseline_results(train_ids, validation_ids, vocabulary_size):
    """
    Two models with no neural network at all, built purely by counting.
    They give the neural models something to be measured against.

    Frequency model: ignores the context and always predicts using how often
                     each character appears in the training text.
    Bigram model:    looks at ONE preceding character and uses how often each
                     character followed it in the training text.

    One is added to every count so that nothing has probability zero
    (the logarithm of zero is minus infinity).
    """
    targets = validation_ids[1:]
    previous = validation_ids[:-1]

    frequency_counts = torch.bincount(train_ids, minlength=vocabulary_size).float() + 1
    frequency_probabilities = frequency_counts / frequency_counts.sum()
    frequency_loss = -torch.log(frequency_probabilities[targets]).mean().item()
    frequency_accuracy = (targets == frequency_probabilities.argmax()).float().mean().item()

    pair_counts = torch.ones(vocabulary_size, vocabulary_size)
    pair_indices = train_ids[:-1] * vocabulary_size + train_ids[1:]
    pair_counts += torch.bincount(pair_indices, minlength=vocabulary_size ** 2).view(
        vocabulary_size, vocabulary_size).float()
    pair_probabilities = pair_counts / pair_counts.sum(dim=1, keepdim=True)
    bigram_loss = -torch.log(pair_probabilities[previous, targets]).mean().item()
    bigram_accuracy = (pair_probabilities[previous].argmax(dim=1) == targets).float().mean().item()

    return [
        ("character frequency (counting)", vocabulary_size, frequency_loss, frequency_accuracy),
        ("bigram (counting)", vocabulary_size ** 2, bigram_loss, bigram_accuracy),
    ]


# =============================================================================
# 6. TRAINING
# =============================================================================

def train_model(text_files, context_window, hidden_neurons, batch_size, learning_rate,
                epochs, seed, train_fraction=1.0, tag=""):
    """Train one model from random weights, report progress, and save it."""

    # ---- Prepare the data ---------------------------------------------------
    text, train_text, validation_text = load_and_split(text_files, train_fraction)
    vocabulary, char_to_index = build_vocabulary(text)
    vocabulary_size = len(vocabulary)
    train_ids = encode_text(train_text, char_to_index)
    validation_ids = encode_text(validation_text, char_to_index)
    train_examples = number_of_examples(train_ids, context_window)
    validation_examples = number_of_examples(validation_ids, context_window)

    # ---- Create the model with random weights -------------------------------
    # Seeding first means the "random" starting weights, and the order in
    # which examples are shuffled, are the same every time you run this.
    torch.manual_seed(seed)
    model = CharacterPredictor(context_window, vocabulary_size, hidden_neurons).to(DEVICE)

    # The optimiser is the part that changes the weights. Adam keeps a running
    # average of recent gradients for each weight and uses it to choose a
    # sensible step size for that weight.
    optimiser = torch.optim.Adam(model.parameters(), lr=learning_rate)

    model_file = model_path(context_window, hidden_neurons, tag)
    print("=" * 78)
    print(f"Training model: {model_file.name}")
    print("=" * 78)
    print(f"Text: {len(text):,} characters, {vocabulary_size} distinct characters")
    print(f"Training examples: {train_examples:,}   Validation examples: {validation_examples:,}")
    print(f"Context window {context_window}, hidden neurons {hidden_neurons}, batch size {batch_size}, "
          f"learning rate {learning_rate}, epochs {epochs}, seed {seed}, device {DEVICE}")
    explain_parameters(model)
    print()
    print("A model that guessed every character with equal probability would have")
    print(f"loss = ln({vocabulary_size}) = {torch.log(torch.tensor(float(vocabulary_size))).item():.4f} "
          f"and accuracy = 1/{vocabulary_size} = {1 / vocabulary_size:.1%}.")
    print()
    print("epoch   train loss   val loss   train acc   val acc   elapsed")

    history = []

    def record_epoch(epoch, elapsed_seconds, note=""):
        train_loss, train_accuracy = evaluate(model, train_ids, context_window, vocabulary_size)
        validation_loss, validation_accuracy = evaluate(model, validation_ids, context_window, vocabulary_size)
        history.append({
            "epoch": epoch,
            "train_loss": train_loss, "validation_loss": validation_loss,
            "train_accuracy": train_accuracy, "validation_accuracy": validation_accuracy,
            "elapsed_seconds": elapsed_seconds,
        })
        print(f"{epoch:5d}   {train_loss:10.4f}   {validation_loss:8.4f}   {train_accuracy:9.1%}   "
              f"{validation_accuracy:7.1%}   {elapsed_seconds:6.1f}s  {note}")

    # ---- Evaluate BEFORE training (epoch 0 = random weights) ---------------
    record_epoch(0, 0.0, "(before training: random weights)")

    # ---- The training loop --------------------------------------------------
    # "elapsed" counts only the time spent learning, not the time spent on the
    # evaluation passes that produce the table.
    training_seconds = 0.0
    for epoch in range(1, epochs + 1):
        epoch_start_time = time.perf_counter()
        model.train()

        # Visit the training examples in a new random order each epoch.
        shuffled_positions = torch.randperm(train_examples)

        for batch_start in range(0, train_examples, batch_size):
            start_positions = shuffled_positions[batch_start: batch_start + batch_size]
            inputs, targets = make_batch(train_ids, start_positions, context_window, vocabulary_size)

            # 1. Forward propagation: compute a score for every character.
            scores = model(inputs)

            # 2. Loss: cross-entropy applies softmax to the scores, then takes
            #    -log(probability given to the correct character), averaged
            #    over the batch. Confident and right -> near 0.
            #    Confident and wrong -> large.
            loss = F.cross_entropy(scores, targets)

            # 3. Clear the gradients left over from the previous batch.
            optimiser.zero_grad()

            # 4. Backpropagation: work backwards from the loss to find, for
            #    every weight and bias, how much the loss would change if that
            #    number were nudged. Those values are the gradients.
            loss.backward()

            # 5. Optimisation: move every weight a small step in the direction
            #    that reduces the loss.
            optimiser.step()

        training_seconds += time.perf_counter() - epoch_start_time
        record_epoch(epoch, training_seconds)

    # ---- Summarise and save -------------------------------------------------
    first, last = history[0], history[-1]
    best = min(history, key=lambda row: row["validation_loss"])
    print()
    print(f"Validation loss     {first['validation_loss']:.4f} -> {last['validation_loss']:.4f}")
    print(f"Validation accuracy {first['validation_accuracy']:.1%} -> {last['validation_accuracy']:.1%}")
    # A rise of under 1% is just the normal wobble between epochs, so it is not reported.
    if last["validation_loss"] > best["validation_loss"] * 1.01:
        print(f"Note: validation loss was lowest at epoch {best['epoch']} ({best['validation_loss']:.4f}) "
              f"and has risen since.")
        if last["train_loss"] < best["train_loss"]:
            print("      Training loss kept falling over the same epochs: that gap is overfitting.")
        else:
            print("      Training loss did not fall either, so this is unstable training, not overfitting")
            print("      (a learning rate that is too large is the usual cause).")

    configuration = {
        "text_files": [str(path) for path in text_files],
        "context_window": context_window, "hidden_neurons": hidden_neurons,
        "batch_size": batch_size, "learning_rate": learning_rate, "epochs": epochs,
        "seed": seed, "train_fraction": train_fraction, "tag": tag,
        "validation_fraction": VALIDATION_FRACTION, "optimiser": "Adam", "device": str(DEVICE),
    }
    results = {
        "trainable_parameters": count_parameters(model),
        "training_examples": train_examples, "validation_examples": validation_examples,
        "initial_train_loss": first["train_loss"], "initial_validation_loss": first["validation_loss"],
        "initial_validation_accuracy": first["validation_accuracy"],
        "final_train_loss": last["train_loss"], "final_validation_loss": last["validation_loss"],
        "final_train_accuracy": last["train_accuracy"], "final_validation_accuracy": last["validation_accuracy"],
        "best_validation_loss": best["validation_loss"], "best_validation_epoch": best["epoch"],
        "training_seconds": training_seconds,
    }
    save_model(model_file, model, vocabulary, char_to_index, configuration, results, history)
    write_csv_records(model_file, configuration, results, history, vocabulary_size)
    print(f"Saved model to {model_file}  ({model_file.stat().st_size / 1024:.0f} KB)")
    print(f"Results appended to {EXPERIMENTS_CSV.name} and {EPOCH_HISTORY_CSV.name} in {RESULTS_FOLDER}")
    print()
    return model_file


def append_csv_rows(csv_file, rows):
    """Add rows to a CSV file, writing the header line if the file is new."""
    csv_file.parent.mkdir(parents=True, exist_ok=True)
    file_is_new = not csv_file.exists()
    with open(csv_file, "a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        if file_is_new:
            writer.writeheader()
        writer.writerows(rows)


def write_csv_records(model_file, configuration, results, history, vocabulary_size):
    """Record this training run: one summary row, plus one row per epoch."""
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    summary_row = {"timestamp": timestamp, "model_file": model_file.name, "vocabulary_size": vocabulary_size}
    summary_row.update({key: value for key, value in configuration.items() if key != "text_files"})
    summary_row["text_files"] = "; ".join(Path(path).name for path in configuration["text_files"])
    summary_row.update(results)
    summary_row["model_file_bytes"] = model_file.stat().st_size
    append_csv_rows(EXPERIMENTS_CSV, [summary_row])

    epoch_rows = [{"timestamp": timestamp, "model_file": model_file.name, **row} for row in history]
    append_csv_rows(EPOCH_HISTORY_CSV, epoch_rows)


# =============================================================================
# 7. SAVING AND LOADING
# =============================================================================

def model_path(context_window, hidden_neurons, tag=""):
    """
    Each model gets its own file, named after its shape, for example
    models/char_model_context50_hidden64.pt. An optional tag keeps an
    experiment from overwriting the standard model of the same shape.
    """
    name = f"char_model_context{context_window}_hidden{hidden_neurons}"
    if tag:
        name += f"_{tag}"
    return MODELS_FOLDER / f"{name}.pt"


def save_model(model_file, model, vocabulary, char_to_index, configuration, results, history):
    """
    Store everything needed to use the model again without the training text:
    the weights and biases, the model's shape, the vocabulary and its
    character-to-number mapping, the training settings and the results.
    """
    model_file.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "weights_and_biases": model.state_dict(),
        "context_window": model.context_window,
        "hidden_neurons": model.hidden_neurons,
        "vocabulary": vocabulary,
        "char_to_index": char_to_index,
        "configuration": configuration,
        "results": results,
        "history": history,
    }, model_file)


def load_model(model_file):
    """Rebuild a trained model from its file. Returns (model, saved_contents)."""
    model_file = Path(model_file)
    if not model_file.exists():
        return None, None
    saved = torch.load(model_file, map_location=DEVICE, weights_only=True)
    model = CharacterPredictor(saved["context_window"], len(saved["vocabulary"]), saved["hidden_neurons"])
    model.load_state_dict(saved["weights_and_biases"])
    model.eval()
    return model, saved


def load_model_or_exit(model_file):
    model, saved = load_model(model_file)
    if model is None:
        sys.exit(f"No saved model at {model_file}\nTrain it first with:  python char_model.py train --help")
    return model, saved


# =============================================================================
# 8. PREDICTION AND TEXT GENERATION  (inference: using the model, not changing it)
# =============================================================================

def encode_prompt(prompt, context_window, char_to_index):
    """
    Turn typed text into the exact input the model expects.

    The model's input has a fixed size: exactly C character positions.

      * Text LONGER than C: only the last C characters are used. Everything
        earlier is invisible to the model.
      * Text SHORTER than C: the text is placed at the right-hand end and the
        unused positions on the left are left blank (all zeros). A blank
        position contributes nothing to any neuron. The model never saw
        blanks during training, so predictions from very short text are less
        reliable - especially for the large context windows.
      * A character the model never saw in training (for example '@') is also
        left blank, and reported.
    """
    vocabulary_size = len(char_to_index)
    visible_text = prompt[-context_window:]
    blank_positions = context_window - len(visible_text)
    unknown_characters = sorted({c for c in visible_text if c not in char_to_index})

    inputs = torch.zeros(1, context_window, vocabulary_size)
    for offset, character in enumerate(visible_text):
        if character in char_to_index:
            inputs[0, blank_positions + offset, char_to_index[character]] = 1.0
    return inputs.reshape(1, -1), visible_text, blank_positions, unknown_characters


def predict_next(model, saved, prompt, temperature=1.0):
    """
    Run the model once and return a probability for every character.

    Softmax turns scores into probabilities:  p_i = exp(s_i) / sum_j exp(s_j)
    Dividing the scores by a temperature first changes how peaked the result
    is (see generate_text). Temperature 1.0 leaves the model's own
    probabilities unchanged.
    """
    inputs, visible_text, blank_positions, unknown_characters = encode_prompt(
        prompt, saved["context_window"], saved["char_to_index"])
    with torch.no_grad():
        scores = model(inputs)[0]
        probabilities = torch.softmax(scores / temperature, dim=0)
    return probabilities, visible_text, blank_positions, unknown_characters


def top_predictions(probabilities, vocabulary, how_many=5):
    """The most probable characters, as (character, probability) pairs."""
    top = torch.topk(probabilities, how_many)
    return [(vocabulary[index], probability) for probability, index in zip(top.values.tolist(), top.indices.tolist())]


def describe_window(visible_text, blank_positions, unknown_characters):
    """One or two lines describing exactly what the model was shown."""
    lines = [f"[{visible(visible_text)}]  ({len(visible_text)} characters"
             + (f", plus {blank_positions} blank positions before them)" if blank_positions else ")")]
    if unknown_characters:
        shown = " ".join(describe_character(c) for c in unknown_characters)
        lines.append(f"not in the model's vocabulary, treated as blank: {shown}")
    return lines


def show_prediction(model, saved, prompt, model_name):
    """Print the full prediction report for one model."""
    probabilities, visible_text, blank_positions, unknown = predict_next(model, saved, prompt)
    predictions = top_predictions(probabilities, saved["vocabulary"])
    best_character = predictions[0][0]
    window_lines = describe_window(visible_text, blank_positions, unknown)

    print(f"Model:           {model_name}  (context window {saved['context_window']}, "
          f"{saved['hidden_neurons']} hidden neurons)")
    print(f"Model sees:      {window_lines[0]}")
    for extra_line in window_lines[1:]:
        print(f"                 {extra_line}")
    print(f"Prediction:      {describe_character(best_character)}")
    print("Top five:")
    for character, probability in predictions:
        bar = "#" * round(probability * 40)
        print(f"    {describe_character(character):<12} {probability:6.1%}  {bar}")
    print(f"Completed text:  [{visible(prompt + best_character)}]")
    print(f"({SPACE_MARKER} marks a space)")


def show_comparison(loaded_models, prompt):
    """Print the predictions of several models for the same text."""
    print(f"Input: [{visible(prompt)}]  ({len(prompt)} characters, {SPACE_MARKER} marks a space)")
    print()
    for model, saved in loaded_models:
        probabilities, visible_text, blank_positions, unknown = predict_next(model, saved, prompt)
        predictions = top_predictions(probabilities, saved["vocabulary"])
        top_five = "   ".join(f"{visible(character)} {probability:5.1%}" for character, probability in predictions)
        window_lines = describe_window(visible_text, blank_positions, unknown)
        print(f"Context {saved['context_window']:>3}   predicts {describe_character(predictions[0][0])}")
        print(f"   top five:  {top_five}")
        print(f"   sees:      {window_lines[0]}")
        for extra_line in window_lines[1:]:
            print(f"              {extra_line}")
        print()


def generate_text(model, saved, start_text, length, temperature):
    """
    Generate text one character at a time.

    Each step: predict probabilities for the next character, pick one at
    random according to those probabilities, add it to the text, repeat.
    The model's own output becomes part of its next input.

    Temperature controls how adventurous the picking is. The scores are
    divided by the temperature before softmax:

        below 1.0   differences between scores are stretched: likely
                    characters become even more likely. Safer, more
                    repetitive text.
        1.0         use the model's probabilities exactly as they are.
        above 1.0   differences are squashed: unlikely characters get more
                    of a chance. More varied text, more spelling mistakes.
        0           no randomness: always take the single most likely
                    character (the text often gets stuck in a loop).
    """
    vocabulary = saved["vocabulary"]
    text = start_text
    for _ in range(length):
        if temperature <= 0:
            probabilities, _, _, _ = predict_next(model, saved, text)
            next_index = probabilities.argmax().item()
        else:
            probabilities, _, _, _ = predict_next(model, saved, text, temperature)
            next_index = torch.multinomial(probabilities, num_samples=1).item()
        text += vocabulary[next_index]
    return text[len(start_text):]


# =============================================================================
# 9. INSPECTING WEIGHTS
# =============================================================================

def inspect_model(model, saved):
    """
    Compare the weights before training (random) with the weights after.

    The "before" weights are not stored in the file. They are recreated by
    seeding the random number generator with the same seed used in training,
    which produces exactly the same starting values.
    """
    vocabulary = saved["vocabulary"]
    C, V, H = model.context_window, model.vocabulary_size, model.hidden_neurons
    torch.manual_seed(saved["configuration"]["seed"])
    untrained = CharacterPredictor(C, V, H)

    explain_parameters(model)
    print()
    print("Each tensor, before (random start) and after training:")
    print(f"  {'tensor':<22} {'shape':<14} {'':<7} {'mean':>9} {'std dev':>9} {'min':>9} {'max':>9}")
    for (name, before), (_, after) in zip(untrained.named_parameters(), model.named_parameters()):
        shape = "x".join(str(size) for size in after.shape)
        for label, tensor in (("before", before), ("after", after)):
            values = tensor.detach()
            print(f"  {name if label == 'before' else '':<22} {shape if label == 'before' else '':<14} {label:<7} "
                  f"{values.mean().item():9.4f} {values.std().item():9.4f} "
                  f"{values.min().item():9.4f} {values.max().item():9.4f}")
    print("  (PyTorch stores hidden_layer.weight as neurons x inputs, i.e. HxCV.)")

    print()
    print("A close look at eight individual weights (hidden neuron 0, first 8 inputs):")
    print("  before:", "  ".join(f"{v:8.4f}" for v in untrained.hidden_layer.weight[0, :8].tolist()))
    print("  after: ", "  ".join(f"{v:8.4f}" for v in model.hidden_layer.weight[0, :8].tolist()))

    # Which positions in the context window does the model rely on?
    # Average the size of the hidden-layer weights attached to each position.
    print()
    print("How much the model relies on each position in its context window")
    print("(average size of the hidden-layer weights connected to that position;")
    print(" position -1 is the character immediately before the one being predicted):")
    after_by_position = model.hidden_layer.weight.detach().abs().view(H, C, V).mean(dim=(0, 2))
    before_by_position = untrained.hidden_layer.weight.detach().abs().view(H, C, V).mean(dim=(0, 2))
    largest = after_by_position.max().item()
    print(f"  {'position':>8}  {'before':>7}  {'after':>7}")
    for position in range(C):
        bar = "#" * round(40 * after_by_position[position].item() / largest)
        print(f"  {position - C:>8}  {before_by_position[position].item():7.4f}  "
              f"{after_by_position[position].item():7.4f}  {bar}")


# =============================================================================
# 10. COMMAND-LINE INTERFACE
# =============================================================================

def command_download(arguments):
    download_text(arguments.url, arguments.output)


def command_data(arguments):
    """Walk through every data-preparation step, printing real samples."""
    context_window = arguments.context
    raw_characters = sum(len(Path(f).read_text(encoding="utf-8-sig")) for f in arguments.data if Path(f).exists())
    text, train_text, validation_text = load_and_split(arguments.data)
    vocabulary, char_to_index = build_vocabulary(text)
    train_ids = encode_text(train_text, char_to_index)

    print("STEP 1 - Load and clean")
    print(f"  raw file(s): {raw_characters:,} characters   after cleaning: {len(text):,} characters")
    print(f"  the cleaned text begins: {text[:150]!r}")
    print(f"  and ends:                {text[-80:]!r}")
    print()
    print(f"STEP 2 - Vocabulary: {len(vocabulary)} distinct characters, each given a number")
    for row_start in range(0, len(vocabulary), 10):
        print("   " + "  ".join(f"{visible(character)}={index:<2}" for index, character in
                                list(enumerate(vocabulary))[row_start: row_start + 10]))
    print(f"   ({SPACE_MARKER} marks a space)")
    print()
    print("STEP 3 - Split (before any examples are made)")
    print(f"  training section:   {len(train_text):,} characters (the first 90% of each book)")
    print(f"  validation section: {len(validation_text):,} characters (the last 10% of each book)")
    print()
    print(f"STEP 4 - Sliding window of {context_window} characters, followed by 1 target character")
    print(f"  {'input':<{context_window + 2}}  target   input as numbers")
    for position in range(8):
        window = train_text[position: position + context_window]
        target = train_text[position + context_window]
        numbers = train_ids[position: position + context_window].tolist()
        numbers_text = str(numbers) if context_window <= 12 else f"{str(numbers[:6])[:-1]}, ...]"
        print(f"  [{visible(window)}]  {visible(target):^6}   {numbers_text} -> {char_to_index[target]}")
    print(f"  ... {number_of_examples(train_ids, context_window):,} training examples in total")
    print()
    print("STEP 5 - One-hot encoding")
    example_character = train_text[0]
    one_hot = F.one_hot(train_ids[0], num_classes=len(vocabulary)).tolist()
    print(f"  the character {describe_character(example_character)} is number {char_to_index[example_character]}, "
          f"so its one-hot vector is {len(vocabulary)} numbers,")
    print(f"  all 0 except a 1 at index {char_to_index[example_character]}:")
    print("  " + "".join(str(value) for value in one_hot))
    inputs, targets = make_batch(train_ids, torch.arange(DEFAULT_BATCH_SIZE), context_window, len(vocabulary))
    print(f"  a context of {context_window} characters = {context_window} x {len(vocabulary)} = "
          f"{context_window * len(vocabulary):,} input numbers, of which exactly {context_window} are 1")
    print(f"  one batch of {DEFAULT_BATCH_SIZE} examples: inputs {tuple(inputs.shape)}, targets {tuple(targets.shape)}")


def command_train(arguments):
    train_model(arguments.data, arguments.context, arguments.hidden, arguments.batch_size,
                arguments.learning_rate, arguments.epochs, arguments.seed,
                arguments.train_fraction, arguments.tag)


def command_train_all(arguments):
    for context_window in arguments.contexts:
        train_model(arguments.data, context_window, arguments.hidden, arguments.batch_size,
                    arguments.learning_rate, arguments.epochs, arguments.seed,
                    arguments.train_fraction, arguments.tag)
    command_summary(arguments)


def command_summary(arguments):
    """A table of every saved model, with the counting baselines for reference."""
    model_files = sorted(MODELS_FOLDER.glob("*.pt"))
    if not model_files:
        sys.exit("No saved models yet. Train some with:  python char_model.py train-all")
    rows = []
    for model_file in model_files:
        _, saved = load_model(model_file)
        rows.append((saved["context_window"], saved["hidden_neurons"], model_file, saved))
    rows.sort(key=lambda row: (row[0], row[1], row[2].name))

    print(f"{'model file':<42} {'context':>7} {'hidden':>6} {'parameters':>10} {'train time':>10} "
          f"{'train loss':>10} {'val loss':>8} {'val acc':>7} {'file size':>9}")
    for context_window, hidden_neurons, model_file, saved in rows:
        results = saved["results"]
        print(f"{model_file.name:<42} {context_window:>7} {hidden_neurons:>6} "
              f"{results['trainable_parameters']:>10,} {results['training_seconds']:>9.1f}s "
              f"{results['final_train_loss']:>10.4f} {results['final_validation_loss']:>8.4f} "
              f"{results['final_validation_accuracy']:>7.1%} {model_file.stat().st_size / 1024:>6.0f} KB")

    if all(Path(f).exists() for f in arguments.data):
        text, train_text, validation_text = load_and_split(arguments.data)
        vocabulary, char_to_index = build_vocabulary(text)
        print()
        print(f"Baselines on the same validation text ({', '.join(Path(f).name for f in arguments.data)}):")
        for name, table_entries, loss, accuracy in baseline_results(
                encode_text(train_text, char_to_index), encode_text(validation_text, char_to_index), len(vocabulary)):
            print(f"{name:<42} {'':>7} {'':>6} {table_entries:>10,} {'':>10} {'':>10} {loss:>8.4f} {accuracy:>7.1%}")
        print(f"{'uniform guessing':<42} {'':>7} {'':>6} {0:>10} {'':>10} {'':>10} "
              f"{torch.log(torch.tensor(float(len(vocabulary)))).item():>8.4f} {1 / len(vocabulary):>7.1%}")


def ask(prompt_label):
    """Read a line from the keyboard. Returns None when the user wants to stop."""
    try:
        line = input(prompt_label)
    except (EOFError, KeyboardInterrupt):
        print()
        return None
    return line if line != "" else None


def command_predict(arguments):
    model_file = Path(arguments.model) if arguments.model else model_path(arguments.context, arguments.hidden, arguments.tag)
    model, saved = load_model_or_exit(model_file)
    if arguments.sentence is not None:
        show_prediction(model, saved, arguments.sentence, model_file.name)
        return
    print(f"Loaded {model_file.name}. Type an incomplete sentence and press Enter.")
    print("Press Enter on an empty line to quit.")
    while (sentence := ask("\nText> ")) is not None:
        show_prediction(model, saved, sentence, model_file.name)


def command_compare(arguments):
    loaded_models = []
    for context_window in arguments.contexts:
        model_file = model_path(context_window, arguments.hidden, arguments.tag)
        model, saved = load_model(model_file)
        if model is None:
            print(f"(skipping context {context_window}: {model_file.name} has not been trained yet)")
        else:
            loaded_models.append((model, saved))
    if not loaded_models:
        sys.exit("No models to compare. Train them with:  python char_model.py train-all")
    if arguments.sentence is not None:
        show_comparison(loaded_models, arguments.sentence)
        return
    print("Type an incomplete sentence and press Enter. Press Enter on an empty line to quit.")
    while (sentence := ask("\nText> ")) is not None:
        show_comparison(loaded_models, sentence)


def command_generate(arguments):
    model_file = Path(arguments.model) if arguments.model else model_path(arguments.context, arguments.hidden, arguments.tag)
    model, saved = load_model_or_exit(model_file)
    if arguments.sample_seed is not None:
        torch.manual_seed(arguments.sample_seed)

    def run(start_text):
        generated = generate_text(model, saved, start_text, arguments.length, arguments.temperature)
        print(f"\n{model_file.name}, temperature {arguments.temperature}, {arguments.length} characters:")
        print(f"{start_text}>>>{generated}")
        print("(Text after >>> was produced one character at a time from statistical patterns in the")
        print(" training text. The model has no understanding of words, grammar or meaning.)")

    if arguments.start is not None:
        run(arguments.start)
        return
    print(f"Loaded {model_file.name}. Type some starting text and press Enter.")
    print("Press Enter on an empty line to quit.")
    while (start_text := ask("\nStart> ")) is not None:
        run(start_text)


def command_inspect(arguments):
    model_file = Path(arguments.model) if arguments.model else model_path(arguments.context, arguments.hidden, arguments.tag)
    model, saved = load_model_or_exit(model_file)
    print(f"Inspecting {model_file.name}\n")
    inspect_model(model, saved)


def build_argument_parser():
    parser = argparse.ArgumentParser(
        description="A very small character-level neural language model, for learning.")
    commands = parser.add_subparsers(dest="command", required=True)

    def add_data_option(sub):
        sub.add_argument("--data", nargs="+", default=[str(DEFAULT_TEXT_FILE)], metavar="FILE",
                         help="training text file(s); several files are cleaned and joined (default: data/alice.txt)")

    def add_training_options(sub):
        add_data_option(sub)
        sub.add_argument("--hidden", type=int, default=DEFAULT_HIDDEN_NEURONS, help="hidden neurons (default 64)")
        sub.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE, help="batch size (default 64)")
        sub.add_argument("--learning-rate", type=float, default=DEFAULT_LEARNING_RATE, help="learning rate (default 0.001)")
        sub.add_argument("--epochs", type=int, default=DEFAULT_EPOCHS, help="training epochs (default 10)")
        sub.add_argument("--seed", type=int, default=DEFAULT_SEED, help="random seed (default 1234)")
        sub.add_argument("--train-fraction", type=float, default=1.0,
                         help="use only this fraction of the training section, e.g. 0.25 (default 1.0)")
        sub.add_argument("--tag", default="", help="extra word added to the model filename, so an experiment "
                                                   "does not overwrite the standard model")

    def add_model_choice(sub):
        sub.add_argument("--context", type=int, default=DEFAULT_CONTEXT_WINDOW, help="context window of the model to use (default 50)")
        sub.add_argument("--hidden", type=int, default=DEFAULT_HIDDEN_NEURONS, help="hidden neurons of the model to use (default 64)")
        sub.add_argument("--tag", default="", help="tag of the model to use, if it was trained with one")
        sub.add_argument("--model", default=None, metavar="FILE", help="or give the path of a saved model file directly")

    sub = commands.add_parser("download", help="download the training text")
    sub.add_argument("--url", default=ALICE_URL)
    sub.add_argument("--output", default=str(DEFAULT_TEXT_FILE))
    sub.set_defaults(function=command_download)

    sub = commands.add_parser("data", help="show how the text becomes training examples")
    add_data_option(sub)
    sub.add_argument("--context", type=int, default=5, help="context window used for the sample examples (default 5)")
    sub.set_defaults(function=command_data)

    sub = commands.add_parser("train", help="train one model")
    sub.add_argument("--context", type=int, default=DEFAULT_CONTEXT_WINDOW, help="context window (default 50)")
    add_training_options(sub)
    sub.set_defaults(function=command_train)

    sub = commands.add_parser("train-all", help="train one model per context window, then show the summary")
    sub.add_argument("--contexts", type=int, nargs="+", default=COMPARISON_CONTEXT_WINDOWS,
                     help="context windows to train (default 5 10 20 50)")
    add_training_options(sub)
    sub.set_defaults(function=command_train_all)

    sub = commands.add_parser("summary", help="comparison table of all saved models")
    add_data_option(sub)
    sub.set_defaults(function=command_summary)

    sub = commands.add_parser("predict", help="interactive next-character prediction with one model")
    add_model_choice(sub)
    sub.add_argument("--sentence", default=None, help="predict for this text once, instead of prompting")
    sub.set_defaults(function=command_predict)

    sub = commands.add_parser("compare", help="interactive prediction with several models side by side")
    sub.add_argument("--contexts", type=int, nargs="+", default=COMPARISON_CONTEXT_WINDOWS,
                     help="context windows to compare (default 5 10 20 50)")
    sub.add_argument("--hidden", type=int, default=DEFAULT_HIDDEN_NEURONS)
    sub.add_argument("--tag", default="")
    sub.add_argument("--sentence", default=None, help="compare for this text once, instead of prompting")
    sub.set_defaults(function=command_compare)

    sub = commands.add_parser("generate", help="generate text one character at a time")
    add_model_choice(sub)
    sub.add_argument("--start", default=None, help="starting text (if omitted, you are prompted for it)")
    sub.add_argument("--length", type=int, default=100, help="characters to generate (default 100)")
    sub.add_argument("--temperature", type=float, default=0.8, help="sampling temperature (default 0.8)")
    sub.add_argument("--sample-seed", type=int, default=None, help="fix the random choices, to repeat a result")
    sub.set_defaults(function=command_generate)

    sub = commands.add_parser("inspect", help="look at a model's weights before and after training")
    add_model_choice(sub)
    sub.set_defaults(function=command_inspect)

    return parser


def main():
    # If output is sent to a file on Windows, never crash on an unusual character.
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="replace")
    arguments = build_argument_parser().parse_args()
    arguments.function(arguments)


if __name__ == "__main__":
    main()
