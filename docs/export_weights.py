"""
export_weights.py - copy trained models into a form the web page can read.

The web page (index.html) runs the model in the visitor's browser, so it needs
the weights as plain numbers rather than a PyTorch file. For each model this
writes one binary file of 32-bit floats, plus one models.json describing them.

Usage (from the project folder):

    python docs/export_weights.py --hidden 256 --tag sixbooks

Layout of each .bin file, all little-endian float32, in this order:

    hidden weights   (C*V) x H   one row of H numbers per input position/character
    hidden biases    H
    output weights   V x H       one row of H numbers per output character
    output biases    V

PyTorch stores the hidden weights as H x (C*V). They are turned on their side
here so that "the weights for character k at position p" are H numbers stored
next to each other, which is what the browser needs to look up.
"""

import argparse
import json
import sys
from array import array
from pathlib import Path

WEB_FOLDER = Path(__file__).resolve().parent
sys.path.insert(0, str(WEB_FOLDER.parent))

import char_model  # noqa: E402  (the import needs the path line above)


def export_model(model_file, output_folder):
    model, saved = char_model.load_model(model_file)
    if model is None:
        print(f"skipping {model_file.name}: not trained yet")
        return None

    numbers = array("f")
    numbers.extend(model.hidden_layer.weight.detach().t().flatten().tolist())
    numbers.extend(model.hidden_layer.bias.detach().tolist())
    numbers.extend(model.output_layer.weight.detach().flatten().tolist())
    numbers.extend(model.output_layer.bias.detach().tolist())
    if sys.byteorder != "little":
        numbers.byteswap()

    weights_file = output_folder / f"context{saved['context_window']}.bin"
    weights_file.write_bytes(numbers.tobytes())
    print(f"{model_file.name} -> {weights_file.name}  ({weights_file.stat().st_size / 1024:.0f} KB)")

    results = saved["results"]
    return {
        "file": weights_file.name,
        "context_window": saved["context_window"],
        "hidden_neurons": saved["hidden_neurons"],
        "vocabulary": "".join(saved["vocabulary"]),
        "parameters": results["trainable_parameters"],
        "validation_accuracy": results["final_validation_accuracy"],
        "validation_loss": results["final_validation_loss"],
        "training_characters": results["training_examples"] + saved["context_window"],
        "books": [Path(path).stem for path in saved["configuration"]["text_files"]],
    }


def main():
    parser = argparse.ArgumentParser(description="Export trained models for the web page.")
    parser.add_argument("--contexts", type=int, nargs="+", default=char_model.COMPARISON_CONTEXT_WINDOWS)
    parser.add_argument("--hidden", type=int, default=char_model.DEFAULT_HIDDEN_NEURONS)
    parser.add_argument("--tag", default="")
    arguments = parser.parse_args()

    output_folder = WEB_FOLDER / "models"
    output_folder.mkdir(exist_ok=True)
    for old_file in output_folder.glob("*.bin"):
        old_file.unlink()

    entries = []
    for context_window in arguments.contexts:
        entry = export_model(char_model.model_path(context_window, arguments.hidden, arguments.tag), output_folder)
        if entry:
            entries.append(entry)
    (output_folder / "models.json").write_text(json.dumps(entries, indent=2), encoding="utf-8")
    print(f"Wrote models.json describing {len(entries)} model(s)")

    # The results table at the bottom of the page: every saved model with this
    # tag, whatever its size, whether or not its weights are on the page.
    suffix = f"_{arguments.tag}.pt" if arguments.tag else ".pt"
    table = []
    for model_file in sorted(char_model.MODELS_FOLDER.glob(f"char_model_context*_hidden*{suffix}")):
        if not arguments.tag and model_file.stem.count("_") != 3:
            continue                      # untagged export: skip tagged experiment files
        _, saved = char_model.load_model(model_file)
        results = saved["results"]
        table.append({
            "context_window": saved["context_window"],
            "hidden_neurons": saved["hidden_neurons"],
            "parameters": results["trainable_parameters"],
            "train_loss": results["final_train_loss"],
            "validation_loss": results["final_validation_loss"],
            "validation_accuracy": results["final_validation_accuracy"],
        })
    table.sort(key=lambda row: (row["hidden_neurons"], row["context_window"]))
    (output_folder / "results.json").write_text(json.dumps(table, indent=2), encoding="utf-8")
    print(f"Wrote results.json with {len(table)} row(s)")


if __name__ == "__main__":
    main()
