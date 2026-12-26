// model.js - the neural network, in plain JavaScript.
//
// This is the same calculation as CharacterPredictor.forward() and
// encode_prompt() in char_model.py. Nothing is sent to a server: the weights
// are downloaded once and every prediction is worked out in the browser.

"use strict";

// The training text used plain quotes and dashes. Phones and word processors
// like to insert curly ones, so they are swapped back before predicting.
function normaliseText(text) {
  return text
    .replace(/[\u201c\u201d]/g, '"')
    .replace(/[\u2018\u2019]/g, "'")
    .replace(/\u2014/g, "--")
    .replace(/\u2013/g, "-")
    .replace(/\s+/g, " ");
}

// Turn a downloaded .bin file into the four blocks of numbers the model needs.
// The order matches export_weights.py.
function buildModel(entry, arrayBuffer) {
  const C = entry.context_window;
  const H = entry.hidden_neurons;
  const vocabulary = Array.from(entry.vocabulary);
  const V = vocabulary.length;
  const numbers = new Float32Array(arrayBuffer);
  const expected = C * V * H + H + V * H + V;
  if (numbers.length !== expected) {
    throw new Error(`${entry.file}: expected ${expected} numbers, found ${numbers.length}`);
  }
  let offset = 0;
  const take = (count) => numbers.subarray(offset, (offset += count));
  const charToIndex = new Map(vocabulary.map((character, index) => [character, index]));
  return {
    entry, C, H, V, vocabulary, charToIndex,
    hiddenWeights: take(C * V * H),   // (C*V) rows of H
    hiddenBiases: take(H),
    outputWeights: take(V * H),       // V rows of H
    outputBiases: take(V),
  };
}

// One forward pass. Returns a probability for every character.
function predict(model, text, temperature = 1) {
  const { C, H, V } = model;
  const visibleText = text.slice(-C);              // only the last C characters are seen
  const blankPositions = C - visibleText.length;   // unused positions stay all-zero
  const unknownCharacters = [];

  // Hidden layer. The input is one-hot, so "multiply the input by the weights"
  // reduces to: for each position, add the row of weights belonging to the
  // character that is there.
  const hidden = Float32Array.from(model.hiddenBiases);
  for (let i = 0; i < visibleText.length; i++) {
    const characterIndex = model.charToIndex.get(visibleText[i]);
    if (characterIndex === undefined) {
      if (!unknownCharacters.includes(visibleText[i])) unknownCharacters.push(visibleText[i]);
      continue;                                    // unknown character: treated as blank
    }
    const row = ((blankPositions + i) * V + characterIndex) * H;
    for (let j = 0; j < H; j++) hidden[j] += model.hiddenWeights[row + j];
  }
  for (let j = 0; j < H; j++) if (hidden[j] < 0) hidden[j] = 0;   // ReLU

  // Output layer: one score per character.
  const scores = new Float64Array(V);
  for (let k = 0; k < V; k++) {
    let total = model.outputBiases[k];
    const row = k * H;
    for (let j = 0; j < H; j++) total += hidden[j] * model.outputWeights[row + j];
    scores[k] = total / temperature;
  }

  // Softmax: scores -> probabilities that add up to 1.
  let largest = -Infinity;
  for (let k = 0; k < V; k++) if (scores[k] > largest) largest = scores[k];
  let sum = 0;
  const probabilities = new Float64Array(V);
  for (let k = 0; k < V; k++) sum += (probabilities[k] = Math.exp(scores[k] - largest));
  for (let k = 0; k < V; k++) probabilities[k] /= sum;

  return { probabilities, visibleText, blankPositions, unknownCharacters };
}

// The most probable characters, most likely first.
function topPredictions(model, probabilities, howMany = 5) {
  return Array.from(probabilities, (probability, index) => ({ character: model.vocabulary[index], probability }))
    .sort((a, b) => b.probability - a.probability)
    .slice(0, howMany);
}

// Pick the next character. Temperature 0 always takes the most likely one;
// otherwise a character is drawn at random according to the probabilities.
function sampleNextCharacter(model, text, temperature) {
  if (temperature <= 0) {
    return topPredictions(model, predict(model, text).probabilities, 1)[0].character;
  }
  const { probabilities } = predict(model, text, temperature);
  let remaining = Math.random();
  for (let k = 0; k < probabilities.length; k++) {
    remaining -= probabilities[k];
    if (remaining <= 0) return model.vocabulary[k];
  }
  return model.vocabulary[probabilities.length - 1];
}

if (typeof module !== "undefined") {
  module.exports = { normaliseText, buildModel, predict, topPredictions, sampleNextCharacter };
}
