import os
import random
import pickle
import numpy as np
from collections import defaultdict
from music21 import converter, note, chord, stream

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, 'data')
OUT_DIR = os.path.join(BASE_DIR, 'output')
MODEL_PATH = os.path.join(OUT_DIR, 'music_model.pkl')
NOTES_PATH = os.path.join(OUT_DIR, 'notes.pkl')
MIDI_PATH = os.path.join(OUT_DIR, 'generated_music.mid')

os.makedirs(DATA_DIR, exist_ok=True)
os.makedirs(OUT_DIR, exist_ok=True)


def load_midi_files(data_dir):
    files = []
    for root, _, filenames in os.walk(data_dir):
        for name in filenames:
            if name.endswith('.mid') or name.endswith('.midi'):
                files.append(os.path.join(root, name))
    return files


def extract_notes(files):
    notes = []
    durations = []
    for path in files:
        try:
            midi = converter.parse(path)
        except Exception:
            continue
        parts = midi.parts.stream() if midi.parts else [midi]
        for p in parts:
            for element in p.recurse():
                if isinstance(element, note.Note):
                    notes.append(str(element.pitch))
                    durations.append(float(element.duration.quarterLength))
                elif isinstance(element, chord.Chord):
                    notes.append('.'.join(str(n) for n in element.normalOrder))
                    durations.append(float(element.duration.quarterLength))
    return notes, durations


def train_markov_model(notes, sequence_length=8):
    unique_notes = sorted(set(notes))
    note_to_int = {note: i for i, note in enumerate(unique_notes)}
    int_to_note = {i: note for note, i in note_to_int.items()}
    transitions = defaultdict(list)
    for i in range(len(notes) - sequence_length):
        state = tuple(notes[i:i + sequence_length])
        next_note = notes[i + sequence_length]
        transitions[state].append(next_note)
    model = {'transitions': transitions, 'sequence_length': sequence_length, 'note_to_int': note_to_int, 'int_to_note': int_to_note}
    return model, unique_notes


def train_model():
    files = load_midi_files(DATA_DIR)
    if not files:
        print('No MIDI files found in data/.')
        print('Please place .mid or .midi files in the data/ folder and rerun.')
        return None
    notes, _ = extract_notes(files)
    if len(notes) < 32:
        print('Not enough notes found in the provided MIDI files.')
        return None
    model, unique_notes = train_markov_model(notes)
    with open(MODEL_PATH, 'wb') as f:
        pickle.dump(model, f)
    with open(NOTES_PATH, 'wb') as f:
        pickle.dump(unique_notes, f)
    return model, unique_notes


def generate_music(seed, length=120):
    with open(MODEL_PATH, 'rb') as f:
        model = pickle.load(f)
    with open(NOTES_PATH, 'rb') as f:
        unique_notes = pickle.load(f)
    transitions = model['transitions']
    sequence_length = model['sequence_length']
    generated = []
    current_state = tuple(seed[-sequence_length:])
    for _ in range(length):
        next_candidates = transitions.get(current_state, unique_notes)
        if isinstance(next_candidates, list) and next_candidates:
            next_note = random.choice(next_candidates)
        else:
            next_note = random.choice(unique_notes)
        generated.append(next_note)
        current_state = tuple(list(current_state[1:]) + [next_note])
    return generated


def save_midi(notes, path=MIDI_PATH):
    offset = 0
    output_stream = stream.Stream()
    for pattern in notes:
        if '.' in pattern or pattern.isdigit():
            notes_in_chord = pattern.split('.')
            chord_notes = []
            for current_note in notes_in_chord:
                chord_notes.append(note.Note(int(current_note)))
            new_chord = chord.Chord(chord_notes)
            new_chord.quarterLength = 0.5
            output_stream.append(new_chord)
        else:
            new_note = note.Note(pattern)
            new_note.quarterLength = 0.5
            output_stream.append(new_note)
    output_stream.write('midi', fp=path)


if __name__ == '__main__':
    model_data = train_model()
    if model_data is None:
        raise SystemExit(1)
    model, unique_notes = model_data
    seed_size = min(8, len(unique_notes))
    seed = random.sample(unique_notes, seed_size)
    generated = generate_music(seed)
    save_midi(generated)
    print(f'Generated MIDI saved to {MIDI_PATH}')
