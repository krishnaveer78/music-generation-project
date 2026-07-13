# AI Music Generation Project

This project demonstrates a simple end-to-end music generation workflow using MIDI files and an LSTM model.

## What it does
- Collects MIDI data from the data/ folder
- Extracts notes and chords with music21
- Trains a Keras LSTM model to predict the next note
- Generates a new MIDI file in the output/ folder

## Setup
1. Install dependencies:
   python -m pip install -r requirements.txt
2. Place one or more .mid or .midi files in data/
3. Run:
   python train_music_lstm.py

## Output
- Trained model: output/music_model.keras
- Notes mapping: output/notes.pkl
- Generated MIDI: output/generated_music.mid
