import os
from music21 import stream, note, meter, tempo

base_dir = os.path.dirname(os.path.abspath(__file__))
out_dir = os.path.join(base_dir, 'data')
os.makedirs(out_dir, exist_ok=True)

base_melody = ['C4','E4','G4','A4','G4','E4','D4','C4','D4','E4','G4','A4','G4','E4','D4','C4']

for idx in range(15):
    s = stream.Score()
    p = stream.Part()
    p.append(meter.TimeSignature('4/4'))
    p.append(tempo.MetronomeMark(number=80))

    melody = []
    for offset in range(24):
        base_pitch = base_melody[(idx + offset) % len(base_melody)]
        melody.append(base_pitch)

    for pitch in melody:
        n = note.Note(pitch)
        n.quarterLength = 0.5
        p.append(n)
    s.append(p)
    s.write('midi', fp=os.path.join(out_dir, f'sample_{idx:02d}.mid'))

print('Created sample MIDI files in', out_dir)
