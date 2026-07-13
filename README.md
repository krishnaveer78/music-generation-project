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

## Share this project
To show this project to other people, push it to GitHub and share the repository URL.

Example commands:
```bash
git add .
git commit -m "Add music generation and object tracking demo"
git push origin main
```

Example links:
- GitHub profile: https://github.com/krishnaveer78
- GitHub repo: https://github.com/krishnaveer78/music-generation-project
- GitHub Pages demo: https://krishnaveer78.github.io/music-generation-project/

Important: the actual repo remote is `music-generation-project`, not `music_generation_project`.

To publish the demo page:
1. Push your repo to GitHub.
2. Go to repository Settings → Pages.
3. Select branch `main` and folder `/docs`.
4. Save and wait a few minutes for the page URL to become active.

If the page still shows "Not Found":
- Confirm the repo is pushed to GitHub at `https://github.com/krishnaveer78/music-generation-project`
- Confirm the branch is `main`
- Confirm GitHub Pages is enabled for the `/docs` folder
- Wait a few minutes after saving settings, then refresh the page

## Object Detection and Tracking (Task 4)
This project also includes a real-time object detection and tracking demo using OpenCV and YOLOv3-tiny.

### Run the demo
```bash
python object_detection_tracking.py --source 0
```

### Options
- `--source 0` : use the default webcam
- `--source path\to\video.mp4` : use a video file
- `--output tracked.mp4` : save the processed output video
- `--conf 0.5` : set detection confidence threshold
- `--nms 0.4` : set non-max suppression threshold

### Notes
- The script downloads YOLO configuration, weights, and COCO class labels into `yolo/` automatically.
- Press `q` to close the display window.
