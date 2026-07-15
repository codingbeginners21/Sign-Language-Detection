# Real-Time Sign Language Detection

This project turns a webcam into a live sign language recognizer. It watches your hand, tracks key points, and predicts which sign you are showing — right on the screen.

## How it works

1. **MediaPipe** finds the hand and extracts landmark coordinates.
2. Those coordinates are fed into a trained neural network.
3. The model outputs the predicted letter along with a confidence score.
4. OpenCV draws the result on the live video feed.

## Setup

Make sure Python is installed, then install the required packages:

```bash
pip install -r requirements.txt
```

## Usage

**Collect training images** (hold each sign in front of the camera):

```bash
python collectdata.py
```

**Train the model** on the collected data:

```bash
python trainmodel.py
```

**Start live detection:**

```bash
python app.py
```

Press `q` to quit the camera window.

## Files

- `app.py` — live detection from the webcam  
- `collectdata.py` — capture gesture samples  
- `trainmodel.py` — train and save the model  
- `function.py` — hand tracking helpers and shared settings  
- `model.json` / `model.h5` — saved model  
- `Image/` — stored gesture images  
- `requirements.txt` — Python dependencies  

## Stack

OpenCV · MediaPipe · TensorFlow / Keras · NumPy · scikit-learn
