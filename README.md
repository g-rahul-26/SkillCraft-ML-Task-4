# Task 04: Hand Gesture Recognition

Machine Learning internship, SkillCraft Technology.

A convolutional neural network (CNN) that recognizes 10 hand gestures from pictures or video frames. It gets **93.6%** right for people it has never seen.

## Dataset
[Hand Gesture Recognition Database](https://www.kaggle.com/datasets/gti-upm/leapgestrecog) from Kaggle (license CC BY-NC-SA 4.0): 20,000 infrared pictures of 10 gestures by 10 people, taken with a Leap Motion sensor. The notebook downloads it by itself, about 2.3 GB, without a Kaggle account.

## Method
1. Check for copies. The download holds the dataset twice, and persons 2 and 5 share 142 identical pictures, so they are always tested together.
2. Keep every fifth video frame (4,000 pictures) and shrink each one to 96 x 36 pixels.
3. Train a CNN with four convolution layers. Training pictures are shifted, turned and zoomed a little at random.
4. Train on 8 people and test on the other 2, five times, so every person is tested once as a new user.
5. Play frames like a video and turn gestures into media player commands.

## Results

| Test | Accuracy |
|---|---|
| People the model has never seen | **93.6%** |
| Random split (same people in training and test) | 99.1% |

The random split looks better only because almost identical frames end up on both sides. Accuracy per person is between 86% and 100%. The hardest gestures are "down" (84%), "palm" (87%) and "C" (88%).

The model works on infrared pictures with a dark background, not on normal phone photos.

## Run it
Open `hand_gesture_recognition.ipynb` in Google Colab and choose Runtime > Run all, or on your computer:
```
pip install -r requirements.txt
jupyter notebook hand_gesture_recognition.ipynb
```
To test a picture, put it next to the notebook as `my_photo.png`. The one here shows the "ok" gesture and comes from the dataset.

## Files
- `hand_gesture_recognition.ipynb`: the full notebook with results
- `my_photo.png`: a test picture
- `requirements.txt`: Python packages used
