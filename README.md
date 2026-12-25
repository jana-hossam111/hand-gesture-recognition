# hand-gesture-recognition
I built an app that recognizes 10 static hand gestures from a live webcam or an uploaded image.

**Gestures:** like, dislike, peace, ok, palm, stop, fist, four, call, rock

**Demo:** (https://jana-hand-gesture.streamlit.app/)

## How it works
1. MediaPipe finds 21 points on the hand.
2. The points are normalized, so hand position and size do not matter.
3. An SVM model predicts the gesture and shows its confidence.

## Dataset
[HaGRID Sample 30k 384p](https://www.kaggle.com/datasets/innominate817/hagrid-sample-30k-384p)

## Results
- Test accuracy: **98.6%**
- Test macro F1: **98.6%**
- I compared Logistic Regression, Random Forest, SVM and MLP.

## How to run
Tested with Python 3.13 on Windows.

```bash
git clone https://github.com/jana-hossam111/hand-gesture-recognition.git
cd hand-gesture-recognition
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

## Project structure
```
app.py                 Streamlit app
model/preprocess.py    Landmark normalization
model/predict.py       Prediction function
model/gesture.pkl      Trained model
hand_landmarker.task   MediaPipe hand model
notebook.ipynb         Experiments and training
requirements.txt       Libraries
```

## Limitations
- It only knows the 10 gestures above.
- It can make mistakes when the hand is sideways or the lighting is poor.
- The data split is random, so the test score may be optimistic.

## Contribution
This is an individual project by (jana hossam): data preparation, analysis, model training, evaluation and the Streamlit app.
