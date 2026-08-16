# Digit Classifier (Streamlit + Keras)

A simple dense neural network trained on MNIST, wrapped in a Streamlit app
where you draw a digit and get a live prediction.

## Setup (run on your machine, e.g. your Ubuntu dual-boot)

```bash
python3 -m venv venv
source venv/bin/activate       # on Windows: venv\Scripts\activate
pip install -r requirements.txt
```

## 1. Train the model

```bash
python train.py
```

This downloads MNIST (first run only), trains a dense NN for 10 epochs,
and saves `model.h5` in this folder. Expect ~97-98% test accuracy.
On your CPU (i7, 8GB RAM) this should take a couple of minutes.

## 2. Run the app

```bash
streamlit run app.py
```

Opens in your browser. Draw a digit with your mouse/trackpad on the
black canvas — the prediction and per-class probability bar chart
update automatically.

## How it works

- **Model** (`train.py`): `Flatten -> Dense(128, relu) -> Dropout -> Dense(64, relu) -> Dense(10, softmax)`,
  trained with Adam + sparse categorical crossentropy.
- **App** (`app.py`): captures your canvas drawing (280x280 RGBA),
  converts to grayscale, resizes to 28x28, normalizes to [0,1], and
  feeds it to the model — matching MNIST's input format exactly.

## Next steps / ideas

- Swap the dense network for a small CNN (`Conv2D -> MaxPool -> Conv2D -> MaxPool -> Dense`)
  to push accuracy above 99%.
- Add a "save my drawing + label" button to collect your own handwriting
  data and fine-tune the model on it.
- Deploy with Streamlit Community Cloud once it works locally.
