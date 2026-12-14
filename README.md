# DEPI-ML

## Youtube Playlist:

[All Videos are here](https://youtube.com/playlist?list=PL0r2BDl530AU-6WSZUo-dr2tTKhP6xQT7&si=nN9aG0TIv8pVmn-D)

## What is in this repo

Training work from the DEPI machine learning track. This repository is a fork of [a7madmostafa/DEPI-ML](https://github.com/a7madmostafa/DEPI-ML).

- `Code/Churn/` - customer churn work: `churn.ipynb` and the Telco customer churn dataset it uses.
- `Code/Practice Project/` - employee attrition: `Data Analysis and Cleaning.ipynb`, `Preprocessing.ipynb`, `Modelling.ipynb`, the prepared CSV files, and `app.py`, a Streamlit app that takes employee details and predicts attrition. It uses the committed `preprocessor.pkl` and trains its LogisticRegression on first run.
- `Code/cars/` - used car price prediction: the notebooks, `price_app.py` and `cars_app.py`, the cleaned data and model files, and `requirements.txt` (numpy, pandas, streamlit).
- `PDF/` - session material.

## Running the apps

```bash
pip install -r "Code/cars/requirements.txt"
```

Then start the app you want with `streamlit run app.py` (or the cars app). The app in `Code/Practice Project/` and `Code/cars/price_app.py` look for their data and model files next to their own script, so it does not matter which folder you start them from. `Code/cars/cars_app.py` still reads its files from the folder you run it in.

## Note

`preprocessor.pkl` in `Code/Practice Project/` was saved with scikit-learn 1.4.2. Newer versions load it and print a version warning, and the predictions still work.

The app in `Code/Practice Project/` trains its own LogisticRegression on first run, because the notebook's saved "best model" was a LogisticRegression that was never fitted.
