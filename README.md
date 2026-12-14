# DEPI-ML

## Youtube Playlist:

[All Videos are here](https://youtube.com/playlist?list=PL0r2BDl530AU-6WSZUo-dr2tTKhP6xQT7&si=nN9aG0TIv8pVmn-D)

## What is in this repo

Training work from the DEPI machine learning track. This repository is a fork of [a7madmostafa/DEPI-ML](https://github.com/a7madmostafa/DEPI-ML).

- `Code/Churn/` - customer churn work: `churn.ipynb` and the Telco customer churn dataset it uses.
- `Code/Practice Project/` - employee attrition: `Data Analysis and Cleaning.ipynb`, `Preprocessing.ipynb`, `Modelling.ipynb`, the prepared CSV files, and `app.py`, a Streamlit app that takes employee details and predicts attrition. The app needs `preprocessor.pkl` and `model.pkl` from its own folder.
- `Code/cars/` - used car price prediction: the notebooks, `price_app.py` and `cars_app.py`, the cleaned data and model files, and `requirements.txt` (numpy, pandas, streamlit).
- `PDF/` - session material.

## Running the apps

```bash
pip install -r "Code/cars/requirements.txt"
```

Then run `streamlit run app.py` (or the cars app) from inside that app's own folder, because each app loads its data and model files from the working directory.

## Note

`Code/cars/price_app.py` begins by changing the working directory to a local Windows path with `os.chdir(r'H:\...')`. That line has to be removed or pointed at the folder holding the files before the app will run anywhere else.
