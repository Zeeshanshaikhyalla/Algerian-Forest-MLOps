# Algerian Forest Fires | FWI Estimator

A Streamlit app that estimates the Fire Weather Index (FWI) from recorded
weather and fire conditions. It reproduces the notebook's Ridge Regression
setup with alpha 13, a 75/25 split, seed 42, correlation-based feature selection,
and training-only scaling. The app fits from the included cleaned CSV once per
process. Exported model files are included for notebook use.

| Path | Contents |
| --- | --- |
| streamlit_app.py | Cloud and local app entry point |
| Dataset/ | Raw and cleaned CSVs |
| Notebooks/ | EDA and training notebooks, plus notebook dependencies |
| Models/ | Ridge estimator and standard scaler exports |
| templates/ | HTML introduction used by the Streamlit page |
| requirements.txt | Cloud runtime dependencies |

## Run locally

From the repository root, run:

    python -m pip install -r requirements.txt
    python -m streamlit run streamlit_app.py

The default form submission should return approximately **1.07**.

## Deploy on Streamlit Community Cloud

1. Upload the contents of this folder to the root of a GitHub repository.
2. Open [Streamlit Community Cloud](https://share.streamlit.io/) and create an app.
3. Select the repository and branch. Set the main file path to
   `streamlit_app.py` and select Python 3.12 if needed.
4. Deploy, submit the default form, and copy the public app URL to share it.

## Reproduce the notebooks

Install notebook dependencies from the repository root with
`python -m pip install -r Notebooks/requirements.txt`.
Open the notebooks from `Notebooks/` in JupyterLab. Run EDA first to
regenerate the cleaned CSV, then run the training notebook to recreate
the model exports.

## Dataset attribution

Faroudja Abid (2019), *Algerian Forest Fires*, UCI Machine Learning Repository.
[Dataset DOI](https://doi.org/10.24432/C5KW4N) ·
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

The cleaned CSV removes incomplete rows and the repeated header and adds a
region field. The app uses observed fire status and estimates FWI for recorded
conditions.
