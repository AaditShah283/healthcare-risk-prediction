# Healthcare Risk Prediction

A portfolio demonstration using 3,000 synthetic patient records. Python generates demographic and clinical-style variables and a simulated binary target. SQLite selects valid records. A stratified 75/25 split holds out examples for evaluation, and scaling is fitted on training data in a scikit-learn pipeline.

## Run

```sh
python -m pip install -r requirements.txt
python main.py
```

## Results

| Model | Accuracy | Precision | Recall |
|---|---:|---:|---:|
| Majority baseline | 0.643 | 0.000 | 0.000 |
| Logistic regression | 0.693 | 0.583 | 0.496 |

The script also prints confusion matrices. The model missed 135 of 268 positive examples in the holdout. These results describe simulated labels and do not establish clinical validity. This project is for education only.
