House Price Prediction

Usage:

1. Create a Python virtual environment and install dependencies:

```bash
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

2. Run training (Gradient Boosting by default):

```bash
python train_model.py --data DATASET.csv --model gb
```

Outputs:
- `actual_vs_predicted_gb.png` (or `_linear.png`)
- `house_price_model_gb.joblib` (or `_linear.joblib`)

Metrics (printed): MAE and RMSE
