import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
import joblib


def load_data(path):
    df = pd.read_csv(path, parse_dates=[0])
    return df


def preprocess(df, top_cities=10):
    # Keep relevant columns
    cols = ['price', 'bedrooms', 'bathrooms', 'sqft_living', 'floors', 'waterfront', 'view', 'condition', 'yr_built', 'yr_renovated', 'city']
    df = df[cols].copy()

    # Drop rows with missing price or sqft_living
    df = df.dropna(subset=['price', 'sqft_living'])

    # Bedrooms and bathrooms as numeric
    df['bedrooms'] = pd.to_numeric(df['bedrooms'], errors='coerce')
    df['bathrooms'] = pd.to_numeric(df['bathrooms'], errors='coerce')

    # Simplify city: keep top N cities, group others as 'Other'
    top = df['city'].value_counts().nlargest(top_cities).index
    df['city'] = df['city'].where(df['city'].isin(top), other='Other')

    # Feature: age
    df['age'] = 2014 - df['yr_built']
    df['yr_renovated'] = df['yr_renovated'].fillna(0)
    df['renovated'] = (df['yr_renovated'] > 0).astype(int)

    df = df.drop(columns=['yr_built', 'yr_renovated'])

    # Drop remaining NA
    df = df.dropna()
    return df


def build_pipeline(numeric_features, categorical_features):
    numeric_transformer = Pipeline(steps=[('scaler', StandardScaler())])
    categorical_transformer = Pipeline(steps=[('ohe', OneHotEncoder(handle_unknown='ignore'))])

    preprocessor = ColumnTransformer(transformers=[
        ('num', numeric_transformer, numeric_features),
        ('cat', categorical_transformer, categorical_features)
    ])
    return preprocessor


def train_and_evaluate(df, model_name='gb'):
    X = df.drop(columns=['price'])
    y = df['price'].values

    numeric_features = ['bedrooms', 'bathrooms', 'sqft_living', 'floors', 'waterfront', 'view', 'condition', 'age', 'renovated']
    categorical_features = ['city']

    preprocessor = build_pipeline(numeric_features, categorical_features)

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    if model_name == 'linear':
        model = Pipeline(steps=[('preprocessor', preprocessor), ('regressor', LinearRegression())])
    else:
        model = Pipeline(steps=[('preprocessor', preprocessor), ('regressor', GradientBoostingRegressor(random_state=42))])

    model.fit(X_train, y_train)
    preds = model.predict(X_test)

    mae = mean_absolute_error(y_test, preds)
    # Use sqrt of MSE for RMSE for sklearn versions without `squared` parameter
    rmse = np.sqrt(mean_squared_error(y_test, preds))

    print(f"Model: {model_name} | MAE: {mae:.2f} | RMSE: {rmse:.2f}")

    # Plot actual vs predicted
    plt.figure(figsize=(8, 6))
    sns.scatterplot(x=y_test, y=preds, alpha=0.5)
    plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--')
    plt.xlabel('Actual Price')
    plt.ylabel('Predicted Price')
    plt.title(f'Actual vs Predicted Prices ({model_name})')
    plt.tight_layout()
    out_img = f'actual_vs_predicted_{model_name}.png'
    plt.savefig(out_img)
    print(f'Saved plot to {out_img}')

    # Save model
    out_model = f'house_price_model_{model_name}.joblib'
    joblib.dump(model, out_model)
    print(f'Saved model to {out_model}')

    return {'mae': mae, 'rmse': rmse, 'preds': preds, 'y_test': y_test}


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', default='DATASET.csv', help='Path to dataset CSV')
    parser.add_argument('--model', choices=['linear', 'gb'], default='gb', help='Model to train')
    args = parser.parse_args()

    df = load_data(args.data)
    df = preprocess(df)
    results = train_and_evaluate(df, model_name=args.model)

    # Print metrics
    print('MAE:', results['mae'])
    print('RMSE:', results['rmse'])
