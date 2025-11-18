# House Price Prediction API
- CatBoost
- XGBoost
- FT-Transformer (PyTorch)
- FastAPI + Docker.

## 1. Download dataset
House Prices: Advanced Regression Techniques
https://www.kaggle.com/competitions/house-prices-advanced-regression-techniques/rules

https://www.kaggle.com/c/house-prices-advanced-regression-techniques/data
- Create folder `data/`
- Save file`house_prices.csv` in `data/`
schema:

| area | rooms | district | year_built | price |
| ------- | ------- | ----------- | ---------- | ------ |
| feature | feature | categorical | feature    | target |
| 70   | 3     | A        | 2010       | 150000 |

## 2. Train model

CatBoost
```curl
curl -X POST "http://localhost:8000/train/catboost"
```

XGBoost
```curl
curl -X POST "http://localhost:8000/train/xgboost"
```

FT-Transformer
```curl
curl -X POST "http://localhost:8000/train/ft_transformer"
```

Output
```json
{
  "model": "catboost",
  "mae": 12345.67  // Mean Absolute Error 
  //"mse": 12345.67  # Mean Squared Error
}

```

## 3. Docker Compose

```bash
docker-compose up --build
```

## 4. Test model

/predict/{model_name}
```json
{
  "features": {
    "area": 80,
    "rooms": 3,
    "district": "A",
    "year_built": 2015
  }
}
```

```curl
curl -X POST "http://localhost:8000/predict/catboost" \
  -H "Content-Type: application/json" \
  -d '{
    "features": {
      "area": 80,
      "rooms": 3,
      "district": "A",
      "year_built": 2015
    }
  }'

```

Response 
```json
{
  "model": "catboost",
  "prediction": 162345.12
}

```
## 