# ETA Challenge Submission

## Final score

Dev MAE:
    (full dev dataset): 255.5
    (random 50k sample by grade.py): 258.3

---

## Approach
Uses a single XGBoost model trained only on train.parquet. No external data was used.

Most features come from the timestamp (day, weekday, hour, etc.) plus pickup/dropoff zones and passenger count.

Zones are treated as categorical features.

Also removes extreme outliers per pickup–dropoff pair (based on percentiles) to clean up noisy trips before training.

Model is trained with MAE loss and early stopping on the dev set.


---



## Why this approach
The readme mentioned that pairwise solution is doing better than naive xgb. So I used it as category, it brought massive improvement.

Given the large amount of data I belived removing outliers would improve the score and it did.

---

## What I tried that did not help enough
Experimenting with weather data. Wasnt very usefull in early experiment, and due to the size of data and time constraint, I decided to skip it.

Same with holidays data.


## Where AI tooling helped most
Mainly for experimentations.
I mainly experimented on kaggle so used basic gpt was enough for that.
Other than that used copilot for finalizing this repo.
Didnt went much in wrong direction just some minor incidents.

---

## Next experiments

If I kept going, I would try these next:

I would proably train models on different folds of data. I have kept it simple.

Could have used multiple different models (boosting mainly), maybe some deep learning models, also could have tried time series models.

Adding weather and holiday data.

Could also try traffic data maybe from the dataset itself or external data.

Could also try hyperparameter tuning.

I belive using above approaches we can improve the score quite a lot, the model ensemble alone should increase the score by alteast 4,5 values in my opinion.

---

## Files in this submission

- `train.py` — final training pipeline
- `predict.py` — inference entrypoint used by the grader
- `grade.py` — local dev scoring / grader-compatible output path
- `model.pkl` — trained XGBoost model
- `feature_columns.pkl` — saved feature order
- `category_levels.pkl` — saved categorical levels for inference
- `Dockerfile` — submission container

---

## Reproduce

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt

# one-time data download
python data/download_data.py

# train final model artifacts
python train.py

# evaluate on the local dev sample
python grade.py

# smoke tests
python -m pytest tests/

# build submission image
docker build -t eta-challenge .

# grader-compatible prediction path
docker run --rm -v ${PWD}/data:/work eta-challenge /work/dev.parquet /work/preds.csv
```

---

## Notes

- Training is configured with `device="cuda"` in `train.py`.

Total time spent on this challenge: 8 hours