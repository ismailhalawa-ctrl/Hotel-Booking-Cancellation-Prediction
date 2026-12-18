<div align="center">

# Hotel Booking Cancellation Prediction

### Predict the cancel before it happens. Plan the room.

**Data Cleaning · Feature Engineering · XGBoost · scikit-learn Pipeline · Streamlit**

![Python](https://img.shields.io/badge/Python-ML_Pipeline-3776AB?style=flat-square&logo=python&logoColor=white)
![XGBoost](https://img.shields.io/badge/XGBoost-Classifier-EB5424?style=flat-square)
![Streamlit](https://img.shields.io/badge/Streamlit-Demo_App-FF4B4B?style=flat-square&logo=streamlit&logoColor=white)
![Tests](https://img.shields.io/badge/pytest-14_tests-0A9EDC?style=flat-square&logo=pytest&logoColor=white)

[Overview](#overview) · [Dataset](#dataset) · [Workflow](#workflow) · [Results](#results) · [Run Locally](#run-locally) · [Repository Guide](#repository-guide)

**Accuracy 83.8%  ·  F1 0.687  ·  ROC AUC 0.900  ·  87,228 bookings**

<table>
  <tr>
    <td align="center" width="50%"><img src="reports/confusion_matrix.png" alt="Confusion matrix on the test set" width="100%"><br><sub><b>Confusion matrix</b> · test set</sub></td>
    <td align="center" width="50%"><img src="reports/feature_importance.png" alt="Top 10 features of the tuned XGBoost model" width="100%"><br><sub><b>Top 10 features</b> · tuned XGBoost</sub></td>
  </tr>
</table>

</div>

## Overview

A machine-learning project that predicts **whether a hotel booking will be canceled**, built for the Qafza machine learning course. About 27.5% of the cleaned bookings are canceled, so the project uses **F1** as the main metric and also reports precision, recall and ROC AUC.

The work has two parts. The notebook walks through the full course workflow: data summary, EDA, cleaning, feature engineering, five models, tuning and a final test. The Python package turns the same steps into one scikit-learn pipeline, so a raw booking goes in and a cancel probability comes out. It has a command line tool, a small Streamlit page and tests.

<details>
<summary><strong>نبذة بالعربية</strong></summary>

مشروع تعلم آلة يتنبأ بإلغاء حجوزات الفنادق. يبدأ من تنظيف البيانات وهندسة الميزات، ثم يقارن خمسة نماذج ويضبط أفضلها (XGBoost). النتيجة النهائية على بيانات اختبار لم يرها النموذج: دقة 83.8% وF1 يساوي 0.687. الكود مرتب كـ pipeline واحد جاهز للاستخدام، مع أداة سطر أوامر وصفحة Streamlit واختبارات.

</details>

## Dataset

| Property | Value |
|---|---|
| Source | [Hotel Booking Demand on Kaggle](https://www.kaggle.com/datasets/jessemostipak/hotel-booking-demand) |
| File | `hotel_bookings.csv` |
| Raw rows | 119,390 bookings |
| After cleaning | 87,228 bookings |
| Target | `is_canceled` (1 = canceled), 27.5% after cleaning |
| Split | 60 / 20 / 20, stratified, `random_state=42` |

**`hotel_bookings.csv` is not included.** Download it from Kaggle and put it in `data/`.

## Workflow

```mermaid
flowchart LR
    A["hotel_bookings.csv"] --> B["Clean: fill gaps, drop duplicates and bad rows"]
    B --> C["Split: train / validation / test"]
    C --> D["Remove leakage columns"]
    D --> E["Feature engineering: 11 new features"]
    E --> F["Ordinal encoding"]
    F --> G["Compare 5 models on validation F1"]
    G --> H["Tune XGBoost with grid search"]
    H --> I["Final test and saved model"]
```

- **Cleaning:** fills the empty agent, country and children values, removes 31,994 duplicate rows, bookings with no guests and a few wrong prices. `company` is dropped because 94% of it is empty.
- **Leakage:** `reservation_status`, `reservation_status_date`, `assigned_room_type`, `booking_changes` and `required_car_parking_spaces` are only known after the stay or the cancel, so the model never sees them.
- **Features:** arrival month, weekday and year, weekend arrival, total children, family flag, total guests, total nights, total price, cancel ratio of the guest's old bookings and a has-agent flag.
- **Pipeline:** feature engineering and encoding live inside one scikit-learn `Pipeline`, so training and prediction use the same code. A category the model has not seen becomes `-1` instead of an error.

## Results

### Model Comparison

Validation set, before tuning.

| Model | Train F1 | Validation F1 |
|---|---:|---:|
| XGBoost | 0.748 | 0.687 |
| Random Forest | 0.995 | 0.673 |
| Decision Tree | 0.677 | 0.665 |
| Extra Tree | 0.995 | 0.542 |
| SVC | 0.081 | 0.079 |

Random Forest and Extra Tree reach 0.995 on train and fall on validation, so they overfit. SVC finds only about 4% of the cancellations.

### Tuning and Final Test

Grid search (3-fold, scoring F1) over trees, depth and learning rate picked `n_estimators=300`, `max_depth=8`, `learning_rate=0.1`. Validation F1 moved from 0.687 to 0.689, so the gain from tuning is small.

Test set, 17,446 bookings the model never saw.

| Accuracy | Precision | Recall | F1 | ROC AUC |
|---:|---:|---:|---:|---:|
| 0.838 | 0.734 | 0.646 | 0.687 | 0.900 |

| | Predicted kept | Predicted canceled |
|---|---:|---:|
| Actually kept | 11,519 | 1,126 |
| Actually canceled | 1,698 | 3,103 |

The model finds about 65% of the real cancellations, and about 73% of its cancel alerts are correct. The most important features are deposit type, market segment, cancel ratio, special requests and country. The numbers are saved in [`reports/metrics.json`](reports/metrics.json).

## Run Locally

```bash
git clone https://github.com/ismailhalawa-ctrl/Hotel-Booking-Cancellation-Prediction.git
cd Hotel-Booking-Cancellation-Prediction
python -m venv .venv
```

```powershell
# Windows PowerShell
.\.venv\Scripts\Activate.ps1
```

```bash
# macOS / Linux
source .venv/bin/activate
```

```bash
pip install -r requirements.txt
```

Predict for new bookings. The trained model is already in `models/`.

```bash
python -m hotel_cancellation.predict --input examples/sample_bookings.csv
```

This saves `predictions.csv` with `cancel_probability`, `predicted_cancel` and `risk_level` (low under 0.3, medium up to 0.6, high above).

```python
from hotel_cancellation.predict import load_model, predict_bookings
result = predict_bookings(load_model(), bookings)
```

Try one booking in the browser:

```bash
streamlit run app.py
```

Train again (needs `data/hotel_bookings.csv`):

```bash
python -m hotel_cancellation.train
python -m hotel_cancellation.train --skip-tuning
```

The first command runs the grid search and takes about a minute. The second uses the saved best settings. Run the tests with:

```bash
python -m pytest
```

The notebook reads `/content/drive/MyDrive/hotel_bookings.csv`, the path used in Google Colab. Change that path if you run it somewhere else.

## Repository Guide

| Path | Purpose |
|---|---|
| [hotel_cancellation/](hotel_cancellation) | Config, data cleaning, pipeline, training and prediction code |
| [app.py](app.py) | Streamlit page for one booking |
| [notebooks/](notebooks) | The Colab notebook with the full course workflow and outputs |
| [tests/](tests) | pytest tests for cleaning, features, pipeline and prediction |
| [models/](models) | Trained pipeline (`joblib`) |
| [reports/](reports) | Metrics and the two plots |
| [examples/](examples) | 8 sample bookings for the command line tool |
| `data/` | Put `hotel_bookings.csv` here |

## Limitations

The data comes from two hotels in Portugal and covers 2015 to 2017, so the model may not fit other hotels or other years. The risk levels (0.3 and 0.6) are a starting guess. A hotel should set its own from the cost of an empty room against the cost of overbooking. The saved model was trained with pandas 3.0.5, scikit-learn 1.9.1 and xgboost 3.4.1. Load it with the same versions or train it again.

## License

Released under the [MIT License](LICENSE). The dataset has its own terms on Kaggle.

---

Created by **[Ismail Halawa](https://github.com/ismailhalawa-ctrl)** · [Explore the portfolio](https://github.com/ismailhalawa-ctrl?tab=repositories)
