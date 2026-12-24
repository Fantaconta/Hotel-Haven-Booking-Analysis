# Hotel Booking Cancellation Prediction

Analyzing booking trends at Hotel Haven and predicting whether a booking will be cancelled.

## Business problem

Hotel Haven is a luxury hotel chain with multiple locations, offering a range of room types, meal plans and parking options. High cancellation rates lead to lost revenue and inefficient resource allocation. This project looks at booking patterns, builds a model to predict cancellations and recommends ways to reduce their impact.

## Dataset

`booking.csv` holds 36,285 bookings and 17 columns. About 32.8% of the bookings were cancelled.

| Group | Columns |
|---|---|
| Booking | `Booking_ID`, `date of reservation`, `lead time`, `market segment type` |
| Stay | `number of adults`, `number of children`, `number of weekend nights`, `number of week nights` |
| Services and price | `room type`, `type of meal`, `car parking space`, `special requests`, `average price` |
| Customer history | `repeated`, `P-C`, `P-not-C` |
| Target | `booking status` (`Canceled` or `Not_Canceled`) |

## Approach

1. **Cleaning:** dropped 37 rows dated 29 February 2018, a date that did not exist.
2. **Exploration:** cancellation rates by lead time, market segment, special requests and guest type, plus monthly volume and price trends.
3. **Split first:** 80% for training, 20% held back for testing.
4. **Pipeline:** one-hot encoding, scaling and SMOTE, fitted on training data only.
5. **Modeling:** eight classifiers compared by 5-fold cross-validation, then a grid search on the Random Forest.

## Results

The tuned Random Forest on 7,250 unseen bookings:

| Test | Accuracy | Precision | Recall | ROC AUC |
|---|---|---|---|---|
| Random split | 89.4% | 83% | 85% | 0.95 |
| Grouped split (identical bookings kept together) | 87% | 81% | 79% | 0.93 |
| Time-based split (predict later bookings) | 83% | 80% | 68% | 0.90 |

Precision and recall refer to cancelled bookings, encoded as `1`.

The strongest predictors are lead time, special requests, market segment and average price. Cancellation rises from 9% for bookings made 0-7 days ahead to 74% for those made more than 180 days ahead.

## Limitations

- On bookings later than the training data, the model catches fewer cancellations, so it should be retrained regularly.
- The data has almost no bookings before July 2017, so seasonal patterns rest on about 18 months.
- Feature importance shows association, not cause.

## Recommendations

- Score new bookings and flag those with a predicted risk of 70% or higher.
- Trial reminders, re-confirmation or deposits for long-lead bookings, and test incentives against a control group.
- Use predicted cancellations to guide cautious overbooking.
- Plan staffing, catering and parking around expected occupancy.

## Streamlit app

The app predicts the cancellation risk of a booking and shows the booking patterns and model performance.

This is how the front end of the Streamlit app looks:

![Front end of the Streamlit app](images/streamlit-app.png)

**Insights tab:** booking patterns and monthly trends.

![Insights tab](images/insights-tab.png)

**Model performance tab:** how the alert threshold changes the results.

![Model performance tab](images/performance-tab.png)

```bash
pip install -r requirements.txt
```

```bash
streamlit run app.py
```

## API

A FastAPI service serves the same model as the Streamlit app.

```bash
uvicorn api:app --reload
```

Then open http://127.0.0.1:8000/docs to try it in the browser.

| Method | Path | Purpose |
|---|---|---|
| `GET` | `/health` | Check that the service is running |
| `POST` | `/predict` | Get the cancellation risk of a booking |

Example request (fields you leave out take default values):

```bash
curl -X POST http://127.0.0.1:8000/predict -H "Content-Type: application/json" -d '{"lead_time": 60, "market_segment": "Online", "special_requests": 0}'
```

Response:

```json
{"risk_score": 0.853, "risk_level": "high", "will_cancel": true}
```

### Swagger UI

This is how the API looks in Swagger UI, at `/docs`.

**Overview:** the two endpoints and the data models.

![Swagger UI overview](images/api-swagger-overview.png)

**Example prediction:** a request to `/predict` and its response.

![Swagger UI example prediction](images/api-docs.png)

## Repository contents

| File | Description |
|---|---|
| `Hotel Bookings-Capstone Project.ipynb` | Analysis and modeling notebook |
| `booking.csv` | Booking data |
| `app.py` | Streamlit app |
| `api.py` | FastAPI service |
| `model.py` | Data loading and training shared by the app and the API |
| `requirements.txt` | Dependencies for the app and the API |
| `Python ML Capstone.pdf` | Project brief and data description |
| `Hotel Bookings - Fanta.pptx` | Presentation of findings and recommendations |

## Running the notebook

Install the dependencies:

```bash
pip install numpy pandas matplotlib seaborn scikit-learn imbalanced-learn xgboost jupyter
```

Then start Jupyter, open the notebook and run all cells:

```bash
jupyter notebook
```

## Author

Fanta Conta
