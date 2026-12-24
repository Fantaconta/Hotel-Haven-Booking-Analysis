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

1. **Cleaning:** checked for duplicates and dropped 37 rows with invalid reservation dates.
2. **Exploration:** looked at booking status, market segments, room types, guest numbers, monthly volume, price trends and correlations.
3. **Preprocessing:** outlier clipping (IQR), label encoding and standard scaling.
4. **Class balancing:** SMOTE.
5. **Modeling:** an 80/20 stratified split, a comparison of eight classifiers, and a grid search on the Random Forest.

## Results

| Model | Accuracy |
|---|---|
| **Random Forest (tuned)** | **90%** |
| XGBoost | 88% |
| Decision Tree | 87% |
| k-Nearest Neighbors | 86% |
| Gradient Boosting | 82% |
| Support Vector Machine | 80% |
| AdaBoost | 78% |
| Logistic Regression | 77% |

The tuned Random Forest reached a ROC AUC of 0.97. In the encoded target, `0` means cancelled and `1` means not cancelled.

## Limitations

- SMOTE and scaling were applied before the train/test split, so the scores above are likely higher than what the model would achieve on new bookings.
- The saved outputs come from cells run out of order. Running the notebook from top to bottom may give different results, because outlier clipping reduces several columns to a single value.

## Recommendations

- Score new bookings within 24 hours and flag those with a high cancellation risk.
- Offer tailored incentives to high-risk bookings ahead of arrival.
- Use predicted cancellations to guide overbooking and pricing.
- Plan staffing, catering and parking around expected occupancy.

## Repository contents

| File | Description |
|---|---|
| `Hotel Bookings-Capstone Project.ipynb` | Analysis and modeling notebook |
| `booking.csv` | Booking data |
| `Python ML Capstone.pdf` | Project brief and data description |
| `Hotel Bookings - Fanta.pptx` | Presentation of findings and recommendations |

## Running the notebook

Install the dependencies:

```bash
pip install numpy pandas matplotlib seaborn scikit-learn imbalanced-learn xgboost jupyter
```

In the notebook, change the data-loading line to use the local file:

```python
data = pd.read_csv("booking.csv")
```

Then start Jupyter and open the notebook:

```bash
jupyter notebook
```

## Author

Fanta Conta
