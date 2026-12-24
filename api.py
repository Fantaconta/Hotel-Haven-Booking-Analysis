"""FastAPI service for Hotel Haven booking cancellation prediction."""
from contextlib import asynccontextmanager
from datetime import date
from typing import Literal

import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel, Field

from model import ALERT_THRESHOLD, load_data, train_model

state = {}


@asynccontextmanager
async def lifespan(app):
    """Train the model once, when the server starts."""
    state["model"], state["features"], _, _ = train_model()
    yield
    state.clear()


app = FastAPI(title="Hotel Haven Cancellation API", version="1.0.0",
              description="Predicts whether a hotel booking will be cancelled.", lifespan=lifespan)

limits = load_data().max(numeric_only=True)


def count(column, default, description=None):
    return Field(default, ge=0, le=int(limits[column]), description=description)


class Booking(BaseModel):
    reservation_date: date = Field(date(2018, 10, 1), ge=date(2017, 7, 1), le=date(2018, 12, 31),
                                   description="Limited to the period the model learned from")
    lead_time: int = count("lead time", 60, "Days between reservation and arrival")
    market_segment: Literal["Aviation", "Complementary", "Corporate", "Offline", "Online"] = "Online"
    weekend_nights: int = count("number of weekend nights", 1)
    week_nights: int = count("number of week nights", 2)
    room_type: Literal["Room_Type 1", "Room_Type 2", "Room_Type 3", "Room_Type 4",
                       "Room_Type 5", "Room_Type 6", "Room_Type 7"] = "Room_Type 1"
    meal_plan: Literal["Meal Plan 1", "Meal Plan 2", "Meal Plan 3", "Not Selected"] = "Meal Plan 1"
    average_price: float = Field(100.0, ge=0, le=float(limits["average price"]))
    special_requests: int = count("special requests", 0)
    parking_space: bool = False
    adults: int = count("number of adults", 2)
    children: int = count("number of children", 0)
    repeat_guest: bool = False
    previous_cancellations: int = count("previous cancellations", 0)
    previous_non_cancellations: int = count("previous non-cancellations", 0)


class Prediction(BaseModel):
    risk_score: float = Field(description="0 to 1. Ranks bookings by risk; not an exact probability")
    risk_level: Literal["low", "medium", "high"]
    will_cancel: bool


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/predict", response_model=Prediction)
def predict(booking: Booking):
    row = pd.DataFrame([{
        "number of adults": booking.adults, "number of children": booking.children,
        "number of weekend nights": booking.weekend_nights, "number of week nights": booking.week_nights,
        "type of meal": booking.meal_plan, "car parking space": int(booking.parking_space),
        "room type": booking.room_type, "lead time": booking.lead_time,
        "market segment type": booking.market_segment, "repeated": int(booking.repeat_guest),
        "previous cancellations": booking.previous_cancellations,
        "previous non-cancellations": booking.previous_non_cancellations,
        "average price": booking.average_price, "special requests": booking.special_requests,
        "year": booking.reservation_date.year, "month": booking.reservation_date.month,
    }])[state["features"]]
    risk = float(state["model"].predict_proba(row)[0, 1])
    level = "high" if risk >= ALERT_THRESHOLD else "medium" if risk >= 0.5 else "low"
    return Prediction(risk_score=round(risk, 3), risk_level=level, will_cancel=risk >= 0.5)
