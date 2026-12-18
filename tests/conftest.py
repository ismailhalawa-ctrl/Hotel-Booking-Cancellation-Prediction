"""Fake bookings used by the tests, so they do not need the real data."""

import numpy as np
import pandas as pd
import pytest

from hotel_cancellation.config import REQUIRED_COLUMNS

MONTHS = ['January' , 'February' , 'March' , 'April' , 'May' , 'June' , 'July' ,
          'August' , 'September' , 'October' , 'November' , 'December']


def make_bookings(n = 400 , seed = 0):
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({
        'hotel' : rng.choice(['City Hotel' , 'Resort Hotel'] , n) ,
        'lead_time' : rng.integers(0 , 400 , n) ,
        'arrival_date_year' : rng.choice([2015 , 2016 , 2017] , n) ,
        'arrival_date_month' : rng.choice(MONTHS , n) ,
        'arrival_date_day_of_month' : rng.integers(1 , 28 , n) ,
        'stays_in_weekend_nights' : rng.integers(0 , 3 , n) ,
        'stays_in_week_nights' : rng.integers(0 , 6 , n) ,
        'adults' : rng.integers(1 , 4 , n) ,
        'children' : rng.integers(0 , 3 , n).astype(float) ,
        'babies' : rng.integers(0 , 2 , n) ,
        'meal' : rng.choice(['BB' , 'HB' , 'SC'] , n) ,
        'country' : rng.choice(['PRT' , 'GBR' , 'FRA' , 'ESP'] , n) ,
        'market_segment' : rng.choice(['Online TA' , 'Direct' , 'Groups'] , n) ,
        'distribution_channel' : rng.choice(['TA/TO' , 'Direct'] , n) ,
        'is_repeated_guest' : rng.integers(0 , 2 , n) ,
        'previous_cancellations' : rng.integers(0 , 3 , n) ,
        'previous_bookings_not_canceled' : rng.integers(0 , 3 , n) ,
        'reserved_room_type' : rng.choice(['A' , 'D' , 'E'] , n) ,
        'deposit_type' : rng.choice(['No Deposit' , 'Non Refund'] , n) ,
        'agent' : rng.choice(['9' , '240' , '0'] , n) ,
        'days_in_waiting_list' : rng.integers(0 , 10 , n) ,
        'customer_type' : rng.choice(['Transient' , 'Contract'] , n) ,
        'adr' : rng.uniform(40 , 250 , n).round(2) ,
        'total_of_special_requests' : rng.integers(0 , 4 , n)})
    # a simple rule, so the model has something to learn
    df['is_canceled'] = ((df['lead_time'] > 200) | (df['deposit_type'] == 'Non Refund')).astype(int)
    return df


@pytest.fixture
def bookings():
    return make_bookings()


@pytest.fixture
def raw_bookings(bookings):
    return bookings[REQUIRED_COLUMNS]
