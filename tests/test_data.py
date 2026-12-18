import numpy as np
import pandas as pd

from conftest import make_bookings
from hotel_cancellation.data import clean_data , split_data


def raw_frame():
    df = make_bookings(200)
    df['agent'] = df['agent'].astype(float)
    return df


def test_duplicates_are_removed():
    df = raw_frame()
    doubled = pd.concat([df , df.iloc[:20]] , ignore_index = True)
    assert len(clean_data(doubled)) == len(clean_data(df))


def test_empty_bookings_and_wrong_prices_are_removed():
    df = raw_frame()
    df.loc[0 , ['adults' , 'children' , 'babies']] = 0
    df.loc[1 , 'adr'] = -6.0
    df.loc[2 , 'adr'] = 5400.0
    assert len(clean_data(df)) == len(clean_data(raw_frame())) - 3


def test_missing_values_are_filled():
    df = raw_frame()
    df.loc[0 , ['agent' , 'country' , 'children']] = np.nan
    cleaned = clean_data(df)
    assert cleaned[['agent' , 'country' , 'children']].isna().sum().sum() == 0


def test_split_sizes_and_leakage_columns():
    df = raw_frame()
    df['reservation_status'] = 'Check-Out'
    X_train , X_val , X_test , y_train , y_val , y_test = split_data(df)

    assert len(X_train) + len(X_val) + len(X_test) == len(df)
    assert 'reservation_status' not in X_train.columns
    assert 'is_canceled' not in X_train.columns
    assert abs(y_train.mean() - y_test.mean()) < 0.05
