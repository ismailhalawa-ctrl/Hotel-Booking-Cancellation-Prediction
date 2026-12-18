"""Load, clean and split the bookings data."""

import pandas as pd
from sklearn.model_selection import train_test_split

from hotel_cancellation.config import LEAKAGE_COLUMNS, RANDOM_STATE, TARGET


def load_data(path):
    try:
        return pd.read_csv(path)
    except FileNotFoundError:
        raise FileNotFoundError(f'{path} not found. Download hotel_bookings.csv from '
                                'https://www.kaggle.com/datasets/jessemostipak/hotel-booking-demand')


def clean_data(df):
    """Fill the missing values and remove duplicates, empty bookings and wrong prices.

    Only used on training data. A new booking to predict is never dropped.
    """
    df = df.copy()
    df['agent'] = df['agent'].fillna(0).astype(int).astype(str)
    df['country'] = df['country'].fillna('Undefined')
    df['children'] = df['children'].fillna(0)

    df = df.drop_duplicates()
    df = df[df['adults'] + df['children'] + df['babies'] > 0]
    df = df[(df['adr'] >= 0) & (df['adr'] < 5000)]
    return df.reset_index(drop = True)


def split_data(df):
    """Split into train, validation and test (60 / 20 / 20), keeping the cancel rate the same in each."""
    X = df.drop(columns = [TARGET] + LEAKAGE_COLUMNS , errors = 'ignore')
    y = df[TARGET]
    X_train , X_temp , y_train , y_temp = train_test_split(X , y , test_size = 0.4 , random_state = RANDOM_STATE , stratify = y)
    X_val , X_test , y_val , y_test = train_test_split(X_temp , y_temp , test_size = 0.5 , random_state = RANDOM_STATE , stratify = y_temp)
    return X_train , X_val , X_test , y_train , y_val , y_test
