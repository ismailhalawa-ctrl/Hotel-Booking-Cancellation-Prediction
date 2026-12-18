"""The whole model in one pipeline: raw booking in, cancel probability out."""

import pandas as pd
from sklearn.base import BaseEstimator , TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OrdinalEncoder
from xgboost import XGBClassifier

from hotel_cancellation.config import CAT_COLUMNS , FEATURE_COLUMNS , MODEL_PARAMS , REQUIRED_COLUMNS


class FeatureEngineer(BaseEstimator , TransformerMixin):
    """Create the new columns from the raw booking.

    It is part of the pipeline, so training and prediction use the same code.
    """

    def fit(self , X , y = None):
        return self

    def transform(self , X):
        missing = [c for c in REQUIRED_COLUMNS if c not in X.columns]
        if missing:
            raise ValueError(f'These columns are missing: {missing}')

        df = X.copy()
        df['agent'] = df['agent'].fillna(0).astype(float).astype(int).astype(str)
        df['country'] = df['country'].fillna('Undefined')
        df['children'] = df['children'].fillna(0)
        df['babies'] = df['babies'].fillna(0)

        date = pd.to_datetime(df['arrival_date_year'].astype(str) + '-' + df['arrival_date_month'].astype(str)
                              + '-' + df['arrival_date_day_of_month'].astype(str) , format = '%Y-%B-%d')
        df['arrival_month'] = date.dt.month
        df['arrival_weekday'] = date.dt.dayofweek
        df['arrival_year'] = date.dt.year
        df['is_weekend_arrival'] = date.dt.dayofweek.isin([4 , 5]).astype(int)  # Friday and Saturday

        df['total_children'] = df['children'] + df['babies']
        df['is_family'] = (df['total_children'] > 0).astype(int)
        df['total_guests'] = df['adults'] + df['total_children']

        df['total_nights'] = df['stays_in_weekend_nights'] + df['stays_in_week_nights']
        df['total_price'] = df['adr'] * df['total_nights']

        # share of the guest's old bookings that were canceled, 0 if there are none
        old_bookings = df['previous_cancellations'] + df['previous_bookings_not_canceled']
        df['cancel_ratio'] = (df['previous_cancellations'] / old_bookings.where(old_bookings > 0)).fillna(0)

        df['has_agent'] = (df['agent'] != '0').astype(int)
        return df[FEATURE_COLUMNS]


def build_pipeline(params = None):
    """Make the pipeline (not trained yet): features, encoding, XGBoost.

    A category that was not in the training data becomes -1 instead of an error.
    No scaling, because tree models do not need it.
    """
    encoder = ColumnTransformer([('cat' , OrdinalEncoder(handle_unknown = 'use_encoded_value' , unknown_value = -1) , CAT_COLUMNS)] ,
                                remainder = 'passthrough' , verbose_feature_names_out = False)
    encoder.set_output(transform = 'pandas')

    return Pipeline([('features' , FeatureEngineer()) ,
                     ('encoding' , encoder) ,
                     ('model' , XGBClassifier(**{**MODEL_PARAMS , **(params or {})}))])
