import joblib
import numpy as np
import pandas as pd
import pytest

from hotel_cancellation.config import FEATURE_COLUMNS
from hotel_cancellation.pipeline import FeatureEngineer , build_pipeline
from hotel_cancellation.predict import load_model , predict_bookings

SMALL = {'n_estimators' : 10 , 'max_depth' : 3}


def one_booking(**changes):
    row = {'hotel' : 'City Hotel' , 'lead_time' : 30 ,
           'arrival_date_year' : 2016 , 'arrival_date_month' : 'July' , 'arrival_date_day_of_month' : 1 ,
           'stays_in_weekend_nights' : 1 , 'stays_in_week_nights' : 3 ,
           'adults' : 2 , 'children' : 1.0 , 'babies' : 0 ,
           'meal' : 'BB' , 'country' : 'PRT' , 'market_segment' : 'Online TA' ,
           'distribution_channel' : 'TA/TO' , 'is_repeated_guest' : 0 ,
           'previous_cancellations' : 1 , 'previous_bookings_not_canceled' : 3 ,
           'reserved_room_type' : 'A' , 'deposit_type' : 'No Deposit' , 'agent' : 9.0 ,
           'days_in_waiting_list' : 0 , 'customer_type' : 'Transient' , 'adr' : 100.0 ,
           'total_of_special_requests' : 1}
    row.update(changes)
    return pd.DataFrame([row])


# feature engineering

def test_features_have_the_right_columns_and_values():
    out = FeatureEngineer().transform(one_booking())
    assert list(out.columns) == FEATURE_COLUMNS

    row = out.iloc[0]
    assert row['total_nights'] == 4
    assert row['total_price'] == 400
    assert row['total_guests'] == 3
    assert row['is_family'] == 1
    assert row['cancel_ratio'] == pytest.approx(0.25)
    assert row['arrival_weekday'] == 4      # 1 July 2016 was a Friday
    assert row['is_weekend_arrival'] == 1
    assert row['has_agent'] == 1


def test_no_old_bookings_gives_zero_cancel_ratio():
    out = FeatureEngineer().transform(one_booking(previous_cancellations = 0 , previous_bookings_not_canceled = 0))
    assert out.loc[0 , 'cancel_ratio'] == 0


def test_missing_values_are_filled():
    row = FeatureEngineer().transform(one_booking(agent = None , country = None , children = None)).iloc[0]
    assert row['agent'] == '0'
    assert row['has_agent'] == 0
    assert row['country'] == 'Undefined'
    assert row['is_family'] == 0


def test_missing_column_gives_a_clear_error():
    with pytest.raises(ValueError , match = 'columns are missing'):
        FeatureEngineer().transform(one_booking().drop(columns = ['adr']))


# pipeline and prediction

def test_pipeline_learns_a_simple_rule(bookings , raw_bookings):
    model = build_pipeline(SMALL).fit(raw_bookings , bookings['is_canceled'])
    assert (model.predict(raw_bookings) == bookings['is_canceled']).mean() > 0.9


def test_new_category_does_not_crash(bookings , raw_bookings):
    model = build_pipeline(SMALL).fit(raw_bookings , bookings['is_canceled'])
    new = raw_bookings.head(3).copy()
    new['country'] = 'XYZ'   # not in the training data
    assert len(model.predict(new)) == 3


def test_saved_model_gives_the_same_predictions(tmp_path , bookings , raw_bookings):
    model = build_pipeline(SMALL).fit(raw_bookings , bookings['is_canceled'])
    joblib.dump(model , tmp_path / 'model.joblib')
    loaded = joblib.load(tmp_path / 'model.joblib')
    np.testing.assert_allclose(model.predict_proba(raw_bookings) , loaded.predict_proba(raw_bookings))


def test_predict_bookings_adds_the_columns(bookings , raw_bookings):
    model = build_pipeline(SMALL).fit(raw_bookings , bookings['is_canceled'])
    before = raw_bookings.copy()
    result = predict_bookings(model , raw_bookings.head(5))

    assert {'cancel_probability' , 'predicted_cancel' , 'risk_level'} <= set(result.columns)
    assert result['cancel_probability'].between(0 , 1).all()
    assert raw_bookings.equals(before)   # the input is not changed


def test_threshold_changes_the_decision(bookings , raw_bookings):
    model = build_pipeline(SMALL).fit(raw_bookings , bookings['is_canceled'])
    strict = predict_bookings(model , raw_bookings , threshold = 0.99)['predicted_cancel'].sum()
    loose = predict_bookings(model , raw_bookings , threshold = 0.01)['predicted_cancel'].sum()
    assert loose >= strict


def test_missing_model_file_gives_a_clear_error(tmp_path):
    with pytest.raises(FileNotFoundError , match = 'Train the model first'):
        load_model(tmp_path / 'nope.joblib')
