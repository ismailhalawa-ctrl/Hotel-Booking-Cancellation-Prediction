"""Settings used by the other files: paths, column lists and model settings."""

from pathlib import Path

DATA_PATH = Path('data/hotel_bookings.csv')
MODEL_PATH = Path('models/hotel_cancellation_model.joblib')
REPORTS_DIR = Path('reports')

RANDOM_STATE = 42
TARGET = 'is_canceled'

# these columns are only known after the booking ends, so the model never sees them
LEAKAGE_COLUMNS = ['reservation_status' , 'reservation_status_date' , 'assigned_room_type' ,
                   'booking_changes' , 'required_car_parking_spaces']

# columns a new booking must have, same names as the Kaggle file
REQUIRED_COLUMNS = ['hotel' , 'lead_time' , 'arrival_date_year' , 'arrival_date_month' ,
                    'arrival_date_day_of_month' , 'stays_in_weekend_nights' , 'stays_in_week_nights' ,
                    'adults' , 'children' , 'babies' , 'meal' , 'country' , 'market_segment' ,
                    'distribution_channel' , 'is_repeated_guest' , 'previous_cancellations' ,
                    'previous_bookings_not_canceled' , 'reserved_room_type' , 'deposit_type' ,
                    'agent' , 'days_in_waiting_list' , 'customer_type' , 'adr' ,
                    'total_of_special_requests']

# columns the model uses after feature engineering
CAT_COLUMNS = ['hotel' , 'meal' , 'country' , 'market_segment' , 'distribution_channel' ,
               'reserved_room_type' , 'deposit_type' , 'agent' , 'customer_type']

NUM_COLUMNS = ['lead_time' , 'stays_in_weekend_nights' , 'stays_in_week_nights' , 'adults' ,
               'is_repeated_guest' , 'previous_cancellations' , 'previous_bookings_not_canceled' ,
               'days_in_waiting_list' , 'adr' , 'total_of_special_requests' ,
               # created in pipeline.py
               'arrival_month' , 'arrival_weekday' , 'arrival_year' , 'is_weekend_arrival' ,
               'total_children' , 'is_family' , 'total_guests' , 'total_nights' ,
               'total_price' , 'cancel_ratio' , 'has_agent']

FEATURE_COLUMNS = CAT_COLUMNS + NUM_COLUMNS

# best settings from the grid search
MODEL_PARAMS = {'n_estimators' : 300 , 'max_depth' : 8 , 'learning_rate' : 0.1 ,
                'random_state' : RANDOM_STATE , 'n_jobs' : -1 , 'eval_metric' : 'logloss'}

PARAM_GRID = {'model__n_estimators' : [100 , 300] ,
              'model__max_depth' : [4 , 6 , 8] ,
              'model__learning_rate' : [0.05 , 0.1]}

# the risk cut points are only a starting guess, the hotel should pick its own
RISK_BINS = [0 , 0.3 , 0.6 , 1]
RISK_LABELS = ['low' , 'medium' , 'high']
