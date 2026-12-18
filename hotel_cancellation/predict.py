"""Predict the cancel probability of new bookings.

From the command line:
    python -m hotel_cancellation.predict --input examples/sample_bookings.csv

From Python:
    from hotel_cancellation.predict import load_model , predict_bookings
    result = predict_bookings(load_model() , bookings)
"""

import argparse

import joblib
import pandas as pd

from hotel_cancellation import config


def load_model(path = config.MODEL_PATH):
    try:
        return joblib.load(path)
    except FileNotFoundError:
        raise FileNotFoundError(f'{path} not found. Train the model first: python -m hotel_cancellation.train')


def predict_bookings(model , bookings , threshold = 0.5):
    """Return a copy of the bookings with cancel_probability, predicted_cancel and risk_level."""
    probability = model.predict_proba(bookings)[: , 1]

    result = bookings.copy()
    result['cancel_probability'] = probability.round(4)
    result['predicted_cancel'] = (probability >= threshold).astype(int)
    result['risk_level'] = pd.cut(probability , bins = config.RISK_BINS , labels = config.RISK_LABELS , include_lowest = True)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--input' , required = True , help = 'csv file with the raw bookings')
    parser.add_argument('--output' , default = 'predictions.csv')
    parser.add_argument('--threshold' , type = float , default = 0.5)
    args = parser.parse_args()

    result = predict_bookings(load_model() , pd.read_csv(args.input) , args.threshold)
    result.to_csv(args.output , index = False)
    print(result[['cancel_probability' , 'predicted_cancel' , 'risk_level']].head(10).to_string(index = False))
    print(f'saved {len(result)} predictions to {args.output}')


if __name__ == '__main__':
    main()
