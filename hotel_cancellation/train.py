"""Train, tune and test the model, then save it.

Run it from the project folder:
    python -m hotel_cancellation.train
    python -m hotel_cancellation.train --skip-tuning    (uses the saved best settings, faster)
"""

import argparse
import json

import joblib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import ConfusionMatrixDisplay , accuracy_score , f1_score , precision_score , recall_score , roc_auc_score
from sklearn.model_selection import GridSearchCV

from hotel_cancellation import config
from hotel_cancellation.data import clean_data , load_data , split_data
from hotel_cancellation.pipeline import build_pipeline

XGBOOST_DEFAULTS = {'n_estimators' : 100 , 'max_depth' : 6 , 'learning_rate' : 0.3}


def evaluate(model , X , y):
    pred = model.predict(X)
    return {'accuracy' : accuracy_score(y , pred) ,
            'precision' : precision_score(y , pred) ,
            'recall' : recall_score(y , pred) ,
            'f1' : f1_score(y , pred) ,
            'roc_auc' : roc_auc_score(y , model.predict_proba(X)[: , 1])}


def save_plots(model , X_test , y_test):
    fig , ax = plt.subplots(figsize = (6 , 4.5))
    ConfusionMatrixDisplay.from_predictions(y_test , model.predict(X_test) , display_labels = ['Kept' , 'Canceled'] , cmap = 'Blues' , colorbar = False , ax = ax)
    plt.title('Confusion matrix (test set)')
    plt.savefig(config.REPORTS_DIR / 'confusion_matrix.png' , dpi = 150 , bbox_inches = 'tight')
    plt.close()

    names = model.named_steps['encoding'].get_feature_names_out()
    importance = pd.Series(model.named_steps['model'].feature_importances_ , index = names).sort_values()
    importance.tail(10).plot(kind = 'barh' , color = '#0F766E' , figsize = (6 , 4.5))
    plt.title('Top 10 features')
    plt.savefig(config.REPORTS_DIR / 'feature_importance.png' , dpi = 150 , bbox_inches = 'tight')
    plt.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data' , default = config.DATA_PATH)
    parser.add_argument('--skip-tuning' , action = 'store_true')
    args = parser.parse_args()

    df = clean_data(load_data(args.data))
    X_train , X_val , X_test , y_train , y_val , y_test = split_data(df)
    print(f'rows after cleaning : {len(df)}')
    print(f'train {len(X_train)} , validation {len(X_val)} , test {len(X_test)}')

    # xgboost with its default settings, to compare with the tuned model
    default_model = build_pipeline(XGBOOST_DEFAULTS).fit(X_train , y_train)
    before = evaluate(default_model , X_val , y_val)
    print(f"default xgboost, validation f1 : {before['f1']:.3f}")

    if args.skip_tuning:
        model = build_pipeline().fit(X_train , y_train)
        best_params = {k : config.MODEL_PARAMS[k] for k in XGBOOST_DEFAULTS}
    else:
        print('tuning, this takes a minute or two...')
        grid = GridSearchCV(build_pipeline() , config.PARAM_GRID , scoring = 'f1' , cv = 3)
        grid.fit(X_train , y_train)
        model = grid.best_estimator_
        best_params = {k.replace('model__' , '') : v for k , v in grid.best_params_.items()}
        print(f'best settings : {best_params}')

    results = {'rows' : {'clean' : len(df) , 'train' : len(X_train) , 'validation' : len(X_val) , 'test' : len(X_test)} ,
               'cancellation_rate' : round(float(df[config.TARGET].mean()) , 4) ,
               'best_params' : best_params ,
               'validation_default_xgboost' : before ,
               'validation_tuned' : evaluate(model , X_val , y_val) ,
               'test' : evaluate(model , X_test , y_test)}
    print(f"tuned, validation f1 : {results['validation_tuned']['f1']:.3f}")
    print(f"final, test f1 : {results['test']['f1']:.3f}")

    config.MODEL_PATH.parent.mkdir(exist_ok = True)
    config.REPORTS_DIR.mkdir(exist_ok = True)
    joblib.dump(model , config.MODEL_PATH)
    (config.REPORTS_DIR / 'metrics.json').write_text(json.dumps(results , indent = 2))
    save_plots(model , X_test , y_test)
    print(f'saved the model to {config.MODEL_PATH} and the results to {config.REPORTS_DIR}/')


if __name__ == '__main__':
    main()
