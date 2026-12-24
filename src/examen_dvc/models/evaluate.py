import pandas as pd
import numpy as np
from pathlib import Path
import logging
import json
import pickle
from sklearn.metrics import (mean_squared_error,
                            mean_absolute_error,
                            r2_score)
import joblib

from examen_dvc.config.settings import load_config

def save_metrics(metrics,path_metric):
    path_metric.mkdir(exist_ok = True)
    (path_metric / "metrics.json").write_text(json.dumps(metrics))

def save_prediction(y_pred , path_data = Path('data')):
    pd.Series(y_pred,name='predictions!').to_csv(path_data / "predictions.csv")

def load_model(path_model : Path):
    bm = joblib.load(path_model / "best_model.joblib")
    return bm
# On a pas besoin du scaler comme les données sont déjà scalé ! 
 
def evaluate(input_raw_folder: Path,
             bm):
    xtest = pd.read_csv(input_raw_folder / "X_test_scaled.csv")
    ytest = pd.read_csv(input_raw_folder / "y_test.csv").squeeze()
    ypred = bm.predict(xtest)
    ms = {}
    for m,s in zip(["MSE","MAE",'R2'],[mean_squared_error,mean_absolute_error,r2_score]) :
        ms[m] = s(ytest,ypred)
    return ypred, ms


def main(input_raw_folder: Path,
        output_folderpath_model: Path,
        output_folderpath_metrics: Path):
    logger = logging.getLogger(__name__)
    model = load_model(output_folderpath_model)
    logger.info('Launch eval')
    ypred,ms = evaluate(input_raw_folder,model)
    logger.info(f'model evaluated !')
    save_prediction(ypred)
    save_metrics(ms,output_folderpath_metrics)
    logger.info(f'metrics and ypred saved')




if __name__ == '__main__':
    config = load_config()
    FOLDER_DATA = Path(config.path_preprocessed_data) 
    TARGET_PATH_MODEL = Path(config.path_model)
    TARGET_PATH_METRICS = Path(config.path_metrics)
    log_fmt = '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    logging.basicConfig(level=logging.INFO, format=log_fmt)
    main(FOLDER_DATA,TARGET_PATH_MODEL,TARGET_PATH_METRICS)



# from sklearn.pipeline import Pipeline

# pipeline = Pipeline([
#     ("scaler", scaler_deja_entraine),
#     ("model", modele_deja_entraine),
# ])