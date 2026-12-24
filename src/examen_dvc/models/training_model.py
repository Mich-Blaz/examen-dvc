import pandas as pd
import numpy as np
from pathlib import Path
import logging
import pickle
from sklearn.ensemble import HistGradientBoostingRegressor
import joblib

from examen_dvc.config.settings import load_config

def save_best_model(model,path_model):
    path_model.mkdir(exist_ok = True)
    joblib.dump(model,path_model / "best_model.joblib") # pour suivre l'énoncé mais je l'aurais téléchargé en json perso

def load_best_params(path_model_params : Path):
    bp = joblib.load(path_model_params / "best_params.pkl")
    return bp

def train(input_raw_folder: Path,
                    seed: int,
                    params_best_model : dict):
    xtrain = pd.read_csv(input_raw_folder / "X_train_scaled.csv")
    ytrain = pd.read_csv(input_raw_folder / "y_train.csv")
    params = {"random_state":seed} | params_best_model
    model = HistGradientBoostingRegressor(**params)
    model.fit(xtrain,ytrain.squeeze())
    return model


def main(input_raw_folder: Path,
        seed: int,
        output_folderpath_model: Path):
    logger = logging.getLogger(__name__)
    params = load_best_params(output_folderpath_model)
    logger.info('Launch gridsearch')
    model = train(input_raw_folder,seed,params)
    logger.info(f'model trained !')
    save_best_model(model,output_folderpath_model)
    logger.info(f'Best_params saved at {output_folderpath_model}')




if __name__ == '__main__':
    config = load_config()
    FOLDER_DATA = Path(config.path_preprocessed_data) 
    SEED = config.seed 
    TARGET_PATH_PARAMS = Path(config.path_model)
    log_fmt = '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    logging.basicConfig(level=logging.INFO, format=log_fmt)
    main(FOLDER_DATA,SEED,TARGET_PATH_PARAMS)