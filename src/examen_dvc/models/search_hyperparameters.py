import pandas as pd
import numpy as np
from pathlib import Path
import logging
import pickle
from sklearn.model_selection import GridSearchCV,KFold
from sklearn.ensemble import RandomForestRegressor
import joblib

from examen_dvc.config.settings import load_config

def save_best_params(grid,path_pkl_model):
    path_pkl_model.mkdir(exist_ok = True)
    joblib.dump(grid.best_params_,path_pkl_model / "best_params.pkl") # pour suivre l'énoncé mais je l'aurais téléchargé en json perso


def train_gridsearch(input_raw_folder: Path,
                    seed: int,
                    n_cv:int):
    xtrain = pd.read_csv(input_raw_folder / "X_train_scaled.csv")
    ytrain = pd.read_csv(input_raw_folder / "y_train.csv").squeeze()
    parameters = {'n_estimators':[10,30,50,100,300], 'max_depth':[3,10]}
    model = RandomForestRegressor(random_state = seed)
    cv = KFold(n_splits=n_cv, shuffle=True, random_state=seed)
    grid = GridSearchCV(model,param_grid = parameters,cv = cv, scoring="neg_mean_squared_error")
    grid.fit(xtrain,ytrain)
    return grid


def main(input_raw_folder: Path,
        seed: int,
        n_cv: int,
        output_folderpath_model: Path):
    logger = logging.getLogger(__name__)
    logger.info('Launch gridsearch')
    grid = train_gridsearch(input_raw_folder,seed,n_cv)
    logger.info(f'Gridsearch done!')
    save_best_params(grid,output_folderpath_model)
    logger.info(f'Best_params saved at {output_folderpath_model}')




if __name__ == '__main__':
    config = load_config()
    FOLDER_DATA = Path(config.path_preprocessed_data) 
    SEED = config.seed 
    NB_N_FOLD = config.n_fold 
    TARGET_PATH_PARAMS = Path(config.path_model)
    log_fmt = '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    logging.basicConfig(level=logging.INFO, format=log_fmt)
    main(FOLDER_DATA,SEED,NB_N_FOLD,TARGET_PATH_PARAMS)