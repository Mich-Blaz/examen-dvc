import pandas as pd
import numpy as np
from pathlib import Path
import logging
import joblib
from sklearn.preprocessing import StandardScaler

from examen_dvc.config.settings import load_config

def save_dataframes(X_train, X_test, output_folderpath_data):
    Path(output_folderpath_data).mkdir(exist_ok = True)
    # Save dataframes to their respective output file paths
    for file, filename in zip([X_train, X_test], ['X_train_scaled', 'X_test_scaled']):
        output_filepath = output_folderpath_data / f'{filename}.csv'
        file.to_csv(output_filepath, index=False)

def save_model(scaler, output_folderpath_model):
    Path(output_folderpath_model).mkdir(exist_ok = True)
    model_filename = output_folderpath_model / 'scaler.joblib'
    joblib.dump(scaler, model_filename)

def process_data(input_raw_file: Path):
    xtrain = pd.read_csv(input_raw_file / "X_train.csv")
    xtest = pd.read_csv(input_raw_file / "X_test.csv")
    scaler = StandardScaler().set_output(transform="pandas")
    X_train_scaled = scaler.fit_transform(xtrain)
    X_test_scaled = scaler.transform(xtest)
    return X_train_scaled,X_test_scaled,scaler


def main(input_raw_file: Path,
        output_folderpath_model: Path,
        output_folderpath_data: Path):
    logger = logging.getLogger(__name__)
    logger.info('Build scaler on training set')
    X_train_scaled,X_test_scaled,scaler = process_data(input_raw_file)
    logger.info(f'Scaler built and X_train/X_test sclaed!')
    save_dataframes(X_train_scaled, X_test_scaled, output_folderpath_data)
    logger.info(f'X_traintest_scaled saved at {str(output_folderpath_data)}!')
    save_model(scaler,output_folderpath_model)
    logger.info(f'Scaler saved at {str(output_folderpath_model)}!')



if __name__ == '__main__':
    config = load_config()
    FOLDER_SPLIT_DATA = Path(config.path_preprocessed_data) 
    TARGET_PATH_DATA = Path(config.path_preprocessed_data)
    TARGET_PATH_MODEL = Path(config.path_model)
    log_fmt = '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    logging.basicConfig(level=logging.INFO, format=log_fmt)
    main(FOLDER_SPLIT_DATA,TARGET_PATH_MODEL,TARGET_PATH_DATA)