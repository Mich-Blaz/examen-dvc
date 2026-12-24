import pandas as pd
import numpy as np
from pathlib import Path
import logging

from examen_dvc.config.settings import load_config

def save_dataframes(X_train, X_test, y_train, y_test, output_folderpath):
    # Save dataframes to their respective output file paths
    output_folderpath.mkdir(exist_ok = True)
    for file, filename in zip([X_train, X_test, y_train, y_test], ['X_train', 'X_test', 'y_train', 'y_test']):
        output_filepath = output_folderpath / f'{filename}.csv'
        file.to_csv(output_filepath, index=False)

def transform_df_to_X_y(df):
    X = df.drop(["date","silica_concentrate"],axis=1)
    y = df.silica_concentrate 
    return X,y,X.shape[0]

def prepare_data(input_raw_file: Path,
                date_split: str,
                output_folderpath: Path):
    df = pd.read_csv(input_raw_file)
    total_size = df.shape[0]
    df.date = pd.to_datetime(df.date)
    mask = pd.to_datetime(date_split)
    dtrain = df[df.date<=mask].reset_index(drop=True)
    dtest = df[df.date>mask].reset_index(drop=True)
    X_train, y_train, train_size = transform_df_to_X_y(dtrain)
    X_test, y_test, test_size = transform_df_to_X_y(dtest)

    return X_train,X_test, y_train, y_test ,total_size ,train_size, test_size


def main(input_raw_file: Path,
        date_split: str,
        output_folderpath: Path):
    logger = logging.getLogger(__name__)
    logger.info('Build dataset before training phase')
    X_train,X_test, y_train, y_test ,total_size,train_size, test_size = prepare_data(input_raw_file,
                                                                        date_split,
                                                                        output_folderpath)
    logger.info(f'Train size : {100*train_size/total_size:.2f}% Test size {100*test_size/total_size:.2f}% - Total rows : {total_size}')
    save_dataframes(X_train, X_test, y_train, y_test, output_folderpath)
    logger.info('datasets saved ! ')



if __name__ == '__main__':
    config = load_config()
    FILE_RAW = Path(config.path_raw_data) / "raw.csv"
    TARGET_PATH = Path(config.path_preprocessed_data)
    log_fmt = '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    logging.basicConfig(level=logging.INFO, format=log_fmt)
    main(FILE_RAW,config.day_split_traintest,TARGET_PATH)