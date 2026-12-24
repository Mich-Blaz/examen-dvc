import requests
import os
import logging
from pathlib import Path
from examen_dvc.config.settings import load_config

def import_raw_data(raw_data_relative_path, 
                    filename,
                    bucket_file_url):
    object_url = bucket_file_url
    path_output = Path(raw_data_relative_path)
    path_output.mkdir(exist_ok = True)
    output_file = os.path.join(raw_data_relative_path, filename)
    print(f'downloading {Path(object_url).name} as {os.path.basename(output_file)}')
    response = requests.get(object_url)
    if response.status_code == 200:
        # Process the response content as needed
        content = response.text
        text_file = open(output_file, "wb")
        text_file.write(content.encode('utf-8'))
        text_file.close()
    else:
        print(f'Error accessing the object {input_file}:', response.status_code)
                
def main(raw_data_relative_path="./data/raw_data", 
        filename = "raw.csv",
        bucket_file_url= "https://datascientest-mlops.s3.eu-west-1.amazonaws.com/mlops_dvc_fr/raw.csv"          
        ):
    """ Upload data from AWS s3 in ./data/raw_data
    """
    import_raw_data(raw_data_relative_path, filename, bucket_file_url)
    logger = logging.getLogger(__name__)
    logger.info('making raw data set')


if __name__ == '__main__':
    log_fmt = '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    logging.basicConfig(level=logging.INFO, format=log_fmt)
    config = load_config()
    main(raw_data_relative_path = config.path_raw_data,
        bucket_file_url = config.bucket_file_url)