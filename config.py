from pathlib import Path

def get_config():
    return {
        "batch_size": 32,
        "num_epochs": 10,
        "lr": 10**-4,
        "seq_len": 150,
        "d_model": 512,
        "d_ff": 2048,
        "num_heads": 8,
        "num_layers": 6,
        "dropout": 0.1,
        "dataset_size": 80000,
        "datasource": "cfilt/iitb-english-hindi",
        "lang_src": "en",
        "lang_tgt": "hi",
        "model_folder": "weights",
        "model_basename": "tmodel_",
        "preload": "latest",
        "tokenizer_file": "tokenizer_{0}.json",
        "experiment_name": "runs/tmodel"
    }

def get_weights_file_path(config, epoch: str):
    model_folder = f"{config['model_folder']}"
    model_filename = f"{config['model_basename']}{epoch}.pt"
    return str(Path('.') / model_folder / model_filename)

def latest_weights_file_path(config):
    model_folder = f"{config['model_folder']}"
    model_filename = f"{config['model_basename']}*"
    weights_files = list(Path('.').glob(f"{model_folder}/{model_filename}"))
    if len(weights_files) == 0:
        return None
    weights_files.sort()
    return str(weights_files[-1])
