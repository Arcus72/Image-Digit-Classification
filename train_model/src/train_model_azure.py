import os
from pathlib import Path
from azure.ai.ml import MLClient, command, Input, Output
from azure.ai.ml.entities import Data, Environment
from azure.ai.ml.constants import AssetTypes
from azure.core.exceptions import ResourceNotFoundError
from azure.identity import DefaultAzureCredential
from dotenv import load_dotenv
from azure.ai.ml.sweep import (
    Choice,
    Uniform,
)

# ======================================
# Azure Config
# ======================================
load_dotenv()
SUBSCRIPTION_ID = os.getenv("SUBSCRIPTION_ID")
RESOURCE_GROUP = os.getenv("RESOURCE_GROUP")
WORKSPACE_NAME = os.getenv("WORKSPACE_NAME")
COMPUTE_CLUSTER = os.getenv("COMPUTE_CLUSTER")


DATA_NAME = "train_mnist"
FILE_NAME = DATA_NAME + ".csv"
DATA_VERSION = "1"

LOCAL_CSV_PATH = f"./data/{FILE_NAME}"

ml_client = MLClient(
    credential=DefaultAzureCredential(),
    subscription_id=SUBSCRIPTION_ID,
    resource_group_name=RESOURCE_GROUP,
    workspace_name=WORKSPACE_NAME,
)

# ======================================
# UPLOADING DATA TO BLOB STORAGE
# ======================================
try:
    registered_data = ml_client.data.get(name=DATA_NAME, version=DATA_VERSION)
    # registered_data.name \ registered_data.version
    print(f"Is file uploaded: True")
except ResourceNotFoundError:
    print(f"Is file uploaded: False")
    print("Uploading...")
    mnist_data = Data(
        path=LOCAL_CSV_PATH,
        type=AssetTypes.URI_FILE,
        name=DATA_NAME,
        version=DATA_VERSION,
        description="MNIST CSV dataset",
    )
    registered_data = ml_client.data.create_or_update(mnist_data)
    print(f"Is file uploaded: True")

# ======================================
# CREATING DOCKER ENVIRONMENT
# ======================================
env = Environment(
    name="mnist-conda-env",
    image="mcr.microsoft.com/azureml/openmpi4.1.0-ubuntu22.04:latest",
    conda_file="./src/trainer/conda.yml",
)

# ======================================
# DEFINE BASE COMMAND & SWEEP JOB
# ======================================
base_command_job = command(
    code="./src/trainer",
    command=(
        "python train.py "
        "--data_path ${{inputs.mnist_csv}} "
        "--output_dir ${{outputs.model_output}} "
        "--num_conv_layers ${{inputs.num_conv_layers}} "
        "--filters ${{inputs.filters}} "
        "--kernel_size ${{inputs.kernel_size}} "
        "--conv_dropout ${{inputs.conv_dropout}} "
        "--dense_units ${{inputs.dense_units}} "
        "--dense_dropout ${{inputs.dense_dropout}} "
        "--lr ${{inputs.lr}} "
        "--batch_size ${{inputs.batch_size}} "
        "--epochs ${{inputs.epochs}} "
        "--optimizer ${{inputs.optimizer}}"
    ),
    inputs={
        "mnist_csv": Input(type=AssetTypes.URI_FILE, path=registered_data.id),
        "num_conv_layers": 2,
        "filters": 32,
        "kernel_size": 3,
        "conv_dropout": 0.2,
        "dense_units": 128,
        "dense_dropout": 0.3,
        "lr": 1e-3,
        "batch_size": 32,
        "epochs": 50,
        "optimizer": "adam",
    },
    outputs={
        "model_output": Output(type=AssetTypes.URI_FOLDER),
    },
    environment=env,
    compute=COMPUTE_CLUSTER,
    display_name="mnist-cnn-sweep-run",
)

sweep_job = base_command_job(
    num_conv_layers=Choice(values=[1, 2]),
    filters=Choice(values=[32, 48, 64]),
    kernel_size=Choice(values=[3, 5]),
    conv_dropout=Choice(values=[0.1, 0.2, 0.3]),
    dense_units=Choice(values=[64, 128, 192]),
    dense_dropout=Uniform(min_value=0.2, max_value=0.5),
    lr=Choice(values=[1e-4, 5e-4, 1e-3, 5e-3, 1e-2]),
    batch_size=Choice(values=[16, 32, 64, 128]),
    optimizer=Choice(values=["adam", "sgd"]),
).sweep(
    compute=COMPUTE_CLUSTER,
    sampling_algorithm="bayesian",
    primary_metric="val_accuracy",
    goal="Maximize",
)

sweep_job.set_limits(
    max_total_trials=20,
    max_concurrent_trials=4,
)

# ======================================
# CREATE JOB
# ======================================
returned_sweep_job = ml_client.jobs.create_or_update(sweep_job)
print(f"Sweep job submitted. Studio URL: {returned_sweep_job.studio_url}")
