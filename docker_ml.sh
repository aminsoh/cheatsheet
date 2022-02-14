# ##### Docker for ML #####

# run with GPU (nvidia-docker2)
docker run --gpus all -it --rm \
    -v $(pwd)/data:/workspace/data \
    -v $(pwd)/models:/workspace/models \
    pytorch/pytorch:1.9.0-cuda11.1-cudnn8-runtime

# specific GPUs
docker run --gpus '"device=0,1"' -it pytorch/pytorch:1.9.0-cuda11.1-cudnn8-runtime

# jupyter in container
docker run --gpus all -it --rm -p 8888:8888 -v $(pwd):/workspace \
    pytorch/pytorch:1.9.0-cuda11.1-cudnn8-runtime \
    bash -c "pip install jupyter && jupyter notebook --ip=0.0.0.0 --allow-root --no-browser"

# TF serving
docker pull tensorflow/serving:latest-gpu
docker run --gpus all -p 8501:8501 \
    -v $(pwd)/saved_model:/models/my_model \
    -e MODEL_NAME=my_model \
    tensorflow/serving:latest-gpu

# check GPU inside container
docker run --gpus all --rm nvidia/cuda:11.1-base nvidia-smi

# compose: shm_size matters with DataLoader num_workers > 0
# shm_size: '8gb'
