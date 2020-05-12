# ##### NVIDIA / CUDA #####

# # GPU status
nvidia-smi
watch -n 1 nvidia-smi

# # GPU utilization per process
nvidia-smi pmon -s u -d 1

# # Restrict visible GPUs
CUDA_VISIBLE_DEVICES=0,1 python train.py
CUDA_VISIBLE_DEVICES="" python train.py

# # Check versions
nvcc --version
cat /usr/local/cuda/version.txt
cat /usr/include/cudnn_version.h | grep CUDNN_MAJOR -A 2

# # Query GPU memory
nvidia-smi --query-gpu=memory.total,memory.used,memory.free --format=csv

# # Set exclusive process compute mode
sudo nvidia-smi -c 3

# # Multi-GPU (PyTorch 1.9+)
torchrun --nproc_per_node=4 train.py

# # Monitor GPU memory
gpustat --watch
