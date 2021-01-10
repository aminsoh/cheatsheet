# ##### Conda #####

conda create -n myenv python=3.8 -y
conda activate myenv

conda env create -f environment.yml
conda env export --from-history > environment.yml
conda env list
conda env remove -n myenv
conda clean --all -y

# ##### pip #####

pip install 'torch>=1.9.0,<2.0'
pip install 'transformers==4.12.0'
pip install -r requirements.txt
pip freeze > requirements.txt
pip install -e .

# install specific CUDA torch
pip install torch==1.9.0+cu111 torchvision==0.10.0+cu111 \
    -f https://download.pytorch.org/whl/torch_stable.html

# ##### venv #####

python -m venv .venv
source .venv/bin/activate
pip list
pip show torch
