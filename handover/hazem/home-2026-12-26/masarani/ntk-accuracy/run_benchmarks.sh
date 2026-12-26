#!/bin/bash

# Activate the conda environment
cd /home/adutt/masarani/ntk-accuracy
source $(conda info --base)/etc/profile.d/conda.sh
conda activate falcon-gpu


# Run the second Python command after the first finishes
python benchmark.py --checkpoint checkpoint32.pkl --outputs output32.pkl --dtype float32

# Activate the conda environment
cd /home/adutt/masarani/ntk-accuracy
source $(conda info --base)/etc/profile.d/conda.sh
conda activate falcon-gpu

# Run the first Python command
python benchmark.py --checkpoint checkpoint16.pkl --outputs output16.pkl --dtype float16