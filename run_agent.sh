#!/bin/bash

# Always use absolute paths

# Optional but recommended for OpenVINO
export OMP_NUM_THREADS=8
export OPENVINO_DEVICE=GPU

cd $HOME/agents/ai_trend_agent

# Activate venv
source .venv/bin/activate

# Run agent
python main.py >> agent.log 2>&1