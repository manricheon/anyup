
import torch
import os

# Set torch hub directory to the ckpt directory
os.environ['TORCH_HOME'] = 'ckpt'

print("Downloading 'anyup' model...")
torch.hub.load('wimmerth/anyup', 'anyup', trust_repo=True)
print("Downloading 'anyup_multi_backbone' model...")
torch.hub.load('wimmerth/anyup', 'anyup_multi_backbone', trust_repo=True)
print("All models downloaded.")
