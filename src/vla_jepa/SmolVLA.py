import torch
from lerobot.configs import TrainingConfig
from lerobot.models.smolvla import SmolVLAPolicy

cfg = TrainingConfig(
    policy=SmolVLAPolicy.config(
        pretrained_path="lerobot/smolvla-450m-base",
        use_gradient_checkpointing=True, 
        optimizer="adamw_8bit",          
    ),
    dataset="lerobot/umi_kitchen_pick_and_place",
    batch_size=8,                        
    device="cuda"
)

