from lerobot.models.vla_jepa import VLAJEPAPolicy
from peft import LoraConfig, get_peft_model

cfg = TrainingConfig(
    policy=VLAJEPAPolicy.config(
        pretrained_path="lerobot/VLA-JEPA-Pretrain", # 2B base variant
        enable_world_model=True,                     # Activates JEPA forward planning dynamics
        use_gradient_checkpointing=True,
    ),
    dataset="lerobot/umi_kitchen_pick_and_place",
    batch_size=1,                                    # Scale down to avoid OOM
    device="cuda"
)

policy = VLAJEPAPolicy(cfg.policy)

# Explicitly freeze backbones and apply LoRA to keep it on a 4080
peft_config = LoraConfig(
    r=16, 
    lora_alpha=32, 
    target_modules=["q_proj", "v_proj", "dit_blocks"], 
    lora_dropout=0.05
)
policy.model = get_peft_model(policy.model, peft_config)
policy.model.print_trainable_parameters()
