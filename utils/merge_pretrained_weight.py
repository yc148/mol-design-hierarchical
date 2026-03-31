import torch
import os
import logging

logger = logging.getLogger(__name__)

# Explicitly define paths here for easy modification
ATOM_WEIGHT_PATH = "/mnt/fs_mol/wyc/inverse_design/weights/mol_pre_no_h_220816.pt" # Example path, please update
FG_WEIGHT_PATH = "/mnt/fs_mol/wyc/inverse_design/cg_weights/checkpoints_cg_pretrain_v4/checkpoint_last.pt" # Example path, please update
OUTPUT_PATH = "/mnt/fs_mol/wyc/inverse_design/weights/merged_weight_v0_3.pt"

def merge_weights(atom_weight_path, fg_weight_path, output_path):
    logger.info(f"Loading atom weights from {atom_weight_path}")
    atom_state = torch.load(atom_weight_path, map_location="cpu")
    
    logger.info(f"Loading FG weights from {fg_weight_path}")
    fg_state = torch.load(fg_weight_path, map_location="cpu")
    
    new_state_dict = {}
    
    # Keys to exclude (heads that will be retrained)
    EXCLUDE_PREFIXES = ["lm_head", "dist_head", "classification_heads"]

    def is_excluded(key):
        for prefix in EXCLUDE_PREFIXES:
            if key.startswith(prefix):
                return True
        return False
    
    # Process Atom Weights
    if 'model' in atom_state:
        atom_model_state = atom_state['model']
    else:
        atom_model_state = atom_state
        
    for k, v in atom_model_state.items():
        if is_excluded(k):
            continue
        new_state_dict[k] = v
        
    # Process FG Weights
    if 'model' in fg_state:
        fg_model_state = fg_state['model']
    else:
        fg_model_state = fg_state
        
    for k, v in fg_model_state.items():
        if is_excluded(k):
            continue
        new_state_dict[k] = v
        
    merged_checkpoint = {
        'model': new_state_dict,
        'args': atom_state.get('args', None),
        'cfg': atom_state.get('cfg', None), 
    }
    
    logger.info(f"Saving merged weights to {output_path}")
    torch.save(merged_checkpoint, output_path)
    logger.info("Done.")

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    
    if not os.path.exists(ATOM_WEIGHT_PATH):
        logger.warning(f"Atom weight not found: {ATOM_WEIGHT_PATH}. Please update the path in the script.")
    
    if not os.path.exists(FG_WEIGHT_PATH):
        logger.warning(f"FG weight not found: {FG_WEIGHT_PATH}. Please update the path in the script.")
        
    if os.path.exists(ATOM_WEIGHT_PATH) and os.path.exists(FG_WEIGHT_PATH):
        merge_weights(ATOM_WEIGHT_PATH, FG_WEIGHT_PATH, OUTPUT_PATH)
    else:
        logger.error("Cannot proceed without valid weight files.")
