import argparse
import copy
import logging
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import torch

logger = logging.getLogger(__name__)


SUPPORTED_DIRECT_REMAP_KEYS = (
    "embed_tokens.weight",
    "lm_head.weight",
    "lm_head.bias",
)
SUPPORTED_EDGE_REMAP_KEYS = (
    "gbf.mul.weight",
    "gbf.bias.weight",
)
MASK_TOKEN = "[MASK]"
UNK_TOKEN = "[UNK]"


def read_dict_tokens(dict_path: str) -> List[str]:
    """Read a txt dictionary file.

    Supports both:
    1. one token per line
    2. '<token> <count>' per line
    """
    tokens: List[str] = []
    with open(dict_path, "r", encoding="utf-8") as f:
        for line in f:
            stripped = line.strip()
            if not stripped:
                continue
            token = stripped.split()[0]
            tokens.append(token)
    return tokens


def ensure_mask_token(tokens: Sequence[str]) -> List[str]:
    result = list(tokens)
    if MASK_TOKEN not in result:
        result.append(MASK_TOKEN)
    return result


def infer_source_vocab_size(model_state: Dict[str, torch.Tensor]) -> int:
    if "embed_tokens.weight" in model_state:
        return int(model_state["embed_tokens.weight"].size(0))
    raise KeyError("checkpoint model state does not contain embed_tokens.weight")


def maybe_append_mask_for_source(tokens: Sequence[str], expected_vocab_size: int) -> List[str]:
    result = list(tokens)
    if len(result) == expected_vocab_size:
        return result
    if MASK_TOKEN not in result and len(result) + 1 == expected_vocab_size:
        result.append(MASK_TOKEN)
        return result
    raise ValueError(
        f"source dictionary token count ({len(result)}) does not match checkpoint vocab size "
        f"({expected_vocab_size}) even after considering {MASK_TOKEN}"
    )


def build_index_map(source_tokens: Sequence[str], target_tokens: Sequence[str]) -> Tuple[Dict[str, int], List[str]]:
    source_index = {token: idx for idx, token in enumerate(source_tokens)}
    missing = [token for token in target_tokens if token not in source_index]
    return source_index, missing


def remap_vocab_tensor(
    tensor: torch.Tensor,
    source_index: Dict[str, int],
    target_tokens: Sequence[str],
    fallback_source_idx: int,
) -> torch.Tensor:
    new_shape = (len(target_tokens),) + tuple(tensor.shape[1:])
    remapped = tensor.new_zeros(new_shape)
    for new_idx, token in enumerate(target_tokens):
        old_idx = source_index.get(token, fallback_source_idx)
        remapped[new_idx].copy_(tensor[old_idx])
    return remapped


def remap_edge_tensor(
    tensor: torch.Tensor,
    source_tokens: Sequence[str],
    target_tokens: Sequence[str],
    source_index: Dict[str, int],
    fallback_source_idx: int,
) -> torch.Tensor:
    source_vocab = len(source_tokens)
    target_vocab = len(target_tokens)
    expected_source_rows = source_vocab * source_vocab
    if tensor.size(0) != expected_source_rows:
        raise ValueError(
            f"edge tensor first dim mismatch: expected {expected_source_rows}, got {tensor.size(0)}"
        )

    new_shape = (target_vocab * target_vocab,) + tuple(tensor.shape[1:])
    remapped = tensor.new_zeros(new_shape)
    for new_i, tok_i in enumerate(target_tokens):
        old_i = source_index.get(tok_i, fallback_source_idx)
        for new_j, tok_j in enumerate(target_tokens):
            old_j = source_index.get(tok_j, fallback_source_idx)
            new_flat = new_i * target_vocab + new_j
            old_flat = old_i * source_vocab + old_j
            remapped[new_flat].copy_(tensor[old_flat])
    return remapped


def update_checkpoint_args(checkpoint: Dict, target_dict_path: str) -> None:
    args = checkpoint.get("args")
    if args is None:
        return

    target_dict = Path(target_dict_path).expanduser().resolve()
    if hasattr(args, "dict_name"):
        setattr(args, "dict_name", target_dict.name)
    if hasattr(args, "data"):
        setattr(args, "data", str(target_dict.parent))
    if hasattr(args, "task_name"):
        setattr(args, "task_name", "")
    if hasattr(args, "finetune_mol_model"):
        setattr(args, "finetune_mol_model", None)


def remap_checkpoint(
    input_checkpoint_path: str,
    source_dict_path: str,
    target_dict_path: str,
    output_checkpoint_path: str,
) -> Dict[str, object]:
    checkpoint = torch.load(input_checkpoint_path, map_location="cpu")
    model_state = checkpoint["model"] if "model" in checkpoint else checkpoint
    model_state = copy.deepcopy(model_state)

    source_tokens_raw = read_dict_tokens(source_dict_path)
    target_tokens_raw = read_dict_tokens(target_dict_path)

    source_vocab_size = infer_source_vocab_size(model_state)
    source_tokens = maybe_append_mask_for_source(source_tokens_raw, source_vocab_size)
    target_tokens = ensure_mask_token(target_tokens_raw)

    source_index, missing_tokens = build_index_map(source_tokens, target_tokens)
    fallback_source_idx = source_index.get(UNK_TOKEN, 0)

    logger.info("source vocab size after normalization: %d", len(source_tokens))
    logger.info("target vocab size after normalization: %d", len(target_tokens))
    logger.info("missing target tokens in source dict: %s", missing_tokens if missing_tokens else "<none>")

    remapped_keys: List[str] = []
    skipped_keys: List[str] = []

    for key, tensor in list(model_state.items()):
        if not isinstance(tensor, torch.Tensor):
            skipped_keys.append(key)
            continue

        if key in SUPPORTED_DIRECT_REMAP_KEYS:
            if tensor.size(0) != len(source_tokens):
                raise ValueError(
                    f"tensor {key} first dim mismatch: expected {len(source_tokens)}, got {tensor.size(0)}"
                )
            model_state[key] = remap_vocab_tensor(tensor, source_index, target_tokens, fallback_source_idx)
            remapped_keys.append(key)
        elif key in SUPPORTED_EDGE_REMAP_KEYS:
            model_state[key] = remap_edge_tensor(
                tensor,
                source_tokens,
                target_tokens,
                source_index,
                fallback_source_idx,
            )
            remapped_keys.append(key)

    if "model" in checkpoint:
        checkpoint["model"] = model_state
    else:
        checkpoint = model_state

    if isinstance(checkpoint, dict) and "model" in checkpoint:
        update_checkpoint_args(checkpoint, target_dict_path)

    output_path = Path(output_checkpoint_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(checkpoint, output_path)

    summary = {
        "output_checkpoint": str(output_path),
        "source_vocab_size": len(source_tokens),
        "target_vocab_size": len(target_tokens),
        "missing_tokens": missing_tokens,
        "remapped_keys": remapped_keys,
        "skipped_keys": skipped_keys,
    }
    return summary


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Remap vocab-dependent checkpoint weights from one atom dict to another and save a new checkpoint."
    )
    parser.add_argument("--input-checkpoint", required=True, help="Path to input checkpoint (.pt)")
    parser.add_argument("--source-dict", required=True, help="Path to source dict txt used by the input checkpoint")
    parser.add_argument("--target-dict", required=True, help="Path to target dict txt to remap into")
    parser.add_argument("--output-checkpoint", required=True, help="Path to output remapped checkpoint (.pt)")
    parser.add_argument("--log-level", default="INFO", choices=["DEBUG", "INFO", "WARNING", "ERROR"])
    return parser


def main() -> None:
    parser = build_argparser()
    args = parser.parse_args()

    logging.basicConfig(level=getattr(logging, args.log_level), format="%(levelname)s: %(message)s")
    summary = remap_checkpoint(
        input_checkpoint_path=args.input_checkpoint,
        source_dict_path=args.source_dict,
        target_dict_path=args.target_dict,
        output_checkpoint_path=args.output_checkpoint,
    )

    logger.info("saved remapped checkpoint to %s", summary["output_checkpoint"])
    logger.info("remapped keys: %s", summary["remapped_keys"])
    logger.info("missing tokens: %s", summary["missing_tokens"] if summary["missing_tokens"] else "<none>")


if __name__ == "__main__":
    main()
