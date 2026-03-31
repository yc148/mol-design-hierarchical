from typing import List, Tuple, Dict, Any, Optional
from dataclasses import dataclass, field
import multiprocessing 
import sys 
from pathlib import Path
# load unimol_spec & unimol_gen  
_THIS_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _THIS_DIR.parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import unimol 
import unimol_generation  
import unimol_generation.tasks
import unimol_generation.models
# load unicore  
import torch 
from unicore import checkpoint_utils, tasks, distributed_utils, utils 
from ase.data import chemical_symbols, atomic_numbers  # 转换为元素  
import numpy as np  
# dataset 处理工具 
from unicore.data import (
    Dictionary,
    NestedDictionaryDataset,
    LMDBDataset,
    RawLabelDataset,
    RawArrayDataset,
    # RawNumpyDataset,
    FromNumpyDataset,
    AppendTokenDataset,
    PrependTokenDataset,
    RightPadDataset,
    EpochShuffleDataset,
    TokenizeDataset,
    RightPadDataset2D,
    RawLabelDataset,
)

from unimol.data import (
    KeyDataset,
    #MaskPointsDataset,
    ConformerSampleDataset,
    DistanceDataset,
    #CMDataset,
    EdgeTypeDataset,
    PrependAndAppend2DDataset,
    RightPadDatasetCoord,
    #ConformerSamplePairDataset,
    RemoveHydrogenDataset,
    CroppingDataset,
    #NormalizeDataset,
)

from unimol_generation.data import (
    ToTorchDataset,
    RightPadDataset2D0,
    SymmetrizeEdgeDataset,
)
from unimol_generation.tasks.generation import (
    PrependAndAppendCoordsDataset,
    PrependAndAppendSquareMatrix,
    SparseToDenseMatrixDataset,
    ShiftDataset,
    Ensure1DDataset,
    TokenListToMaskDataset,
    StackDataset,
)
import torch.nn.functional as F

from scipy.signal import find_peaks, peak_widths
from scipy.interpolate import interp1d 

class NumpyDataset:
    ''' 简单的numpy数据集类，用于存储分子坐标和原子种类信息 给 graph former 使用
    支持批量处理多个分子
    '''
    def __init__(self, coords: List[np.ndarray], species: List[List[str]]):
        '''
        Args:
            coords: List of coordinate arrays, each shape [n_atoms, 3]
            species: List of species lists (atomic symbols like 'C', 'N', 'O' for each molecule)
        '''
        self.coords = coords
        self.species = species
        self.targets = np.arange(len(coords))  # dummy target  
    
    def __len__(self):
        return len(self.coords) 

    def __getitem__(self, idx):
        data = {
              'atoms': np.array(self.species[idx]),
              'coordinates': self.coords[idx][np.newaxis, ...],  # (1, n_atoms, 3) 保持 conformer 维度
              'target': float(self.targets[idx]),
          }
        return data   

class NumpyDataset_for_ARG:
    '''用于存储原子级和官能团级信息的数据集类，用于 Token_Predictor 预测 next token

    支持单个分子的数据存储和访问
    '''
    def __init__(self,
                 coords: np.ndarray,              # 原子坐标 [N, 3]
                 species: List[str],              # 原子符号
                 atom_features: np.ndarray,       # 锚点类型 [N]
                 bonds: List[Tuple],              # 稀疏键 [(i, j, type), ...]
                 cg_tokens: List[str],            # 官能团tokens
                 cg_coords: np.ndarray,           # 官能团坐标 [M, 3]
                 cg_edge_type: List[Tuple],       # 官能团边 [(i, j, type), ...]
                 funcgroup_feature: np.ndarray,   # 官能团特征 [M, D]
                 anchor_atom_index: np.ndarray,   # 锚点原子索引
                 anchor_fg_index: np.ndarray,     # 锚点官能团索引
                 candidate_token_ids: List[int],  # 候选token列表
                 spectrum_y: Optional[np.ndarray] = None):  # 目标光谱

        self.coords = coords
        self.species = species
        self.atom_features = atom_features
        self.bonds = bonds
        self.cg_tokens = cg_tokens
        self.cg_coords = cg_coords
        self.cg_edge_type = cg_edge_type
        self.funcgroup_feature = funcgroup_feature
        self.anchor_atom_index = anchor_atom_index
        self.anchor_fg_index = anchor_fg_index
        self.candidate_token_ids = candidate_token_ids
        self.spectrum_y = spectrum_y

    def __len__(self):
        return 1  # 单个分子

    def __getitem__(self, idx):
        # 处理 bonds 为稀疏格式 (rows, cols, vals)
        if self.bonds and len(self.bonds) > 0:
            rows = np.array([b[0] for b in self.bonds])
            cols = np.array([b[1] for b in self.bonds])
            vals = np.array([b[2] for b in self.bonds])
            bonds_sparse = (rows, cols, vals)
        else:
            bonds_sparse = None

        # 处理 cg_edge_type 为稀疏格式
        if self.cg_edge_type and len(self.cg_edge_type) > 0:
            cg_rows = np.array([e[0] for e in self.cg_edge_type])
            cg_cols = np.array([e[1] for e in self.cg_edge_type])
            cg_vals = np.array([e[2] for e in self.cg_edge_type])
            cg_edge_sparse = (cg_rows, cg_cols, cg_vals)
        else:
            cg_edge_sparse = None

        return {
            # Atom Stream
            'atoms': np.array(self.species),
            'coordinates': self.coords,
            'atom_feature': self.atom_features,
            'bonds': bonds_sparse,
            # CG Stream
            'cg_tokens': self.cg_tokens,
            'cg_coordinates': self.cg_coords,
            'cg_edge_type': cg_edge_sparse,
            'funcgroup_feature': self.funcgroup_feature,
            # Anchor Conditioning
            'anchor_atom_index': self.anchor_atom_index,
            'anchor_fg_index': self.anchor_fg_index,
            'next_donor_candidate_token_id': self.candidate_token_ids,
            # Optional
            'target_spectrum': self.spectrum_y,
        }


class NumpyDataset_for_ARG_Batch:
    """支持批量样本的数据集类，用于 Token_Predictor 批量预测

    与 NumpyDataset_for_ARG 不同，此类接受数据列表，支持多样本批处理
    """

    def __init__(self, data_list: List[Dict[str, Any]]):
        """
        Args:
            data_list: 单锚点数据字典列表，每个字典包含:
                - coordinates, atoms, atom_feature, bonds
                - cg_tokens, cg_coordinates, cg_edge_type, funcgroup_feature
                - anchor_atom_index (单个), anchor_fg_index (单个)
                - next_donor_candidate_token_id, target_spectrum (可选)
        """
        self.data_list = data_list

    def __len__(self):
        return len(self.data_list)

    def __getitem__(self, idx):
        data = self.data_list[idx]

        # 处理 bonds 为稀疏格式 (rows, cols, vals)
        bonds = data['bonds']
        if bonds and len(bonds) > 0:
            bonds_sparse = (
                np.array([b[0] for b in bonds]),
                np.array([b[1] for b in bonds]),
                np.array([b[2] for b in bonds])
            )
        else:
            bonds_sparse = None

        # 处理 cg_edge_type 为稀疏格式
        cg_edge = data['cg_edge_type']
        if cg_edge and len(cg_edge) > 0:
            cg_edge_sparse = (
                np.array([e[0] for e in cg_edge]),
                np.array([e[1] for e in cg_edge]),
                np.array([e[2] for e in cg_edge])
            )
        else:
            cg_edge_sparse = None

        return {
            # Atom Stream
            'atoms': np.array(data['atoms']),
            'coordinates': data['coordinates'],
            'atom_feature': data['atom_feature'],
            'bonds': bonds_sparse,
            # CG Stream
            'cg_tokens': data['cg_tokens'],
            'cg_coordinates': data['cg_coordinates'],
            'cg_edge_type': cg_edge_sparse,
            'funcgroup_feature': data['funcgroup_feature'],
            # Anchor Conditioning
            'anchor_atom_index': data['anchor_atom_index'],
            'anchor_fg_index': data['anchor_fg_index'],
            'next_donor_candidate_token_id': data.get('next_donor_candidate_token_id', []),
            # Optional
            'target_spectrum': data.get('target_spectrum'),
        }


DEFAULT_PROPERTY_SPECTRUM_MIN = 1.5
DEFAULT_PROPERTY_SPECTRUM_MAX = 10.0
DEFAULT_PROPERTY_SPECTRUM_POINTS = 181


def _get_checkpoint_arg(args, names, default=None):
    for name in names:
        if hasattr(args, name):
            value = getattr(args, name)
            if value is not None:
                return value
    return default


def _resolve_property_spectrum_config(args, spectrum_min=None, spectrum_max=None, interpolate_points=None):
    resolved_min = spectrum_min
    if resolved_min is None:
        resolved_min = _get_checkpoint_arg(
            args,
            ["spectrum_min", "spectrum_x_min", "property_spectrum_min", "reward_spectrum_min"],
            DEFAULT_PROPERTY_SPECTRUM_MIN,
        )

    resolved_max = spectrum_max
    if resolved_max is None:
        resolved_max = _get_checkpoint_arg(
            args,
            ["spectrum_max", "spectrum_x_max", "property_spectrum_max", "reward_spectrum_max"],
            DEFAULT_PROPERTY_SPECTRUM_MAX,
        )

    checkpoint_points = _get_checkpoint_arg(
        args,
        ["interpolate_points", "spectrum_points", "property_spectrum_points", "num_classes"],
        None,
    )
    if checkpoint_points is None:
        if interpolate_points is None:
            raise ValueError(
                "Property predictor checkpoint is missing spectrum dimension metadata; expected one of "
                "interpolate_points, spectrum_points, property_spectrum_points, or num_classes"
            )
        resolved_points = interpolate_points
    else:
        checkpoint_points = int(checkpoint_points)
        if interpolate_points is not None and int(interpolate_points) != checkpoint_points:
            raise ValueError(
                f"Property predictor spectrum dimension mismatch: checkpoint={checkpoint_points}, "
                f"requested={int(interpolate_points)}"
            )
        resolved_points = checkpoint_points

    resolved_points = max(int(resolved_points), 1)
    return float(resolved_min), float(resolved_max), resolved_points


def load_property_spectrum_config(model_pth: str, spectrum_min=None, spectrum_max=None, interpolate_points=None):
    state = checkpoint_utils.load_checkpoint_to_cpu(model_pth)
    args = state["args"]
    return _resolve_property_spectrum_config(
        args,
        spectrum_min=spectrum_min,
        spectrum_max=spectrum_max,
        interpolate_points=interpolate_points,
    )


def _prepare_checkpoint_args(
    args,
    dict_path: Optional[str] = None,
    pretrain_model_path: Optional[str] = None,
    clear_finetune_mol_model: bool = False,
):
    if getattr(args, "user_dir", None) is None:
        setattr(args, "user_dir", str(_REPO_ROOT))

    if dict_path:
        resolved_dict_path = Path(dict_path).expanduser().resolve()
        setattr(args, "data", str(resolved_dict_path.parent))
        setattr(args, "task_name", "")
        setattr(args, "dict_name", resolved_dict_path.name)

    if clear_finetune_mol_model:
        setattr(args, "finetune_mol_model", None)

    if pretrain_model_path:
        resolved_pretrain_model_path = Path(pretrain_model_path).expanduser().resolve()
        setattr(args, "finetune_mol_model", str(resolved_pretrain_model_path))

    try:
        utils.import_user_module(args)
    except Exception:
        pass

    return args


# ==========================
# Predictor 接口类（实际实现在外部）
# ==========================
class Property_Predictor(object):
    ###############################
    # 调用模型预测分子光谱性质等
    ###############################
    def __init__(self, model_pth: str, use_cuda: bool = True, use_fp16: bool = False,
                 dictionary: Dictionary = None, mean=0.0, std=1.0,
                 dict_path: Optional[str] = None,
                 pretrain_model_path: Optional[str] = None,
                 spectrum_min: Optional[float] = None, spectrum_max: Optional[float] = None,
                 interpolate_points: Optional[int] = None):
        '''加载预训练的 unimol_spec 模型

        Args:
            model_pth: Path to model checkpoint
            use_cuda: Use CUDA for inference
            use_fp16: Use FP16 precision
            dictionary: Token dictionary (if None, use task.dictionary)
            mean: Normalization mean (can be overridden by task.mean)
            std: Normalization std (can be overridden by task.std)
            dict_path: Explicit atom dictionary path used to override checkpoint-internal task dictionary settings
            pretrain_model_path: Explicit backbone/pretrain checkpoint path; if None, do not use checkpoint-internal finetune_mol_model path
            spectrum_min: Minimum wavelength/energy of spectrum
            spectrum_max: Maximum wavelength/energy of spectrum
            interpolate_points: Number of points for spectrum interpolation
        '''
        # Load checkpoint
        state = checkpoint_utils.load_checkpoint_to_cpu(model_pth)
        self.args = _prepare_checkpoint_args(
            state['args'],
            dict_path=dict_path,
            pretrain_model_path=pretrain_model_path,
            clear_finetune_mol_model=True,
        )

        # Setup task
        self.task = tasks.setup_task(self.args)

        # Build model
        model = self.task.build_model(self.args)
        model.load_state_dict(state['model'], strict=False)
        self.model = model

        # Store configuration
        self.use_cuda = bool(use_cuda and torch.cuda.is_available())
        self.use_fp16 = use_fp16

        # Move model to device and set precision
        if self.use_cuda:
            self.model.cuda()
        if use_fp16:
            self.model.half()

        # Set model to eval mode
        self.model.eval()

        # Use dictionary from task if not provided
        self.dictionary = dictionary if dictionary is not None else self.task.dictionary

        # Store normalization parameters (can be overridden by task.mean/task.std)
        self.mean = mean
        self.std = std

        self.seed = 42  # 固定随机种子
        self.max_atoms = getattr(self.args, 'max_atoms', 512)

        # 光谱范围
        self.spectrum_min, self.spectrum_max, self.interpolate_points = _resolve_property_spectrum_config(
            self.args,
            spectrum_min=spectrum_min,
            spectrum_max=spectrum_max,
            interpolate_points=interpolate_points,
        )
        self.classification_head_name = getattr(self.args, "classification_head_name", None)
        print(
            "[PropertyPredictor] spectrum config: "
            f"min={self.spectrum_min:.4f}, max={self.spectrum_max:.4f}, points={self.interpolate_points}"
        )
    
    def _load_dataset(self, coords: List[np.ndarray], species: List[List[str]]) -> Any:
        '''加载数据集，支持批量处理多个分子

        Args:
            coords: List of coordinate arrays, each shape [n_atoms, 3]
            species: List of species lists (atomic symbols for each molecule)

        Returns:
            NestedDictionaryDataset ready for batch iteration
        '''
        dataset = NumpyDataset(coords, species) # 转换为dataset 
        tgt_dataset = KeyDataset(dataset, "target")
        tgt_dataset = RawLabelDataset(tgt_dataset)
        dataset = ConformerSampleDataset(
                dataset, self.seed, "atoms", "coordinates"
            )
        def PrependAndAppend(dataset, pre_token, app_token):
            dataset = PrependTokenDataset(dataset, pre_token)
            return AppendTokenDataset(dataset, app_token)
        dataset = RemoveHydrogenDataset(dataset, 'atoms', 'coordinates', False, False)
        dataset = CroppingDataset(dataset, self.seed, 'atoms', 'coordinates', self.max_atoms)
        src_dataset = KeyDataset(dataset, 'atoms')
        src_dataset = TokenizeDataset(src_dataset, self.dictionary, max_seq_len=self.max_atoms)
        src_dataset = PrependAndAppend(src_dataset, self.dictionary.bos(), self.dictionary.eos())
        
        edge_type = EdgeTypeDataset(src_dataset, len(self.dictionary))
        coord_dataset = KeyDataset(dataset, 'coordinates')
        coord_dataset = FromNumpyDataset(coord_dataset)
        distance_dataset = DistanceDataset(coord_dataset)
        coord_dataset = PrependAndAppend(coord_dataset, 0.0, 0.0)
        distance_dataset = PrependAndAppend2DDataset(distance_dataset, 0.0)

        nest_dataset = NestedDictionaryDataset(
            {
                "net_input": {
                        "src_tokens": RightPadDataset(
                            src_dataset,
                            pad_idx=self.dictionary.pad(),
                        ),
                        "src_coord": RightPadDatasetCoord(
                            coord_dataset,
                            pad_idx=0,
                        ),
                        "src_distance": RightPadDataset2D(
                            distance_dataset,
                            pad_idx=0,
                        ),
                        "src_edge_type": RightPadDataset2D(
                            edge_type,
                            pad_idx=0,
                        ),                            
                    },
                "target": {
                    "frame_idx": RawLabelDataset(tgt_dataset), 
                }
            }
        )
        return nest_dataset 

    def _extract_spectrum_features(self, spectrum_y: np.ndarray) -> Dict:
        '''提取峰位置、峰强度、半峰宽

        Returns dict with first/second peak info (position, height, fwhm)
        '''
        spectrum_x = np.linspace(self.spectrum_min, self.spectrum_max, num=len(spectrum_y))

        # Find all peaks
        peaks, properties = find_peaks(spectrum_y, prominence=0.05 * np.max(spectrum_y))   

        if len(peaks) == 0:
            return {f'{k}_peak_{v}': None for k in ['first', 'second']
                    for v in ['position', 'height', 'fwhm']}

        # Sort peaks by height
        peak_heights = spectrum_y[peaks]
        sorted_indices = np.argsort(peak_heights)[::-1]

        # First peak
        first_idx = peaks[sorted_indices[0]]
        widths = peak_widths(spectrum_y, [first_idx], rel_height=0.5)[0]
        first_fwhm = widths[0] * (self.spectrum_max - self.spectrum_min) / len(spectrum_y)

        result = {
            'first_peak_position': float(spectrum_x[first_idx]),
            'first_peak_height': float(spectrum_y[first_idx]),
            'first_peak_fwhm': float(first_fwhm),
        }

        # Second peak (if exists)
        if len(sorted_indices) > 1:
            second_idx = peaks[sorted_indices[1]]
            widths = peak_widths(spectrum_y, [second_idx], rel_height=0.5)[0]
            second_fwhm = widths[0] * (self.spectrum_max - self.spectrum_min) / len(spectrum_y)

            result.update({
                'second_peak_position': float(spectrum_x[second_idx]),
                'second_peak_height': float(spectrum_y[second_idx]),
                'second_peak_fwhm': float(second_fwhm),
            })
        else:
            result.update({
                'second_peak_position': None,
                'second_peak_height': None,
                'second_peak_fwhm': None,
            })

        return result

    def _forward_model(self, sample):
        net_input = sample["net_input"]
        forward_candidates = []
        if self.classification_head_name is not None:
            forward_candidates.append({
                "features_only": True,
                "classification_head_name": self.classification_head_name,
            })
            forward_candidates.append({
                "classification_head_name": self.classification_head_name,
            })
        forward_candidates.append({"features_only": True})
        forward_candidates.append({})

        last_type_error = None
        for extra_kwargs in forward_candidates:
            try:
                return self.model(**net_input, **extra_kwargs)
            except TypeError as exc:
                last_type_error = exc

        if last_type_error is not None:
            raise last_type_error
        raise RuntimeError("failed to run property predictor forward")

    def _extract_prediction_tensor(self, net_output):
        if isinstance(net_output, tuple):
            return net_output[0]
        return net_output

    def _maybe_denormalize(self, pred: torch.Tensor) -> torch.Tensor:
        if hasattr(self.task, 'mean') and hasattr(self.task, 'std'):
            if self.task.mean is not None and self.task.std is not None:
                mean_tensor = torch.as_tensor(self.task.mean, device=pred.device, dtype=pred.dtype)
                std_tensor = torch.as_tensor(self.task.std, device=pred.device, dtype=pred.dtype)
                pred = pred * std_tensor + mean_tensor
        return pred

    def _predict_iterator(self, itr) -> np.ndarray:
        predictions = []
        self.model.eval()

        with torch.no_grad():
            for sample in itr:
                if self.use_cuda:
                    sample = utils.move_to_cuda(sample)

                net_output = self._forward_model(sample)
                pred = self._extract_prediction_tensor(net_output)
                pred = self._maybe_denormalize(pred)
                predictions.append(pred.float().cpu().numpy())

        if not predictions:
            return np.zeros((0, self.interpolate_points), dtype=np.float32)
        return np.concatenate(predictions, axis=0)

    def _format_prediction_result(self, pred: np.ndarray, coords, species) -> Dict[str, Any]:
        pred = np.asarray(pred, dtype=np.float32).reshape(-1)
        if pred.size != self.interpolate_points:
            raise ValueError(
                f"Property predictor output dimension mismatch: checkpoint={self.interpolate_points}, actual={pred.size}"
            )

        # Clamp negative intensity to zero to keep CIE integration and peak metrics stable.
        spectrum = np.clip(pred, a_min=0.0, a_max=None).astype(np.float32, copy=False)
        if pred.size > 1:
            properties = self._extract_spectrum_features(spectrum)
        else:
            properties = spectrum.tolist()

        return {
            'predictions': spectrum,
            'coords': coords,
            'species': species,
            'properties': properties,
        }

    def _load_dataset_batch(self, data_list: List[Dict[str, Any]]) -> NestedDictionaryDataset:
        dataset = NumpyDataset_for_Spec_Batch(data_list)

        src_tokens_raw = KeyDataset(dataset, "atoms")
        src_tokens_raw = TokenizeDataset(src_tokens_raw, self.dictionary, max_seq_len=self.max_atoms)
        src_tokens = PrependTokenDataset(src_tokens_raw, self.dictionary.bos())
        src_tokens = AppendTokenDataset(src_tokens, self.dictionary.eos())

        src_coord = KeyDataset(dataset, "coordinates")
        src_coord = ToTorchDataset(src_coord, 'float32')
        src_coord = PrependAndAppendCoordsDataset(src_coord, 0.0)

        src_distance = DistanceDataset(src_coord)
        src_distance = RightPadDataset2D(src_distance, pad_idx=0)

        src_edge_type = KeyDataset(dataset, "bonds")
        src_edge_type = SparseToDenseMatrixDataset(src_edge_type, src_tokens_raw)
        src_edge_type = PrependAndAppendSquareMatrix(src_edge_type, val=0)
        src_edge_type = RightPadDataset2D(src_edge_type, pad_idx=0)

        net_input = {
            "src_tokens": RightPadDataset(src_tokens, pad_idx=self.dictionary.pad()),
            "src_coord": RightPadDataset2D0(src_coord, pad_idx=0),
            "src_distance": src_distance,
            "src_edge_type": src_edge_type,
        }

        return NestedDictionaryDataset({"net_input": net_input})

    def predict(self, coords: List[np.ndarray], species: List[List[str]], batch_size: int = 8) -> List[Dict[str, Any]]:
        """预测分子光谱性质

        Args:
            coords: List of coordinate arrays, each shape [n_atoms, 3]
            species: List of species lists (atomic symbols like 'C', 'N', 'O' for each molecule)
            batch_size: Batch size for inference (default: 8)

        Returns:
            List[Dict] with keys:
                - 'predictions': numpy array [n_molecules, num_classes]
                - 'coords': original input coordinates
                - 'species': original input species
        """
        dataset = self._load_dataset(coords, species)
        itr = self.task.get_batch_iterator(
            dataset=dataset,
            batch_size=batch_size,
            ignore_invalid_inputs=False,
            required_batch_size_multiple=1,
            seed=self.seed,
            num_workers=0,
            epoch=1,
        ).next_epoch_itr(shuffle=False)

        predictions = self._predict_iterator(itr)
        return [
            self._format_prediction_result(_prediction, _coord, _species)
            for _prediction, _coord, _species in zip(predictions, coords, species)
        ]

    def predict_batch(self, data_list: List[Dict[str, Any]], batch_size: int = 8) -> List[Dict[str, Any]]:
        if not data_list:
            return []

        dataset = self._load_dataset_batch(data_list)
        itr = self.task.get_batch_iterator(
            dataset=dataset,
            batch_size=batch_size,
            ignore_invalid_inputs=False,
            required_batch_size_multiple=1,
            seed=self.seed,
            num_workers=0,
            epoch=1,
        ).next_epoch_itr(shuffle=False)

        predictions = self._predict_iterator(itr)
        return [
            self._format_prediction_result(pred, data.get('coordinates'), data.get('atoms'))
            for pred, data in zip(predictions, data_list)
        ]


class NumpyDataset_for_Spec_Batch:
    """批量样本数据集类，用于双流光谱/性质预测"""

    def __init__(self, data_list: List[Dict[str, Any]]):
        self.data_list = data_list

    def __len__(self):
        return len(self.data_list)

    def __getitem__(self, idx):
        data = self.data_list[idx]

        bonds = data.get('bonds', [])
        if bonds and len(bonds) > 0:
            bonds_sparse = (
                np.array([b[0] for b in bonds]),
                np.array([b[1] for b in bonds]),
                np.array([b[2] for b in bonds])
            )
        else:
            bonds_sparse = None

        cg_edge = data.get('cg_edge_type', [])
        if cg_edge and len(cg_edge) > 0:
            cg_edge_sparse = (
                np.array([e[0] for e in cg_edge]),
                np.array([e[1] for e in cg_edge]),
                np.array([e[2] for e in cg_edge])
            )
        else:
            cg_edge_sparse = None

        atom_feature = data.get('atom_feature', None)
        if atom_feature is None:
            atom_feature = np.zeros(len(data['atoms']), dtype=np.int64)

        return {
            'atoms': np.array(data['atoms']),
            'coordinates': data['coordinates'],
            'atom_feature': atom_feature,
            'bonds': bonds_sparse,
            'cg_tokens': data.get('cg_tokens', []),
            'cg_coordinates': data.get('cg_coordinates', np.zeros((0, 3), dtype=np.float32)),
            'cg_edge_type': cg_edge_sparse,
            'funcgroup_feature': data.get('funcgroup_feature', np.zeros((0, 1), dtype=np.int64)),
        }


class DualStreamPropertyPredictor(Property_Predictor):
    """双流模型的光谱/性质预测器（用于生成过程中的终态评估）"""

    def __init__(self, model_pth: str, use_cuda: bool = True, use_fp16: bool = False,
                 spectrum_min: Optional[float] = None, spectrum_max: Optional[float] = None,
                 interpolate_points: Optional[int] = None):
        super().__init__(
            model_pth=model_pth,
            use_cuda=use_cuda,
            use_fp16=use_fp16,
            dictionary=None,
            spectrum_min=spectrum_min,
            spectrum_max=spectrum_max,
            interpolate_points=interpolate_points,
        )
        self.atom_dict = self.task.dictionary
        self.fung_dict = self.task.cg_dictionary
        self.max_cg_tokens = getattr(self.args, 'max_cg_tokens', 64)

    def _load_dataset_batch(self, data_list: List[Dict[str, Any]]) -> NestedDictionaryDataset:
        dataset = NumpyDataset_for_Spec_Batch(data_list)

        # Atom stream
        src_tokens_raw = KeyDataset(dataset, "atoms")
        src_tokens_raw = TokenizeDataset(src_tokens_raw, self.atom_dict, max_seq_len=self.max_atoms)
        src_tokens = PrependTokenDataset(src_tokens_raw, self.atom_dict.bos())
        src_tokens = AppendTokenDataset(src_tokens, self.atom_dict.eos())

        src_coord = KeyDataset(dataset, "coordinates")
        src_coord = ToTorchDataset(src_coord, 'float32')
        src_coord = PrependAndAppendCoordsDataset(src_coord, 0.0)

        src_distance = DistanceDataset(src_coord)
        src_distance = RightPadDataset2D(src_distance, pad_idx=0)

        src_edge_type = KeyDataset(dataset, "bonds")
        src_edge_type = SparseToDenseMatrixDataset(src_edge_type, src_tokens_raw)
        src_edge_type = PrependAndAppendSquareMatrix(src_edge_type, val=0)
        src_edge_type = RightPadDataset2D(src_edge_type, pad_idx=0)

        atom_feature = KeyDataset(dataset, "atom_feature")
        atom_feature = ToTorchDataset(atom_feature, 'long')
        atom_feature = PrependTokenDataset(atom_feature, 0)
        atom_feature = AppendTokenDataset(atom_feature, 0)
        atom_feature = RightPadDataset(atom_feature, pad_idx=0)

        # CG stream
        cg_tokens_raw = KeyDataset(dataset, "cg_tokens")
        cg_tokens_raw = TokenizeDataset(cg_tokens_raw, self.fung_dict, max_seq_len=self.max_cg_tokens)
        cg_tokens_ds = PrependTokenDataset(cg_tokens_raw, self.fung_dict.bos())
        cg_tokens_ds = AppendTokenDataset(cg_tokens_ds, self.fung_dict.eos())

        cg_coord = KeyDataset(dataset, "cg_coordinates")
        cg_coord = ToTorchDataset(cg_coord, 'float32')
        cg_coord = PrependAndAppendCoordsDataset(cg_coord, 0.0)

        cg_distance = DistanceDataset(cg_coord)
        cg_distance = RightPadDataset2D(cg_distance, pad_idx=0)

        cg_edge_type_ds = KeyDataset(dataset, "cg_edge_type")
        cg_edge_type_ds = SymmetrizeEdgeDataset(cg_edge_type_ds)
        cg_edge_type_ds = SparseToDenseMatrixDataset(cg_edge_type_ds, cg_tokens_raw)
        cg_edge_type_ds = PrependAndAppendSquareMatrix(cg_edge_type_ds, val=0)
        cg_edge_type_ds = RightPadDataset2D(cg_edge_type_ds, pad_idx=0)

        funcgroup_feature_ds = KeyDataset(dataset, "funcgroup_feature")
        funcgroup_feature_ds = ToTorchDataset(funcgroup_feature_ds, 'long')
        funcgroup_feature_ds = PrependAndAppendCoordsDataset(funcgroup_feature_ds, 0)
        funcgroup_feature_ds = RightPadDataset2D0(funcgroup_feature_ds, pad_idx=0)

        net_input = {
            "src_tokens": RightPadDataset(src_tokens, pad_idx=self.atom_dict.pad()),
            "src_coord": RightPadDataset2D0(src_coord, pad_idx=0),
            "src_distance": src_distance,
            "src_edge_type": src_edge_type,
            "atom_feature": atom_feature,
            "cg_tokens": RightPadDataset(cg_tokens_ds, pad_idx=self.fung_dict.pad()),
            "cg_coord": RightPadDataset2D0(cg_coord, pad_idx=0),
            "cg_distance": cg_distance,
            "cg_edge_type": cg_edge_type_ds,
            "funcgroup_feature": funcgroup_feature_ds,
        }

        return NestedDictionaryDataset({"net_input": net_input})


class SingleStreamSpecPredictor(Property_Predictor):
    """Single-tower spectrum predictor (atom-only)."""
    pass


# ar权重： /fs_mol/wyc/inverse_design/checkpoints_generation_v3/checkpoint_last.pt
# model py: /fs_mol/wyc/inverse_design/unimol_generation/models/hierarchical_model.py
# task py: /fs_mol/wyc/inverse_design/unimol_generation/tasks/generation.py
class Token_Predictor(object):
    """基于光谱、分子结构、锚点和官能团信息预测 token 概率分布"""

    def __init__(self, model_pth: str, use_cuda: bool = True, use_fp16: bool = False,
                 atom_dict: Dictionary = None, fung_dict: Dictionary = None, next_token_vocab_size: int = None):
        """加载预训练的 HierarchicalDualEncoder 模型

        Args:
            model_pth: 模型checkpoint路径
            use_cuda: 是否使用CUDA
            use_fp16: 是否使用FP16精度
            atom_dict: 原子字典 (如果为None则从task加载)
            fung_dict: 官能团字典 (如果为None则从task加载)
            next_token_vocab_size: 实际token库大小 (如果为None则从checkpoint读取)
            spectrum_min: 光谱最小波长/能量
            spectrum_max: 光谱最大波长/能量
            spectrum_y: 目标光谱条件 (可选)
        """
        # 加载checkpoint
        state = checkpoint_utils.load_checkpoint_to_cpu(model_pth)
        self.args = _prepare_checkpoint_args(state['args'])

        # 设置task
        self.task = tasks.setup_task(self.args)

        # 构建模型并加载权重
        model = self.task.build_model(self.args)
        model.load_state_dict(state['model'], strict=False)
        self.model = model

        # 存储配置
        self.use_cuda = use_cuda
        self.use_fp16 = use_fp16

        # 移动模型到设备并设置精度
        if use_cuda:
            self.model.cuda()
        if use_fp16:
            self.model.half()

        # 设置为评估模式
        self.model.eval()

        # 使用task中的字典（如果未提供）
        self.atom_dict = atom_dict if atom_dict is not None else self.task.dictionary
        self.fung_dict = fung_dict if fung_dict is not None else self.task.cg_dictionary

        # 其他参数
        self.seed = 42
        self.max_atoms = getattr(self.args, 'max_atoms', 512)
        self.max_cg_tokens = getattr(self.args, 'max_cg_tokens', 64)
        # 使用传入的next_token_vocab_size，如果未提供则从checkpoint读取
        self.actual_next_token_vocab_size = next_token_vocab_size if next_token_vocab_size is not None else getattr(self.args, 'next_token_vocab_size', 2560)
        # 保存模型输出维度（用于处理概率分布）
        self.next_token_vocab_size = getattr(self.args, 'next_token_vocab_size', 2560)
        
        
    def _load_dataset(self, data: Dict[str, Any]) -> NestedDictionaryDataset:
        """将输入数据转换为模型所需的数据集格式

        Args:
            data: 包含以下字段的字典:
                - coordinates: 原子坐标 [N, 3]
                - atoms: 原子符号列表
                - atom_feature: 锚点类型 [N]
                - bonds: 稀疏键 [(i, j, type), ...]
                - cg_tokens: 官能团tokens
                - cg_coordinates: 官能团坐标 [M, 3]
                - cg_edge_type: 官能团边 [(i, j, type), ...]
                - funcgroup_feature: 官能团特征 [M, D]
                - anchor_atom_index: 锚点原子索引
                - anchor_fg_index: 锚点官能团索引
                - next_donor_candidate_token_id: 候选token列表
                - target_spectrum: 目标光谱 (可选)

        Returns:
            NestedDictionaryDataset
        """
        # 创建数据集
        dataset = NumpyDataset_for_ARG(
            data['coordinates'], data['atoms'], data['atom_feature'], data['bonds'],
            data['cg_tokens'], data['cg_coordinates'], data['cg_edge_type'], data['funcgroup_feature'],
            data['anchor_atom_index'], data['anchor_fg_index'], data['next_donor_candidate_token_id'],
            data.get('target_spectrum')
        )

        # === Atom Stream 处理 ===
        # 1. src_tokens
        src_tokens_raw = KeyDataset(dataset, "atoms")
        src_tokens_raw = TokenizeDataset(src_tokens_raw, self.atom_dict, max_seq_len=self.max_atoms)
        src_tokens = PrependTokenDataset(src_tokens_raw, self.atom_dict.bos())
        src_tokens = AppendTokenDataset(src_tokens, self.atom_dict.eos())

        # 2. src_coord
        src_coord = KeyDataset(dataset, "coordinates")
        src_coord = ToTorchDataset(src_coord, 'float32')
        src_coord = PrependAndAppendCoordsDataset(src_coord, 0.0)

        # 3. src_distance
        src_distance = DistanceDataset(src_coord)
        src_distance = RightPadDataset2D(src_distance, pad_idx=0)

        # 4. src_edge_type (from bonds)
        src_edge_type = KeyDataset(dataset, "bonds")
        src_edge_type = SparseToDenseMatrixDataset(src_edge_type, src_tokens_raw)
        src_edge_type = PrependAndAppendSquareMatrix(src_edge_type, val=0)
        src_edge_type = RightPadDataset2D(src_edge_type, pad_idx=0)

        # 5. atom_feature
        atom_feature = KeyDataset(dataset, "atom_feature")
        atom_feature = ToTorchDataset(atom_feature, 'long')
        atom_feature = PrependTokenDataset(atom_feature, 0)
        atom_feature = AppendTokenDataset(atom_feature, 0)
        atom_feature = RightPadDataset(atom_feature, pad_idx=0)

        # === CG Stream 处理 ===
        # 1. cg_tokens
        cg_tokens_raw = KeyDataset(dataset, "cg_tokens")
        cg_tokens_raw = TokenizeDataset(cg_tokens_raw, self.fung_dict, max_seq_len=self.max_cg_tokens)
        cg_tokens_ds = PrependTokenDataset(cg_tokens_raw, self.fung_dict.bos())
        cg_tokens_ds = AppendTokenDataset(cg_tokens_ds, self.fung_dict.eos())

        # 2. cg_coord
        cg_coord = KeyDataset(dataset, "cg_coordinates")
        cg_coord = ToTorchDataset(cg_coord, 'float32')
        cg_coord = PrependAndAppendCoordsDataset(cg_coord, 0.0)

        # 3. cg_distance
        cg_distance = DistanceDataset(cg_coord)
        cg_distance = RightPadDataset2D(cg_distance, pad_idx=0)

        # 4. cg_edge_type
        cg_edge_type_ds = KeyDataset(dataset, "cg_edge_type")
        cg_edge_type_ds = SymmetrizeEdgeDataset(cg_edge_type_ds)
        cg_edge_type_ds = SparseToDenseMatrixDataset(cg_edge_type_ds, cg_tokens_raw)
        cg_edge_type_ds = PrependAndAppendSquareMatrix(cg_edge_type_ds, val=0)
        cg_edge_type_ds = RightPadDataset2D(cg_edge_type_ds, pad_idx=0)

        # 5. funcgroup_feature
        funcgroup_feature_ds = KeyDataset(dataset, "funcgroup_feature")
        funcgroup_feature_ds = ToTorchDataset(funcgroup_feature_ds, 'long')
        funcgroup_feature_ds = PrependAndAppendCoordsDataset(funcgroup_feature_ds, 0)
        funcgroup_feature_ds = RightPadDataset2D0(funcgroup_feature_ds, pad_idx=0)

        # === Anchor Conditioning ===
        # anchor_atom_index (+1 for BOS)
        anchor_atom_idx = KeyDataset(dataset, "anchor_atom_index")
        anchor_atom_idx = ToTorchDataset(anchor_atom_idx, 'long')
        anchor_atom_idx = ShiftDataset(anchor_atom_idx, 1)  # +1 补偿 BOS
        anchor_atom_idx = Ensure1DDataset(anchor_atom_idx)
        anchor_atom_idx = RightPadDataset(anchor_atom_idx, pad_idx=0)

        # anchor_fg_index (+1 for BOS)
        anchor_fg_idx = KeyDataset(dataset, "anchor_fg_index")
        anchor_fg_idx = ToTorchDataset(anchor_fg_idx, 'long')
        anchor_fg_idx = ShiftDataset(anchor_fg_idx, 1)  # +1 补偿 BOS
        anchor_fg_idx = Ensure1DDataset(anchor_fg_idx)
        anchor_fg_idx = RightPadDataset(anchor_fg_idx, pad_idx=0)

        # candidate_mask
        candidate_mask = KeyDataset(dataset, "next_donor_candidate_token_id")
        candidate_mask = TokenListToMaskDataset(
            candidate_mask, self.next_token_vocab_size,
            valid_val=0.0, invalid_val=-float('inf')
        )
        candidate_mask = RightPadDataset(candidate_mask, pad_idx=0)

        # === 构建 net_input ===
        net_input = {
            "src_tokens": RightPadDataset(src_tokens, pad_idx=self.atom_dict.pad()),
            "src_coord": RightPadDataset2D0(src_coord, pad_idx=0),
            "src_distance": src_distance,
            "src_edge_type": src_edge_type,
            "atom_feature": atom_feature,

            "cg_tokens": RightPadDataset(cg_tokens_ds, pad_idx=self.fung_dict.pad()),
            "cg_coord": RightPadDataset2D0(cg_coord, pad_idx=0),
            "cg_distance": cg_distance,
            "cg_edge_type": cg_edge_type_ds,
            "funcgroup_feature": funcgroup_feature_ds,

            "anchor_atom_index": anchor_atom_idx,
            "anchor_fg_index": anchor_fg_idx,
            "candidate_mask": candidate_mask,
        }

        # === Optional: Spectrum ===
        if data.get('spectrum_y') is not None and self.spectral_dim > 0:
            target_spectrum = KeyDataset(dataset, "target_spectrum")
            target_spectrum = ToTorchDataset(target_spectrum, 'float32')
            target_spectrum = StackDataset(target_spectrum)
            net_input["target_spectrum"] = target_spectrum

        return NestedDictionaryDataset({"net_input": net_input})

    def predict(self, data: Dict[str, Any], top_k: int = 10) -> Dict:
        """预测给定锚点下不同 token 的概率分布

        Args:
            data: 包含以下字段的字典:
                - coordinates: 原子坐标 [N, 3]
                - atoms: 原子符号列表
                - atom_feature: 锚点类型 [N]
                - bonds: 稀疏键 [(i, j, type), ...]
                - cg_tokens: 官能团tokens
                - cg_coordinates: 官能团坐标 [M, 3]
                - cg_edge_type: 官能团边 [(i, j, type), ...]
                - funcgroup_feature: 官能团特征 [M, D]
                - anchor_atom_index: 锚点原子索引
                - anchor_fg_index: 锚点官能团索引
                - next_donor_candidate_token_id: 候选token列表
                - target_spectrum: 目标光谱 (可选)
            top_k: 返回概率最高的 k 个 token

        Returns:
            Dict with keys:
                - 'token_probs': 完整概率分布 [Vocab]
                - 'top_k_tokens': Top-K token IDs
                - 'top_k_probs': Top-K 概率值
        """
        # 1. 构建数据集
        dataset = self._load_dataset(data)

        # 2. 创建batch迭代器
        itr = self.task.get_batch_iterator(
            dataset=dataset,
            batch_size=1,
            ignore_invalid_inputs=False,
            required_batch_size_multiple=1,
            seed=self.seed,
            num_workers=0,
            epoch=1,
        ).next_epoch_itr(shuffle=False)

        # 3. 推理
        self.model.eval()
        with torch.no_grad():
            for sample in itr:
                if self.use_cuda:
                    sample = utils.move_to_cuda(sample)

                # Forward pass - 获取 anchor_conditioned_logits
                logits = self.model(**sample["net_input"])

                # 转换为概率分布
                probs = F.softmax(logits, dim=-1)
                probs = probs.squeeze(0).cpu().numpy()  # [Vocab]

        # 4. 计算 top-k
        top_k_indices = np.argsort(probs)[-top_k:][::-1]
        top_k_probs = probs[top_k_indices]

        return {
            'token_probs': probs,
            'top_k_tokens': top_k_indices,
            'top_k_probs': top_k_probs,
        } if top_k > 0 else {
            'token_probs': probs
        }

    def _load_dataset_batch(self, data_list: List[Dict[str, Any]]) -> NestedDictionaryDataset:
        """批量加载多个单锚点样本

        与 _load_dataset 相同的处理流程，但基于 NumpyDataset_for_ARG_Batch

        Args:
            data_list: 单锚点数据字典列表

        Returns:
            NestedDictionaryDataset 用于批量推理
        """
        dataset = NumpyDataset_for_ARG_Batch(data_list)

        # === Atom Stream 处理 ===
        src_tokens_raw = KeyDataset(dataset, "atoms")
        src_tokens_raw = TokenizeDataset(src_tokens_raw, self.atom_dict, max_seq_len=self.max_atoms)
        src_tokens = PrependTokenDataset(src_tokens_raw, self.atom_dict.bos())
        src_tokens = AppendTokenDataset(src_tokens, self.atom_dict.eos())

        src_coord = KeyDataset(dataset, "coordinates")
        src_coord = ToTorchDataset(src_coord, 'float32')
        src_coord = PrependAndAppendCoordsDataset(src_coord, 0.0)

        src_distance = DistanceDataset(src_coord)
        src_distance = RightPadDataset2D(src_distance, pad_idx=0)

        src_edge_type = KeyDataset(dataset, "bonds")
        src_edge_type = SparseToDenseMatrixDataset(src_edge_type, src_tokens_raw)
        src_edge_type = PrependAndAppendSquareMatrix(src_edge_type, val=0)
        src_edge_type = RightPadDataset2D(src_edge_type, pad_idx=0)

        atom_feature = KeyDataset(dataset, "atom_feature")
        atom_feature = ToTorchDataset(atom_feature, 'long')
        atom_feature = PrependTokenDataset(atom_feature, 0)
        atom_feature = AppendTokenDataset(atom_feature, 0)
        atom_feature = RightPadDataset(atom_feature, pad_idx=0)

        # === CG Stream 处理 ===
        cg_tokens_raw = KeyDataset(dataset, "cg_tokens")
        cg_tokens_raw = TokenizeDataset(cg_tokens_raw, self.fung_dict, max_seq_len=self.max_cg_tokens)
        cg_tokens_ds = PrependTokenDataset(cg_tokens_raw, self.fung_dict.bos())
        cg_tokens_ds = AppendTokenDataset(cg_tokens_ds, self.fung_dict.eos())

        cg_coord = KeyDataset(dataset, "cg_coordinates")
        cg_coord = ToTorchDataset(cg_coord, 'float32')
        cg_coord = PrependAndAppendCoordsDataset(cg_coord, 0.0)

        cg_distance = DistanceDataset(cg_coord)
        cg_distance = RightPadDataset2D(cg_distance, pad_idx=0)

        cg_edge_type_ds = KeyDataset(dataset, "cg_edge_type")
        cg_edge_type_ds = SymmetrizeEdgeDataset(cg_edge_type_ds)
        cg_edge_type_ds = SparseToDenseMatrixDataset(cg_edge_type_ds, cg_tokens_raw)
        cg_edge_type_ds = PrependAndAppendSquareMatrix(cg_edge_type_ds, val=0)
        cg_edge_type_ds = RightPadDataset2D(cg_edge_type_ds, pad_idx=0)

        funcgroup_feature_ds = KeyDataset(dataset, "funcgroup_feature")
        funcgroup_feature_ds = ToTorchDataset(funcgroup_feature_ds, 'long')
        funcgroup_feature_ds = PrependAndAppendCoordsDataset(funcgroup_feature_ds, 0)
        funcgroup_feature_ds = RightPadDataset2D0(funcgroup_feature_ds, pad_idx=0)

        # === Anchor Conditioning ===
        anchor_atom_idx = KeyDataset(dataset, "anchor_atom_index")
        anchor_atom_idx = ToTorchDataset(anchor_atom_idx, 'long')
        anchor_atom_idx = ShiftDataset(anchor_atom_idx, 1)  # +1 补偿 BOS
        anchor_atom_idx = Ensure1DDataset(anchor_atom_idx)
        anchor_atom_idx = RightPadDataset(anchor_atom_idx, pad_idx=0)

        anchor_fg_idx = KeyDataset(dataset, "anchor_fg_index")
        anchor_fg_idx = ToTorchDataset(anchor_fg_idx, 'long')
        anchor_fg_idx = ShiftDataset(anchor_fg_idx, 1)  # +1 补偿 BOS
        anchor_fg_idx = Ensure1DDataset(anchor_fg_idx)
        anchor_fg_idx = RightPadDataset(anchor_fg_idx, pad_idx=0)

        candidate_mask = KeyDataset(dataset, "next_donor_candidate_token_id")
        candidate_mask = TokenListToMaskDataset(
            candidate_mask, self.next_token_vocab_size,
            valid_val=0.0, invalid_val=-float('inf')
        )
        candidate_mask = RightPadDataset(candidate_mask, pad_idx=0)

        # === 构建 net_input ===
        net_input = {
            "src_tokens": RightPadDataset(src_tokens, pad_idx=self.atom_dict.pad()),
            "src_coord": RightPadDataset2D0(src_coord, pad_idx=0),
            "src_distance": src_distance,
            "src_edge_type": src_edge_type,
            "atom_feature": atom_feature,

            "cg_tokens": RightPadDataset(cg_tokens_ds, pad_idx=self.fung_dict.pad()),
            "cg_coord": RightPadDataset2D0(cg_coord, pad_idx=0),
            "cg_distance": cg_distance,
            "cg_edge_type": cg_edge_type_ds,
            "funcgroup_feature": funcgroup_feature_ds,

            "anchor_atom_index": anchor_atom_idx,
            "anchor_fg_index": anchor_fg_idx,
            "candidate_mask": candidate_mask,
        }

        return NestedDictionaryDataset({"net_input": net_input})

    def predict_batch(self, data_list: List[Dict[str, Any]],
                      batch_size: int = 8, top_k: int = 10) -> List[Dict]:
        """批量预测多个单锚点样本

        Args:
            data_list: 单锚点数据列表，每个元素是包含单个锚点的数据字典
            batch_size: GPU批处理大小
            top_k: 返回概率最高的 k 个 token

        Returns:
            List[Dict]: 每个样本的预测结果，包含:
                - 'token_probs': 完整概率分布 [Vocab]
                - 'top_k_tokens': Top-K token IDs
                - 'top_k_probs': Top-K 概率值
        """
        if len(data_list) == 0:
            return []

        # 1. 构建批量数据集
        dataset = self._load_dataset_batch(data_list)

        # 2. 创建batch迭代器
        itr = self.task.get_batch_iterator(
            dataset=dataset,
            batch_size=batch_size,
            ignore_invalid_inputs=False,
            required_batch_size_multiple=1,
            seed=self.seed,
            num_workers=0,
            epoch=1,
        ).next_epoch_itr(shuffle=False)

        # 3. 批量推理
        all_results = []
        self.model.eval()

        with torch.no_grad():
            for sample in itr:
                if self.use_cuda:
                    sample = utils.move_to_cuda(sample)

                # Forward: [batch_size, vocab_size]
                logits = self.model(**sample["net_input"])

                # 将超出实际token数量的logits设为负无穷，使其概率为0
                if self.actual_next_token_vocab_size < logits.shape[-1]:
                    logits[:, self.actual_next_token_vocab_size:] = -float('inf')

                probs = F.softmax(logits, dim=-1)

                # 处理每个样本
                for b_idx in range(probs.shape[0]):
                    prob = probs[b_idx].cpu().numpy()
                    top_k_indices = np.argsort(prob)[-top_k:][::-1]

                    all_results.append({
                        'token_probs': prob,
                        'top_k_tokens': top_k_indices,
                        'top_k_probs': prob[top_k_indices],
                    } if top_k > 0 else {
                        'token_probs': prob
                    })

        return all_results


