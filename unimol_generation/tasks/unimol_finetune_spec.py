# Copyright (c) DP Technology.
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

import logging
import os

import numpy as np
from unicore.data import (
    Dictionary,
    NestedDictionaryDataset,
    LMDBDataset,
    AppendTokenDataset,
    PrependTokenDataset,
    RightPadDataset,
    SortDataset,
    TokenizeDataset,
    RightPadDataset2D,
    RawLabelDataset,
    RawArrayDataset,
    FromNumpyDataset,
)
from unimol.data import (
    KeyDataset,
    ConformerSampleDataset,
    DistanceDataset,
    EdgeTypeDataset,
    RemoveHydrogenDataset,
    AtomTypeDataset,
    CroppingDataset,
    RightPadDatasetCoord,
    data_utils,
)

from unimol.data.tta_dataset import TTADataset
from unicore.tasks import UnicoreTask, register_task
from unicore import checkpoint_utils

logger = logging.getLogger(__name__)

task_metainfo = {'qm9s':{'mean': [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], 'std': [0.12671268, 0.12671268, 0.12671268, 0.12671268, 0.12671268, 0.12671268, 0.12671268, 0.12671268, 0.12671268, 0.12671268, 0.12671268, 0.12671268, 0.12671268, 0.12671268, 0.12671268, 0.12671268, 0.12671268, 0.12671268, 0.12671268, 0.12671268, 0.12671268, 0.12671268, 0.12671268, 0.12671268, 0.12671268, 0.12671268, 0.12671268, 0.12671268, 0.12671268, 0.12671268, 0.12671268, 0.12671268, 0.12671268, 0.12671268, 0.12671268, 0.12671268, 0.12671268, 0.12671268, 0.12671268, 0.12671268, 0.12671268, 0.12671268, 0.12671268, 0.12671268, 0.12671268, 0.12671268, 0.12671268, 0.12671268, 0.12671268, 0.12671268, 0.12671268, 0.12671268, 0.12671268, 0.12671268, 0.12671268, 0.12671268, 0.12671268, 0.12671268, 0.12671268, 0.12671268, 0.12671268, 0.12671268, 0.12671268, 0.12671268, 0.12671268, 0.12671268, 0.12671268, 0.12671268, 0.12671268, 0.12671268, 0.12671268, 0.12671268, 0.12671268, 0.12671268, 0.12671268, 0.12671268, 0.12671268, 0.12671268, 0.12671268, 0.12671268, 0.12671268, 0.12671268, 0.12671268, 0.12671268, 0.12671268, 0.12671268, 0.12671268, 0.12671268, 0.12671268, 0.12671268, 0.12671268, 0.12671268, 0.12671268, 0.12671268, 0.12671268, 0.12671268, 0.12671268, 0.12671268, 0.12671268, 0.12671268, 0.12671268, 0.12671268, 0.12671268, 0.12671268, 0.12671268, 0.12671268, 0.12671268, 0.12671268, 0.12671268, 0.12671268, 0.12671268, 0.12671268, 0.12671268, 0.12671268, 0.12671268, 0.12671268, 0.12671268, 0.12671268, 0.12671268, 0.12671268, 0.12671268, 0.12671268, 0.12671268, 0.12671268, 0.12671268, 0.12671268, 0.12671268, 0.12671268, 0.12671268, 0.12671268, 0.12671268, 0.12671268, 0.12671268, 0.12671268, 0.12671268, 0.12671268, 0.12671268, 0.12671268, 0.12671268, 0.12671268, 0.12671268, 0.12671268, 0.12671268, 0.12671268, 0.12671268, 0.12671268, 0.12671268, 0.12671268, 0.12671268, 0.12671268, 0.12671268, 0.12671268, 0.12671268, 0.12671268, 0.12671268, 0.12671268, 0.12671268, 0.12671268, 0.12671268, 0.12671268, 0.12671268, 0.12671268, 0.12671268, 0.12671268, 0.12671268, 0.12671268, 0.12671268, 0.12671268, 0.12671268, 0.12671268, 0.12671268, 0.12671268, 0.12671268, 0.12671268, 0.12671268, 0.12671268, 0.12671268, 0.12671268, 0.12671268, 0.12671268, 0.12671268, 0.12671268, 0.12671268, 0.12671268, 0.12671268, 0.12671268, 0.12671268, 0.12671268, 0.12671268, 0.12671268, 0.12671268, 0.12671268, 0.12671268, 0.12671268, 0.12671268, 0.12671268, 0.12671268, 0.12671268, 0.12671268, 0.12671268, 0.12671268, 0.12671268, 0.12671268, 0.12671268, 0.12671268, 0.12671268, 0.12671268, 0.12671268, 0.12671268, 0.12671268, 0.12671268, 0.12671268, 0.12671268, 0.12671268, 0.12671268, 0.12671268, 0.12671268, 0.12671268, 0.12671268, 0.12671268, 0.12671268, 0.12671268, 0.12671268, 0.12671268, 0.12671268, 0.12671268, 0.12671268, 0.12671268, 0.12671268, 0.12671268, 0.12671268, 0.12671268, 0.12671268, 0.12671268, 0.12671268, 0.12671268, 0.12671268, 0.12671268, 0.12671268, 0.12671268], 'target_name': ['spectrum0', 'spectrum1', 'spectrum2', 'spectrum3', 'spectrum4', 'spectrum5', 'spectrum6', 'spectrum7', 'spectrum8', 'spectrum9', 'spectrum10', 'spectrum11', 'spectrum12', 'spectrum13', 'spectrum14', 'spectrum15', 'spectrum16', 'spectrum17', 'spectrum18', 'spectrum19', 'spectrum20', 'spectrum21', 'spectrum22', 'spectrum23', 'spectrum24', 'spectrum25', 'spectrum26', 'spectrum27', 'spectrum28', 'spectrum29', 'spectrum30', 'spectrum31', 'spectrum32', 'spectrum33', 'spectrum34', 'spectrum35', 'spectrum36', 'spectrum37', 'spectrum38', 'spectrum39', 'spectrum40', 'spectrum41', 'spectrum42', 'spectrum43', 'spectrum44', 'spectrum45', 'spectrum46', 'spectrum47', 'spectrum48', 'spectrum49', 'spectrum50', 'spectrum51', 'spectrum52', 'spectrum53', 'spectrum54', 'spectrum55', 'spectrum56', 'spectrum57', 'spectrum58', 'spectrum59', 'spectrum60', 'spectrum61', 'spectrum62', 'spectrum63', 'spectrum64', 'spectrum65', 'spectrum66', 'spectrum67', 'spectrum68', 'spectrum69', 'spectrum70', 'spectrum71', 'spectrum72', 'spectrum73', 'spectrum74', 'spectrum75', 'spectrum76', 'spectrum77', 'spectrum78', 'spectrum79', 'spectrum80', 'spectrum81', 'spectrum82', 'spectrum83', 'spectrum84', 'spectrum85', 'spectrum86', 'spectrum87', 'spectrum88', 'spectrum89', 'spectrum90', 'spectrum91', 'spectrum92', 'spectrum93', 'spectrum94', 'spectrum95', 'spectrum96', 'spectrum97', 'spectrum98', 'spectrum99', 'spectrum100', 'spectrum101', 'spectrum102', 'spectrum103', 'spectrum104', 'spectrum105', 'spectrum106', 'spectrum107', 'spectrum108', 'spectrum109', 'spectrum110', 'spectrum111', 'spectrum112', 'spectrum113', 'spectrum114', 'spectrum115', 'spectrum116', 'spectrum117', 'spectrum118', 'spectrum119', 'spectrum120', 'spectrum121', 'spectrum122', 'spectrum123', 'spectrum124', 'spectrum125', 'spectrum126', 'spectrum127', 'spectrum128', 'spectrum129', 'spectrum130', 'spectrum131', 'spectrum132', 'spectrum133', 'spectrum134', 'spectrum135', 'spectrum136', 'spectrum137', 'spectrum138', 'spectrum139', 'spectrum140', 'spectrum141', 'spectrum142', 'spectrum143', 'spectrum144', 'spectrum145', 'spectrum146', 'spectrum147', 'spectrum148', 'spectrum149', 'spectrum150', 'spectrum151', 'spectrum152', 'spectrum153', 'spectrum154', 'spectrum155', 'spectrum156', 'spectrum157', 'spectrum158', 'spectrum159', 'spectrum160', 'spectrum161', 'spectrum162', 'spectrum163', 'spectrum164', 'spectrum165', 'spectrum166', 'spectrum167', 'spectrum168', 'spectrum169', 'spectrum170', 'spectrum171', 'spectrum172', 'spectrum173', 'spectrum174', 'spectrum175', 'spectrum176', 'spectrum177', 'spectrum178', 'spectrum179', 'spectrum180', 'spectrum181', 'spectrum182', 'spectrum183', 'spectrum184', 'spectrum185', 'spectrum186', 'spectrum187', 'spectrum188', 'spectrum189', 'spectrum190', 'spectrum191', 'spectrum192', 'spectrum193', 'spectrum194', 'spectrum195', 'spectrum196', 'spectrum197', 'spectrum198', 'spectrum199', 'spectrum200', 'spectrum201', 'spectrum202', 'spectrum203', 'spectrum204', 'spectrum205', 'spectrum206', 'spectrum207', 'spectrum208', 'spectrum209', 'spectrum210', 'spectrum211', 'spectrum212', 'spectrum213', 'spectrum214', 'spectrum215', 'spectrum216', 'spectrum217', 'spectrum218', 'spectrum219', 'spectrum220', 'spectrum221', 'spectrum222', 'spectrum223', 'spectrum224', 'spectrum225', 'spectrum226', 'spectrum227', 'spectrum228', 'spectrum229', 'spectrum230', 'spectrum231', 'spectrum232', 'spectrum233', 'spectrum234', 'spectrum235', 'spectrum236', 'spectrum237', 'spectrum238', 'spectrum239']}
}
task_metainfo['qm9s']['std'] = list(np.array(task_metainfo['qm9s']['std']) * 0.315)

task_metainfo['data_with_spectrum'] = {}
task_metainfo['data_with_spectrum']['mean'] = list(np.zeros(100))
task_metainfo['data_with_spectrum']['std'] = list(np.ones(100)*1.43)

task_metainfo['abs_opv'] = {}
task_metainfo['abs_opv']['mean'] = list(np.zeros(181))
task_metainfo['abs_opv']['std'] = list(np.ones(181)*28507.39)

task_metainfo['ir_complex'] = {}
task_metainfo['ir_complex']['mean'] = list(np.zeros(199))
task_metainfo['ir_complex']['std'] = list(np.ones(199)*0.318) #  1.55 eV to 3.53 eV 

task_metainfo['tadf_norm'] = {}
task_metainfo['tadf_norm']['mean'] = list(np.zeros(500))
task_metainfo['tadf_norm']['std'] = list(np.ones(500)*0.25843)

task_metainfo['tadf_unnorm'] = {}
task_metainfo['tadf_unnorm']['mean'] = list(np.zeros(500))
task_metainfo['tadf_unnorm']['std'] = list(np.ones(500)*38587.537)

task_metainfo['mrtadf_norm'] = {}
task_metainfo['mrtadf_norm']['mean'] = list(np.zeros(500))
task_metainfo['mrtadf_norm']['std'] = list(np.ones(500)*0.212581)

task_metainfo['mrtadf_norm_350'] = {}
task_metainfo['mrtadf_norm_350']['mean'] = list(np.zeros(450))
task_metainfo['mrtadf_norm_350']['std'] = list(np.ones(450)*0.232962)


task_metainfo['mrtadf_unnorm'] = {}
task_metainfo['mrtadf_unnorm']['mean'] = list(np.zeros(500))
task_metainfo['mrtadf_unnorm']['std'] = list(np.ones(500)*14613.3747)

@register_task("mol_finetune_spec")
class UniMolSpecFinetuneTask(UnicoreTask):
    """Task for training transformer auto-encoder models."""

    @staticmethod
    def add_args(parser):
        """Add task-specific arguments to the parser."""
        parser.add_argument("data", help="downstream data path")
        parser.add_argument("--task-name", type=str, help="downstream task name")
        parser.add_argument(
            "--classification-head-name",
            default="classification",
            help="finetune downstream task name",
        )
        parser.add_argument(
            "--num-classes",
            default=1,
            type=int,
            help="finetune downstream task classes numbers",
        )
        parser.add_argument("--no-shuffle", action="store_true", help="shuffle data")
        parser.add_argument(
            "--conf-size",
            default=10,
            type=int,
            help="number of conformers generated with each molecule",
        )
        parser.add_argument(
            "--remove-hydrogen",
            action="store_true",
            help="remove hydrogen atoms",
        )
        parser.add_argument(
            "--remove-polar-hydrogen",
            action="store_true",
            help="remove polar hydrogen atoms",
        )
        parser.add_argument(
            "--max-atoms",
            type=int,
            default=256,
            help="selected maximum number of atoms in a molecule",
        )
        parser.add_argument(
            "--dict-name",
            default="dict.txt",
            help="dictionary file",
        )
        # parser.add_argument(
        #     "--finetune-from-model",
        #     default="",
        #     help="pretrain weight",
        # )
        parser.add_argument(
            "--only-polar",
            default=1,
            type=int,
            help="1: only reserve polar hydrogen; 0: no hydrogen; -1: all hydrogen ",
        )
        parser.add_argument(
            "--consistent-loss",
            default=0.0,
            type=float,
            help="add consistent loss",
        )
        parser.add_argument(
            "--weight-constant",
            default=20.0,
            type=float,
            help="add consistent loss",
        )
        parser.add_argument(
            "--finetune-mol-model",
            type=str,
            default=None, 
            help="pretrain encoder model path",
        ),
        parser.add_argument(
            "--todft",
            action='store_true',
            help="",
        )
    

    def __init__(self, args, dictionary):
        super().__init__(args)
        self.dictionary = dictionary
        self.seed = args.seed
        # add mask token
        self.mask_idx = dictionary.add_symbol("[MASK]", is_special=True)
        if self.args.only_polar > 0:
            self.args.remove_polar_hydrogen = True
        elif self.args.only_polar < 0:
            self.args.remove_polar_hydrogen = False
        else:
            self.args.remove_hydrogen = True
        if self.args.task_name in task_metainfo:
            # for regression task, pre-compute mean and std
            self.mean = task_metainfo[self.args.task_name]["mean"]
            self.std = task_metainfo[self.args.task_name]["std"]

    @classmethod
    def setup_task(cls, args, **kwargs):
        dictionary = Dictionary.load(os.path.join(args.data, args.task_name, args.dict_name))
        logger.info("dictionary: {} types".format(len(dictionary)))
        return cls(args, dictionary)

    def load_dataset(self, split, **kwargs):
        """Load a given dataset split.
        Args:
            split (str): name of the data scoure (e.g., train)
        """
        def PrependAndAppend(dataset, pre_token, app_token):
            dataset = PrependTokenDataset(dataset, pre_token)
            return AppendTokenDataset(dataset, app_token)

        split_path = os.path.join(self.args.data, self.args.task_name, split + ".lmdb")
        dataset = LMDBDataset(split_path)
        if split == "train":
            tgt_dataset = KeyDataset(dataset, "target")
            smi_dataset = KeyDataset(dataset, "smi")
            sample_dataset = ConformerSampleDataset(
                dataset, self.args.seed, "atoms", "coordinates"
            )
            dataset = AtomTypeDataset(dataset, sample_dataset)
        else:
            dataset = TTADataset(
                dataset, self.args.seed, "atoms", "coordinates", self.args.conf_size
            )
            dataset = AtomTypeDataset(dataset, dataset)
            tgt_dataset = KeyDataset(dataset, "target")
            smi_dataset = KeyDataset(dataset, "smi")

        if self.args.todft:
            ori_atoms_dataset = KeyDataset(dataset, "atoms")    
            ori_coord_dataset = KeyDataset(dataset, "coordinates")
            ori_src_dataset = TokenizeDataset(
                ori_atoms_dataset, self.dictionary, max_seq_len=self.args.max_seq_len
            )
            ori_src_dataset = PrependAndAppend(
                ori_src_dataset, self.dictionary.bos(), self.dictionary.eos()
            )
            ori_coord_dataset = FromNumpyDataset(ori_coord_dataset)
            ori_coord_dataset = PrependAndAppend(ori_coord_dataset, 0.0, 0.0)

        

        #######
        dataset = RemoveHydrogenDataset(
            dataset,
            "atoms",
            "coordinates",
            self.args.remove_hydrogen,
            self.args.remove_polar_hydrogen,
        )
        dataset = CroppingDataset(
            dataset, self.seed, "atoms", "coordinates", self.args.max_atoms
        )
        # dataset = NormalizeDataset(dataset, "coordinates", normalize_coord=True)
        src_dataset = KeyDataset(dataset, "atoms")
        src_dataset = TokenizeDataset(
            src_dataset, self.dictionary, max_seq_len=self.args.max_seq_len
        )
        coord_dataset = KeyDataset(dataset, "coordinates")
        
        src_dataset = PrependAndAppend(
            src_dataset, self.dictionary.bos(), self.dictionary.eos()
        )
        edge_type = EdgeTypeDataset(src_dataset, len(self.dictionary))
        coord_dataset = FromNumpyDataset(coord_dataset)
        coord_dataset = PrependAndAppend(coord_dataset, 0.0, 0.0)
        distance_dataset = DistanceDataset(coord_dataset)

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
                    "finetune_target": RawLabelDataset(tgt_dataset),
                },
                "smi_name": RawArrayDataset(smi_dataset),
                "ori_tokens": RightPadDataset(
                    ori_src_dataset,
                    pad_idx=self.dictionary.pad()
                ) if self.args.todft else None,
                "ori_coords": RightPadDatasetCoord(
                    ori_coord_dataset, 
                    pad_idx=0
                    ) if self.args.todft else None, 
            },
        )

        if not self.args.no_shuffle and split == "train":
            with data_utils.numpy_seed(self.args.seed):
                shuffle = np.random.permutation(len(src_dataset))

            self.datasets[split] = SortDataset(
                nest_dataset,
                sort_order=[shuffle],
            )
        else:
            self.datasets[split] = nest_dataset
    def build_model(self, args):
        from unicore import models

        model = models.build_model(args, self)

        if args.finetune_mol_model is not None:
                print("load pretrain model weight from...", args.finetune_mol_model)
                state = checkpoint_utils.load_checkpoint_to_cpu(
                    args.finetune_mol_model,
                )
                model.load_state_dict(state["model"], strict=False)
        return model
