#!/usr/bin/env python

from typing import List, Tuple, Dict, Any, Optional
from dataclasses import dataclass, field
import rdkit
from rdkit import Chem
from rdkit import RDLogger
import networkx as nx
import copy
from collections import defaultdict
import pickle
import gc  # del unused variables; gc.collect()
import numpy as np
from itertools import product, chain, combinations, combinations_with_replacement, permutations
import sys
import time
from pathlib import Path

import multiprocessing
from rdkit.Chem import AllChem
from rdkit.Chem.rdmolfiles import CanonicalRankAtoms
from ase.data import chemical_symbols, atomic_numbers  # 转换为元素

RDLogger.DisableLog("rdApp.*")
RDLogger.logger().setLevel(RDLogger.CRITICAL)

from unicore.data import Dictionary


from .hybrid_bond_order import infer_bond_orders_backtracking

import random
import torch 


_THIS_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _THIS_DIR.parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

try:
    from . import MolInfer as MI
except Exception:
    if str(_THIS_DIR) not in sys.path:
        sys.path.insert(0, str(_THIS_DIR))
    import MolInfer as MI



# ar_model_pth: /fs_mol/zhengcheng/fs_users/spectrum_develop/Chem-MLM/tests/moiety_languag/checkpoint_last.pt 
# property_model_pth: /fs_mol/zhengcheng/fs_ckps/spectrum/mrtadf_norm_350/0913_grid_absopv_spec_longtrain_epoch_1000_lr_0.0001_bsz_64_dropout_0_warmup_0.06_gpu_4_layers_15/checkpoint_best.pt 
# dict_pth: /fs_mol/zhengcheng/fs_users/spectrum_develop/Chem-MLM/tests/moiety_language/dict.txt 
# cg_dict_pth: /fs_mol/zhengcheng/fs_users/spectrum_develop/Chem-MLM/tests/moiety_language/cg_dict.txt 
# token_pth: /fs_mol/zhengcheng/fs_projects/electronic_spectrum/smis_data/token_data/

def _ntx_to_smi(G: nx.Graph, sanitize: bool = True, add_atom_map: bool = True,
                output_com: bool = True, com_filename: str = "test.com") -> str:
    """将networkx图转换为SMILES字符串，可选添加原子编号和生成.com文件

    Args:
        G: networkx图对象，包含原子和键信息
        sanitize: 是否对分子进行合理化检查
        add_atom_map: 是否在SMILES中添加原子编号
        output_com: 是否生成.com文件
        com_filename: .com文件名

    Returns:
        SMILES字符串（带或不带原子编号）
    """
    bond_dict = {
        1: Chem.rdchem.BondType.SINGLE,
        2: Chem.rdchem.BondType.DOUBLE,
        3: Chem.rdchem.BondType.TRIPLE,
        4: Chem.rdchem.BondType.AROMATIC
    }

    # 将networkx图转为RDKit Mol对象
    mol = Chem.RWMol()

    # 添加原子，保持与G中的顺序一致
    node_list = sorted(G.nodes())
    for node in node_list:
        data = G.nodes[node]
        atom = Chem.Atom(int(data['Z']))
        if add_atom_map:
            atom.SetAtomMapNum(node + 1)  # 原子编号从1开始
        mol.AddAtom(atom)

    # 添加键
    for u, v, data in G.edges(data=True):
        bond_type = bond_dict.get(data['bond_type'], Chem.BondType.SINGLE)
        mol.AddBond(int(u), int(v), bond_type)

    mol = mol.GetMol()

    # if sanitize:
    #     try:
    #         Chem.SanitizeMol(mol)
    #     except Exception as e:
    #         print(f"[_ntx_to_smi] Sanitization failed: {e}")
    #         return ""

    # 生成SMILES
    smiles = Chem.MolToSmiles(mol, canonical=False)  # 不使用canonical保持原子顺序

    # 生成.com文件（基于2D坐标）- 标准Gaussian格式
    if output_com:
        try:
            # 生成2D坐标
            AllChem.Compute2DCoords(mol)
            conf = mol.GetConformer()

            # 写入标准Gaussian .com文件
            with open(com_filename, 'w') as f:
                # 路由行（计算方法和基组）
                f.write("%chk=test.chk\n")
                f.write("# HF/3-21G\n")
                f.write("\n")

                # 标题行
                f.write("Generated from networkx graph\n")
                f.write("\n")

                # 电荷和自旋多重度
                f.write("0 1\n")

                # 写入原子坐标（保持与G中的顺序一致）
                # 格式：元素符号  x  y  z
                for idx, node in enumerate(node_list):
                    data = G.nodes[node]
                    symbol = chemical_symbols[int(data['Z'])]
                    pos = conf.GetAtomPosition(idx)
                    f.write(f" {symbol:<2s}  {pos.x:12.8f}  {pos.y:12.8f}  {pos.z:12.8f}\n")

                # 空行结束分子规格部分
                f.write("\n")

        except Exception as e:
            pass

    return smiles


class Init_traj(object):
    """初始化轨迹，从token库环类体系两两组合，随机采样n_samples个初始分子, donor """
    def __init__(self, token_library_pth: str, n_samples: int, spectrum_y: List, properties: Dict):
        with open(token_library_pth, 'rb') as f:
            token_library = pickle.load(f)
        self.full_token_library = [self._check_ring(self._token_2_ntx(token)) for token in token_library]
        self.ring_token_library = self._select_rings(self.full_token_library)
        self.n_samples = n_samples
        self.bond_dict = {
                1: Chem.rdchem.BondType.SINGLE,
                2: Chem.rdchem.BondType.DOUBLE,
                3: Chem.rdchem.BondType.TRIPLE,
                4: Chem.rdchem.BondType.AROMATIC
            }
        # 仅在需要时采样初始轨迹（worker进程可能传入 n_samples=0）
        if self.n_samples and self.n_samples > 0:
            self.init_trajectories = self._Sample_initial_traj(spectrum_y, properties)  # 初始轨迹列表 
        else:
            self.init_trajectories = []
        
    #################################
    # utils functions 
    #################################
    def _calc_remain_bond_order(self, u, v, edge_types):
        bond_u, bond_v =  0, 0 
        for key in edge_types.keys():
            if u in key and v in key:
                continue
            if u in key:
                bond_u += edge_types[key]
            elif v in key:
                bond_v += edge_types[key]
        return bond_u, bond_v 

    def _calc_fused_site_fp(self, atoms: List) -> str: 
        '''atoms 完全按图连接排序'''
        if len(atoms) < 3:
            anchor_fea = [(atom[0], atom[1], atom[2], atom[3]) for atom in atoms]
            anchor_fea.sort(reverse=True)
        else:
            assert len(atoms) == 3, "Only tri-atom fused anchors are supported for fingerprint calculation." 
            _anchor_fea = [(atom[0], atom[1], atom[2], atom[3]) for atom in atoms] 
            center_fea = _anchor_fea[1]  # 中心原子特征
            nei_fea = [_anchor_fea[0], _anchor_fea[2]]  # 两端原子特征
            nei_fea.sort(reverse=True)  # 两端原子特征排序 
            anchor_fea = [nei_fea[0], center_fea, nei_fea[1]]  # 最终排序：端-中心-端
        return  '_'.join([f'{fea[0]}*{fea[1]}*{fea[2]}*{fea[3]}' for fea in anchor_fea])

    def _calc_conn_site(self, atoms: List) -> List:
        return [atom[4] - atom[2] for atom in atoms]  # degree_in_mol - degree_in_funcgroup 
    

    def _find_triple_fused_subclusters(self, cluster: Tuple, cluster_type: Tuple, intermediate_clusters: List[Tuple], covalent_matrix: List[List[int]]) -> List[Tuple]:
        '''在多原子稠合锚点中寻找三原子子簇''' 
        if len(cluster) < 3:
            return [cluster]  # 无法拆解，返回原簇
        elif all(c_type == 3 for c_type in cluster_type): # 所有的都是双原子稠合 
            assert len(cluster) < 6 , "don't support more than three double-fused atoms in a single functional group."
            # 寻找nblist均在cluster的idx
            dual_idx = []
            for idx in cluster:
                if len([x for x in np.where(np.array(covalent_matrix)[idx] == 1)[0].tolist() if x in cluster]) == 2: # 寻找非多环共享邻居原子 
                    dual_idx.append(idx) 
            sub_clusters = []
            for idx in cluster:
                nei_idx = [x for x in np.where(np.array(covalent_matrix)[idx] == 1)[0].tolist() if x in cluster] # 寻找非多环共享邻居原子 
                for _nei_idx in nei_idx:
                    if _nei_idx not in dual_idx or idx not in dual_idx:
                        sub_clusters.append(tuple(sorted([idx, _nei_idx])))
            return list(set(sub_clusters))  # 返回所有子簇, 去除重复项
        else:
            dual_idx = [idx for _idx, idx in enumerate(cluster) if sum(idx in intermediate_cluster for intermediate_cluster in intermediate_clusters) == 2 and cluster_type[_idx] == 5] # 寻找多环共享原子 （属于两个以上环 & 为边的中心）
            added_idx = set(); sub_clusters = []
            for idx in dual_idx:
                nei_idx = [x for x in np.where(np.array(covalent_matrix)[idx] == 1)[0].tolist() if x in cluster] # 寻找非多环共享邻居原子 
                # if len(nei_idx) != 2:
                #     import pdb; pdb.set_trace()
                if len(nei_idx) > 2:
                    nei_idx = [nei for nei in nei_idx if nei not in dual_idx] # 进一步排除掉多环共享原子

                assert len(nei_idx) == 2, "Only double-fused atoms with two neighbors can form triple-fused anchors." 
                sub_clusters.append(tuple([nei_idx[0], idx, nei_idx[1]])); added_idx.update({idx, nei_idx[0], nei_idx[1]}) 
            # 寻找剩余未被添加的原子 
            remaining_idx = [idx for idx in cluster if idx not in added_idx] 
            # step 1: 寻找是否仍有三原子（type=5）的原子 
            for idx in remaining_idx:
                if cluster_type[cluster.index(idx)] == 5:
                    next_idx = [nei for nei in np.where(np.array(covalent_matrix)[idx] == 1)[0].tolist() if nei in cluster] 
                    assert len(next_idx) == 2, "Only double-fused atoms with two neighbors can form triple-fused anchors."
                    sub_clusters.append(tuple(sorted([next_idx[0], idx]))); sub_clusters.append(tuple(sorted([idx, next_idx[1]])))
                    added_idx.update({idx, next_idx[0], next_idx[1]})
            remaining_idx = [idx for idx in cluster if idx not in added_idx] 
            # step 2: 寻找双原子（type=3）的原子
            for idx in remaining_idx:
                next_idx = [nei for nei in np.where(np.array(covalent_matrix)[idx] == 1)[0].tolist() if nei in cluster and nei not in added_idx] # 三原子外的双原子（不可能与三原子共享原子）
                sub_clusters.extend(tuple(sorted([idx, _next_idx])) for _next_idx in next_idx) 
            return list(set(sub_clusters)) # 返回所有子簇, 去除重复项 

    def _decompose_nodes(self, site_clusters: List[Tuple], intermediate_clusters: List[Tuple], covalent_matrix: List[List[int]], intermediate_and_global_acceptor_sites: List[Tuple]) -> Tuple[List[Tuple], List[Tuple]]:
        '''将多原子稠合锚点拆解为三原子 & 双原子锚点'''
        node_type = {anchor_idx : anchor_type for anchor_idx, anchor_type in intermediate_and_global_acceptor_sites}
        double_fused_anchors = [cluster for cluster in site_clusters if len(cluster) == 2] # 本征双原子稠合锚点  
        _multiple_sites = [tuple(cluster) for cluster in site_clusters if len(cluster) > 2] # 多原子稠合锚点 
        _multiple_site_types = [tuple([node_type[idx] for idx in cluster]) for cluster in _multiple_sites]
        _anchors = list(chain.from_iterable(
            self._find_triple_fused_subclusters(cluster, cluster_type, intermediate_clusters, covalent_matrix) for cluster, cluster_type in zip(_multiple_sites, _multiple_site_types)
        )) # 基于chain 收集anchor 
        triple_fused_anchors = [anchor for anchor in _anchors if len(anchor) == 3]
        double_fused_anchors += [anchor for anchor in _anchors if len(anchor) == 2]
        return double_fused_anchors, triple_fused_anchors 

    def _check_ring(self, token: Dict) -> Dict:
        '''判断token是否为环类'''
        mol = Chem.MolFromSmiles(token['smi'])
        ring_info = mol.GetRingInfo()
        token['is_ring'] = ring_info.NumRings() > 0 
        return token

    def _extract_donor_docking_info(self, token: Dict) -> str: 
        # 给体锚点数目，给体锚点类型最大值，是否为环 
        num_anchor = len(token['curr_donor_anchors']) 
        max_anchor_type = max([token['atoms'][idx][1] for idx in token['curr_donor_anchors']])
        ring_flag = 1 if token['is_ring'] else 0
        return str(num_anchor) + '_' + str(max_anchor_type) + '_' + str(ring_flag) 

    def _convert_anchor_to_cg(self, anchor_idx: Tuple, intermediate_clusters: List[int]) -> Tuple:
        curr_anchor = anchor_idx[0]; cg_type = anchor_idx[1]
        if len(curr_anchor) == 3: # 三原子稠合存在两个cg
            cg_idx_0 = [ii for ii, cluster in enumerate(intermediate_clusters) if curr_anchor[0] in cluster and curr_anchor[1] in cluster]
            cg_idx_1 = [ii for ii, cluster in enumerate(intermediate_clusters) if curr_anchor[1] in cluster and curr_anchor[2] in cluster]
            assert len(cg_idx_0) == 1 and len(cg_idx_1) == 1, "Failed to locate coarse-grained indices for triple-fused anchor." 
            return ((cg_idx_0[0], cg_idx_1[0]), cg_type)
        else:
            cg_idx = [ii for ii, cluster in enumerate(intermediate_clusters) if all(atom in cluster for atom in curr_anchor)] 
            assert len(cg_idx) == 1, "Failed to locate coarse-grained index for double-fused anchor."
            return ((cg_idx[0],), cg_type)


    def _calc_cycle_atom_map(self, donor_edges: List) -> Dict:
        n_donor_atoms = max([max(u, v) for u, v, data in donor_edges]) + 1 
        covalent_max = np.zeros((n_donor_atoms, n_donor_atoms), dtype=int)
        for u, v, data in donor_edges:
            covalent_max[u, v], covalent_max[v, u] = 1, 1  # 共价键连接 
        try:
            atom_cycle = nx.cycle_basis(nx.from_numpy_array(covalent_max))[0]  # 计算环信息 
        except Exception:
            raise
        cycle_atom_map = {atom_cycle[-1]: atom_cycle[0]}  # 环内原子映射
        for i in range(len(atom_cycle) -1):
            cycle_atom_map[atom_cycle[i]] = atom_cycle[i + 1] 
        return cycle_atom_map 

    def _locate_double_bond_anchor_idx(self, edge_type_dict: Dict, anchor_idx: List) -> List: 
        '''根据受体锚点位置，确认双键位置'''
        if edge_type_dict[tuple(sorted([anchor_idx[0], anchor_idx[1]]))] == 2: # idx 1 必然为中间原子
            return [0, 1]
        elif edge_type_dict[tuple(sorted([anchor_idx[1], anchor_idx[2]]))] == 2:
            return [1, 2]
        else:
            return []


    def _calc_anchor_fp(self, anchor_idx: Tuple, nodes: List) -> str:
        '''基于受体锚点的fp, 便于和给体的给体锚点指纹比对'''
        anchor_fea = [(node['anchor'], node['Z'], node['valence_in_mol'], node['degree_in_mol'], node['valence_in_funcgroup'], node['degree_in_funcgroup']) for idx, node in nodes if idx in anchor_idx]
        anchor_fea.sort(reverse=True)
        return anchor_fea  

    def _remove_redundant_donor_edges(self, edges: List) -> List: 
        n_atoms = max([max(u, v) for u, v, data in edges]) + 1 
        covalent_max = np.zeros((n_atoms, n_atoms), dtype=int)
        edges_type = {tuple(sorted([u, v])): data['bond_type'] for u, v, data in edges}  # donor边类型字典
        for u, v, data in edges:
            covalent_max[u, v], covalent_max[v, u] = 1, 1  # 共价键连接 
        for idx in range(n_atoms):
            neighbors = np.where(covalent_max[idx] == 1)[0].tolist() 
            if len(neighbors) != 3:
                continue
            u, v, k = neighbors 
            if sum([edges_type[tuple(sorted([idx, u]))] , edges_type[tuple(sorted([idx, v]))], edges_type[tuple(sorted([idx, k]))]]) > 4:  # 存在双键 + 双键 + 单键
                if edges_type[tuple(sorted([idx, u]))] == 2:
                    edges_type[tuple(sorted([idx, u]))] = 1  # 降级为单键
                elif edges_type[tuple(sorted([idx, v]))] == 2:
                    edges_type[tuple(sorted([idx, v]))] = 1  # 降级为单键 
        return [(u, v, {'bond_type': bond_type}) for (u, v), bond_type in edges_type.items()] # 返回更新后的边列表 
        
    def _adjust_donor_edge_types(self, donor_edges: List, cycle_atom_map: Dict, donor_anchor_idx: Tuple) -> List[Tuple]:
        _donor_edges = []
        donor_edge_type = {tuple(sorted([u, v])): data['bond_type'] for u, v, data in donor_edges}  # donor边类型字典
        try:
            if donor_edge_type[tuple(sorted([donor_anchor_idx[0], donor_anchor_idx[1]]))] == 2:
                return donor_edges  # 默认不变
        except Exception as exc:
            print(f'error {donor_anchor_idx} not found in donor_edge_type: {exc}')
            raise

        for u, v, data in donor_edges:
            try:
                mapped_key = tuple(sorted([cycle_atom_map[u], cycle_atom_map[v]]))
                _donor_edges.append((u, v, {'bond_type': donor_edge_type[mapped_key]}))
            except Exception:
                raise
        return _donor_edges

        
    def _select_rings(self, token_library: Dict) -> List:
        """从token库中选择稠合环体系"""
        def _check_multi_anchor_ring(atoms: List) -> bool:
            ring_atom_idx = [idx for idx, atom in enumerate(atoms) if atom[1] > 0]  # 三原子稠合锚点
            return len(ring_atom_idx) >= 3  # 环内至少包含三个位点 
        return [(idx, token) for idx, token in enumerate(token_library) if len(token['curr_donor_anchors']) > 1 and _check_multi_anchor_ring(token['atoms'])] 
    
    def _extract_anchor_info(self, token: Dict) -> Tuple:
        _atoms = [token['atoms'][idx] for idx in token['curr_donor_anchors']]
        return [[atom[0], atom[1], atom[4], atom[5]] for atom in _atoms]  # Z & anchor type & degree in mol & valence in mol

    def _check_fusion_anchors_compatibility(self, token1: Dict, token2: Dict) -> bool: 
        atoms_1 = self._extract_anchor_info(token1); atoms_2 = self._extract_anchor_info(token2)
        return sorted(atoms_1) == sorted(atoms_2)

    def _check_resonance_structure(self, ntx: Dict, ring_type) -> bool:
        return all([node['degree_in_funcgroup'] == 2 and node['valence_in_funcgroup'] == 3 for idx, node in ntx.nodes(data=True)]) and ring_type == 1  

    def _match_anchors(self, token1: Dict, token2: Dict) -> Tuple:
        local_acceptor_anchor_idx = token1['curr_donor_anchors']  # acceptor anchor idx  
        _local_donor_anchor_idx = token2['curr_donor_anchors']  # donor anchor idx  
        atoms_1 = self._extract_anchor_info(token1); atoms_2 = self._extract_anchor_info(token2)    
        if atoms_1[0] == atoms_2[0]:  # 直接对应
            local_donor_anchor_idx = _local_donor_anchor_idx
        else:  # 需要交换
            local_donor_anchor_idx = _local_donor_anchor_idx[::-1]
        return local_acceptor_anchor_idx, local_donor_anchor_idx

    def _correct_anchor_order(self, token: Dict) -> Dict:
        anchors = token['curr_donor_anchors'] # 比如 [0, 1, 5]
        if len(anchors) == 3:
            # 1. 计算这三个原子两两之间的连接数 (局部度数)
            # 建立一个只针对这三个原子的计数器
            local_degree = {idx: 0 for idx in anchors}
            anchor_set = set(anchors)
            for b1, b2, _ in token['bonds']:
                if b1 in anchor_set and b2 in anchor_set:
                    local_degree[b1] += 1
                    local_degree[b2] += 1
            
            # 2. 寻找度为 2 的那个点作为中心
            center_idx = None
            for idx, degree in local_degree.items():
                if degree == 2:
                    center_idx = idx
                    break
            
            # 3. 结果重排：[端点1, 中心, 端点2]
            if center_idx is not None:
                ends = [idx for idx in anchors if idx != center_idx]
                token['curr_donor_anchors'] = [ends[0], center_idx, ends[1]]
                
            else:
                # 如果没找到度为2的点，说明这三个原子不连续（可能中间隔了别的原子）
                raise ValueError(f"Selected anchors {anchors} are not a contiguous tri-atom unit.")
                
        return token


    def _token_2_ntx(self, token: Dict) -> Dict:
        '''将token转换为networkx图，保留所有锚点特征信息'''
        ntx = nx.Graph()

        # 添加节点 (保留token中的所有原子特征)
        for i, atom_data in enumerate(token['atoms']):
            ntx.add_node(i,
                        Z=atom_data[0],                    # 原子序数
                        anchor=atom_data[1],                # 锚点类型 (0-5)
                        degree_in_funcgroup=atom_data[2],   # 官能团内连接度
                        valence_in_funcgroup=atom_data[3],  # 官能团内价态
                        degree_in_mol=atom_data[4],         # 分子内连接度
                        valence_in_mol=atom_data[5])        # 分子内价态                

        # 添加边 (保留键类型信息)
        for bond in token['bonds']:
            ntx.add_edge(bond[0], bond[1], bond_type=bond[2])
        
        token['atom_ntx'] = ntx
        
        # 检查anchor 顺序， 不能不连续
        token = self._correct_anchor_order(token)
        return token 
    
    def _nx_2_mol(self, G: nx.Graph) -> Chem.Mol:
        """将networkx图转为RDKit Mol对象"""
        mol = Chem.RWMol()

        # 添加原子
        for node, data in G.nodes(data=True):
            atom = Chem.Atom(int(data['Z']))
            mol.AddAtom(atom)

        for u, v, data in G.edges(data=True):
            bond_type = self.bond_dict.get(data['bond_type'], Chem.BondType.SINGLE)
            mol.AddBond(int(u), int(v), bond_type)
        return mol.GetMol()

    def _get_3d_coordinates(self, ntx: Dict) -> np.ndarray:
        def _check_bond(coords, bonds):
            for a1, a2, _ in bonds:
                dist = np.linalg.norm(coords[a1] - coords[a2])
                if dist > 1.9:
                    return False
            return True

        def _check_symbols(symbol0, symbol1):
            return all([s0 == s1 for s0, s1 in zip(symbol0, symbol1)])
        
        try:
            mol = self._nx_2_mol(ntx) # 转换为非canonical mol
            Chem.SanitizeMol(mol)
            
            symbol_0 = [atom.GetSymbol() for atom in mol.GetAtoms()]
            symbol_1 = [chemical_symbols[node['Z']] for idx, node in ntx.nodes(data=True)]
            
            assert _check_symbols(symbol_0, symbol_1), "Atom symbols do not match between networkx graph and RDKit molecule."
            mol = Chem.AddHs(mol)
            bonds = [(bond.GetBeginAtomIdx(), bond.GetEndAtomIdx(), bond.GetBondType()) for bond in mol.GetBonds()]
            params = AllChem.ETKDGv3()
            params.randomSeed = 0xf00d
            AllChem.EmbedMolecule(mol, params)
            AllChem.UFFOptimizeMolecule(mol, maxIters=100)
            conf = mol.GetConformer()
            coords = np.array([list(conf.GetAtomPosition(i)) for i in range(mol.GetNumAtoms())])
            symbols = [atom.GetSymbol() for atom in mol.GetAtoms()]
            if not _check_bond(coords, bonds):
                return [] # 避免不合理结构
            else:
                return np.array([cc for cc, ss in zip(coords, symbols) if ss != 'H'], dtype=np.float32)  # 去除氢原子坐标  
        except:
            return []  # 避免不合理结构 
        
    def _calc_cg_node_feature(self, intermediate_ntx: Dict, intermediate_cluster: List[Tuple]) -> List: 
        atom_features = self._get_atom_features(intermediate_ntx)  # 基于anchor类型获取原子特征
        return [self._static_unsaturated_anchors([atom_features[idx] for idx in cluster]) for cluster in intermediate_cluster]
    
    def _calc_cg_edge(self, acceptor_cg_anchor: Tuple, cg_edge: List, n_cgs: int) -> List:
        cg_edge = copy.deepcopy(cg_edge) 
        for u in acceptor_cg_anchor[0]:
            cg_edge.append((u, n_cgs, acceptor_cg_anchor[1]))
        return cg_edge
    
    def _get_cg_idx(self, intermediate_cluster: List[Tuple], acceptor_anchor: List) -> List[int]:
        intermediate_anchor = [anchor[0] for anchor in acceptor_anchor] # 中间体anchor原子idx  
        intermediate_anchor_type = [anchor[1] for anchor in acceptor_anchor]  # 中间体anchor类型 
        cg_ids = []; cg_types = []
        for idx, anchor in enumerate(intermediate_anchor):
            if anchor > 2:
                _cg_id_0 = [i for i, cluster in enumerate(intermediate_cluster) if anchor[0] in cluster and anchor[1] in cluster]
                _cg_id_1 = [i for i, cluster in enumerate(intermediate_cluster) if anchor[1] in cluster and anchor[2] in cluster] 
                assert len(_cg_id_0) == 1 and len(_cg_id_1) == 1, "Cannot locate coarsegrained idx for the given acceptor anchor."
                cg_ids.append(tuple([_cg_id_0[0], _cg_id_1[0]]))  # 三原子稠合锚点 
                cg_types.append(intermediate_anchor_type[idx])
            else:
                _cg_id = [i for i, cluster in enumerate(intermediate_cluster) if all([atom_idx in cluster for atom_idx in anchor])]
                assert len(_cg_id) == 1, "Cannot locate coarsegrained idx for the given acceptor anchor."
                cg_ids.append(tuple(_cg_id))
                cg_types.append(intermediate_anchor_type[idx]) 
        return cg_ids, cg_types 

    def _get_atom_features(self, ntx: Dict) -> np.ndarray:
        '''基于traj_data获取原子特征, 单键连接'''
        return [max(node['anchor'], 0) for idx, node in ntx.nodes(data=True)]  # 基于anchor类型获取原子特征 

    def _get_full_atom_features(self, ntx: Dict) -> np.ndarray: 
        return [
            tuple([max(node['anchor'],0), node['degree_in_funcgroup'], node['valence_in_funcgroup'], node['degree_in_mol'], node['valence_in_mol']])
            for idx, node in ntx.nodes(data=True)
            ]  # 基于anchor类型获取原子特征
    
    def _get_coarsegrained_coordinates(self, traj_data: Dict) -> np.ndarray:
        coords = np.array(traj_data['coordinates'])  # 原子坐标 
        return np.array([coords[list(idx)].mean(axis=0) for idx in traj_data['cg_cluster']], dtype=np.float32)  # 基于粗粒化idx获取粗粒化坐标

    def _ntx_2_smiles(self, G: Dict, sanitize: bool = True) -> str: 
        '''将ntx图转换为canonical smiles'''  
        mol = self._nx_2_mol(G)
        Chem.SanitizeMol(mol) if sanitize else None 
        return Chem.MolToSmiles(mol, canonical=True)  


    def _static_unsaturated_anchors(self, atom_features: List[int]) -> List[int]:
        return [
            atom_features.count(0),  # 不连接锚点数  
            atom_features.count(1),  # 单键连接锚点数
            atom_features.count(4),  # 双键连接锚点数
            atom_features.count(2),  # 单原子稠合锚点数
            atom_features.count(3),  # 双原子稠合锚点数
            atom_features.count(5)   # 三原子稠合锚点数 
        ]
    
    ##################################
    # intermediate functions  
    ##################################
    def _Match_candidate_tokens(self, acceptor_anchor_fp: List[int]) -> List[int]:
        """根据受体锚点指纹匹配可供选择的donor token id

        Args:
            acceptor_anchor_fp: 受体锚点指纹

        Returns:
            candidate_token_ids: 可供选择的donor token id 列表
        """
        candidate_token_ids = [] # 需要进一步修改
        acceptor_fused_fp = self._calc_fused_site_fp(acceptor_anchor_fp)
        for token_id, token in enumerate(self.full_token_library):
            if acceptor_anchor_fp[0][0] in (2, 3, 5): # 稠合类锚点,
                donor_fused_fp = self._calc_fused_site_fp([[atom[1], atom[0], atom[5], atom[4], atom[3], atom[2]] for idx, atom in enumerate(token['atoms']) if idx in token['curr_donor_anchors']])
                if donor_fused_fp == acceptor_fused_fp:
                    candidate_token_ids.append(token_id)
            else: # 连接类锚点
                num_conn = self._calc_conn_site([atom for idx, atom in enumerate(token['atoms']) if idx in token['curr_donor_anchors']])
                if acceptor_anchor_fp[0][0] == 1:
                    if token['atoms'][token['curr_donor_anchors'][0]][1] == 1 or (num_conn[0] > 1 and token['atoms'][token['curr_donor_anchors'][0]][1] == 4) : # 默认原子不可能同时两根双键
                        candidate_token_ids.append(token_id)
                else:
                    if token['atoms'][token['curr_donor_anchors'][0]][1] == 4:
                        candidate_token_ids.append(token_id)

        return candidate_token_ids


    def _Calc_cg_edge(self, acceptor_cg_anchors: List, cg_edges: List) -> List:
        n_cgs = max([max(u,v) for u, v, _ in cg_edges]) + 1 if len(cg_edges) > 0 else 1 
        return [self._calc_cg_edge(acceptor_cg_anchor, cg_edges, n_cgs) for acceptor_cg_anchor in acceptor_cg_anchors] 
        
    def _Update_nodes(self, intermediate_nodes: List, acceptor_anchor: Tuple, donor_anchor_idx: Tuple, donor_nodes: List) -> Tuple[Dict, Tuple]: 
        '''基于acceptor anchor & donor anchor 更新节点信息，需要同时考虑给受体锚点类型'''
        intermediate_nodes = copy.deepcopy(intermediate_nodes); donor_nodes = copy.deepcopy(donor_nodes) 
        intermediate_nodes = [node for node_idx, node in intermediate_nodes]
        intermediate_acceptor_anchor_idx, acceptor_anchor_type = acceptor_anchor # 受体idx,  锚点类型
        
        # 更新受体 
        for idx in intermediate_acceptor_anchor_idx:
            intermediate_nodes[idx].update({'anchor': -intermediate_nodes[idx]['anchor'], 'degree_in_funcgroup': intermediate_nodes[idx]['degree_in_funcgroup'] + 1, 'valence_in_funcgroup': intermediate_nodes[idx]['valence_in_funcgroup'] + 1})  # 更新anchor类型 & 连接度 & 价态
            if acceptor_anchor_type in (4, -4) and donor_nodes[donor_anchor_idx[0]][1]['anchor'] == 4: 
                intermediate_nodes[idx].update({'valence_in_funcgroup': intermediate_nodes[idx]['valence_in_funcgroup'] + 1})  # 双键连接锚点，调整价态# 双键连接锚点，调整价态

        # 更新给体 
        if acceptor_anchor_type == 2 or acceptor_anchor_type == 3 or acceptor_anchor_type == 5:  # 稠合锚点 
            _donor_nodes = [node for idx, node in donor_nodes if idx not in donor_anchor_idx] # 去除donor anchor节点
            node_map_fused = {donor_idx: acceptor_idx for donor_idx, acceptor_idx in zip(donor_anchor_idx, intermediate_acceptor_anchor_idx)} # donor anchor -> acceptor anchor 映射 
            _node_unfused = [idx for idx in range(len(donor_nodes)) if idx not in donor_anchor_idx]  # donor 非anchor节点列表 
            node_unfused = {node_idx: idx + len(intermediate_nodes) for idx, node_idx in enumerate(_node_unfused)}  # donor 非anchor节点映射 
            next_cluster = [node_unfused[idx] if idx not in donor_anchor_idx else node_map_fused[idx] for idx in range(len(donor_nodes))]  # 更新下一个原子簇索引     
        else: # 连接锚点，均要考虑饱和后才停止连接
            conn_idx = donor_anchor_idx[0] # 仅连接一个锚点 
            _donor_nodes = [node for idx, node in donor_nodes]
            _donor_anchor_type = _donor_nodes[conn_idx]['anchor'] # 检查donor & acceptor 锚点类型 
            _donor_nodes[conn_idx].update({'anchor': -_donor_anchor_type, 'degree_in_funcgroup': _donor_nodes[conn_idx]['degree_in_funcgroup'] + 1, 'valence_in_funcgroup': _donor_nodes[conn_idx]['valence_in_funcgroup'] + 1}) 
            if acceptor_anchor_type in (4, -4) and _donor_anchor_type in (4, -4): _donor_nodes[conn_idx].update({'valence_in_funcgroup': _donor_nodes[conn_idx]['valence_in_funcgroup'] + 1})  # 双键连接锚点，调整价态  
            next_cluster = np.arange(len(donor_nodes)) + len(intermediate_nodes)  # 更新下一个原子簇索引 
        update_nodes = [node for node in intermediate_nodes] + list(_donor_nodes)  # 更新节点列表
        return [(idx, node) for idx, node in enumerate(update_nodes)], list(next_cluster) 
    
    def _Update_edges(self, intermediate_ntx: Dict, acceptor_anchor: Tuple, donor_anchor_idx: Tuple, donor_ntx: Dict, reasonance_donor: bool) -> List[Dict]:
        '''基于acceptor anchor & donor anchor 更新边信息'''
        intermediate_edges = copy.deepcopy(intermediate_ntx.edges(data=True)); donor_edges = copy.deepcopy(donor_ntx.edges(data=True)) 
        intermediate_nodes = copy.deepcopy(intermediate_ntx.nodes(data=True)); donor_nodes = copy.deepcopy(donor_ntx.nodes(data=True))
        n_acceptor_atoms, n_donor_atoms = len(intermediate_nodes), len(donor_nodes)  
        
        intermediate_acceptor_anchor_idx, acceptor_anchor_type = acceptor_anchor # 受体idx, 受体global idx, 锚点类型
          
        intermediate_edges_type = {tuple(sorted([u, v])): data['bond_type'] for u, v, data in intermediate_edges}  # 中间体边类型字典 
        donor_edges_type = {tuple(sorted([u, v])): data['bond_type'] for u, v, data in donor_edges}  # donor边类型字典 
        
        if acceptor_anchor_type == 2 or acceptor_anchor_type == 3 or acceptor_anchor_type == 5:  # 多原子稠合锚点
            node_map_fused = {donor_idx: acceptor_idx for donor_idx, acceptor_idx in zip(donor_anchor_idx, intermediate_acceptor_anchor_idx)} # donor anchor -> acceptor anchor 映射
            _node_unfused = [idx for idx in range(n_donor_atoms) if idx not in donor_anchor_idx]  # donor 非anchor节点列表
            node_unfused = {node_idx: idx + n_acceptor_atoms for idx, node_idx in enumerate(_node_unfused)}  # donor 非anchor节点映射
        else:
            node_unfused = {idx: idx + n_acceptor_atoms for idx in range(n_donor_atoms)} # donor 非anchor节点映射 

        if reasonance_donor and acceptor_anchor_type in (3, 5):  # 若给体存在共振结构， 可能需要调整donor边的bond type
            cycle_atom_map = self._calc_cycle_atom_map(donor_edges) 
            if len(donor_anchor_idx) == 3:  # 三原子稠合锚点, 受体单双键和给体单双键要一致 
                double_anchor_idx = self._locate_double_bond_anchor_idx(intermediate_edges_type, intermediate_acceptor_anchor_idx) # 根据受体锚点位置，确认双键位置
                _donor_anchor_idx = [donor_anchor_idx[i] for i in double_anchor_idx]
            else:
                _donor_anchor_idx = donor_anchor_idx 
            # 调整双键，保证与受体一致
            donor_edges = self._adjust_donor_edge_types(donor_edges, cycle_atom_map, tuple(sorted(_donor_anchor_idx))) if len(_donor_anchor_idx) > 0 else donor_edges  

        # 添加donor的edges 
        if acceptor_anchor_type == 2 or acceptor_anchor_type == 3 or acceptor_anchor_type == 5:  # 多原子稠合锚点    
            _donor_edges = []
            for u, v, data in donor_edges: 
                _u = node_map_fused[u] if u in node_map_fused else node_unfused[u]
                _v = node_map_fused[v] if v in node_map_fused else node_unfused[v] 
                if u in node_map_fused and v in node_map_fused:
                    _key = tuple(sorted([_u, _v]))
                    if _key in intermediate_edges_type:
                        bond_type = intermediate_edges_type[_key]
                    else:
                        bond_type = data['bond_type']
                else:
                    bond_type = data['bond_type']
                _donor_edges.append((_u, _v, {'bond_type': bond_type}))  # ！！！！ step 1: 双原子保证必须为双键；三原子保证单双键交替和受体一致；step 2: 稠合过程中，选择较小的bond type 
            
        else:
            _donor_edges = [
                (node_unfused[u],
                 node_unfused[v],
                 data)
                for u, v, data in donor_edges
            ]
            
            bond_type = 1 if acceptor_anchor_type == 1 else 2  # 连接锚点选择 单键或双键连接, acceptor_anchor_type type 4优先双键，连接后降级为单键
            _donor_edges.append((acceptor_anchor[0][0], node_unfused[donor_anchor_idx[0]], {'bond_type': bond_type}))  # 添加新连接边，默认单键
        # 需要进一步避免同一个C原子连接两个双键 
        updated_edges = self._remove_redundant_donor_edges(list(intermediate_edges) + list(_donor_edges))

        intermediate_edges_type_updated = {tuple(sorted([u, v])): data['bond_type'] for u, v, data in updated_edges}  # 更新中间体边类型字典  
        if acceptor_anchor_type == 2 or acceptor_anchor_type == 3 or acceptor_anchor_type == 5: 
            for u, v, data in donor_edges: 
                _u = node_map_fused[u] if u in node_map_fused else node_unfused[u]
                _v = node_map_fused[v] if v in node_map_fused else node_unfused[v] 
                if u in node_map_fused and v in node_map_fused: 
                    bond_order_acceptor_u, bond_order_acceptor_v = self._calc_remain_bond_order(_u, _v, intermediate_edges_type_updated) 
                    remain_bond_order_u = intermediate_nodes[_u]['valence_in_mol'] - bond_order_acceptor_u
                    remain_bond_order_v = intermediate_nodes[_v]['valence_in_mol'] - bond_order_acceptor_v 
                    _bond_type = min(remain_bond_order_u, remain_bond_order_v) 
                    if _bond_type > intermediate_edges_type_updated[tuple(sorted([_u, _v]))]:  # 若存在新的边类型大于原有边类型，更新边类型
                        intermediate_edges_type_updated[tuple(sorted([_u, _v]))] = _bond_type
        for idx, (u, v, data) in enumerate(updated_edges):
            if tuple(sorted([u, v])) in intermediate_edges_type_updated:
                updated_edges[idx] = (u, v, {'bond_type': intermediate_edges_type_updated[tuple(sorted([u, v]))]})  # 更新边类型
        return updated_edges

    
    def _Detect_acceptor_anchors(self, intermediate_ntx: Dict, intermediate_clusters: List[Tuple], cg: bool = False) -> Any:
        '''检测中间体中的acceptor anchors, 连续四个以上原子时，需要拆解，保证中间原子为多环公有原子, intermediate_clusters需要拼接过程更新，类似：[(0,1,2,3),(1,2,4,6)]'''
        # 寻找连接型锚点 [(local anchor atom site tuple, global anchor atom site tuple, anchor type), ...] anchor type: 1-连接锚点 2-单原子稠合锚点 3-双原子稠合锚点  4-双键连接锚点
        intermediate_acceptor_sites = [(idx, data['anchor']) for idx, data in intermediate_ntx.nodes(data=True)]
        single_atom_anchors_type0 = [(tuple([intermediate_idx]), anchor_type) for intermediate_idx, anchor_type in intermediate_acceptor_sites if anchor_type == 1]
        single_atom_anchors_type1 = [(tuple([intermediate_idx]), anchor_type) for intermediate_idx,  anchor_type in intermediate_acceptor_sites if anchor_type == 4]         
        # 寻找单原子稠合锚点 
        single_fused_anchors = [(tuple([intermediate_idx]), anchor_type) for intermediate_idx, anchor_type in intermediate_acceptor_sites if anchor_type == 2] 
        # 获取covalent matrix 
        covalent_matrix = nx.to_numpy_array(intermediate_ntx, dtype=int)  
        
        # 寻找多原子稠合锚点
        multiple_fused_sites = [(intermediate_idx, anchor_type) for intermediate_idx, anchor_type in intermediate_acceptor_sites if anchor_type in (3,5)]      
        # 获取连通子簇信息 
        subG = intermediate_ntx.subgraph([intermediate_idx for intermediate_idx, _, in multiple_fused_sites]) # 多原子子图

        double_fused_anchors, triple_fused_anchors = self._decompose_nodes(list(nx.connected_components(subG)), intermediate_clusters, covalent_matrix, intermediate_acceptor_sites) # cluster & cov_mat 需要指定 
        
        double_fused_anchors = [(tuple(idx for idx in anchor), 3) for anchor in double_fused_anchors] # 标记为双原子稠合锚点
        triple_fused_anchors = [(tuple(idx for idx in anchor), 3) for anchor in triple_fused_anchors] # 标记为三原子稠合锚点 
        #按优先级 三原子稠合锚点， 双原子稠合锚点，单原子稠合锚点，双键连接锚点，单键连接锚点    
        anchor_list = list(set(triple_fused_anchors)) if len(triple_fused_anchors) > 0 else list(set(double_fused_anchors)) if len(double_fused_anchors) > 0 else list(set(single_fused_anchors)) if len(single_fused_anchors) > 0 else list(set(single_atom_anchors_type1)) if len(single_atom_anchors_type1) > 0 else list(set(single_atom_anchors_type0)) 
        if cg:
            cg_list = [self._convert_anchor_to_cg(_anchor_list, intermediate_clusters) for _anchor_list in anchor_list] 
        return anchor_list if not cg else anchor_list, cg_list  # 返回原子级 & 粗粒化级锚点列表， 每个锚点采样token, 连接时候（2,4）优先环


    def _extract_backtracking_inputs_from_ntx(self, intermediate_ntx: nx.Graph) -> Dict:
        '''从 intermediate_ntx 提取回溯算法所需的输入参数'''
        nodes = list(intermediate_ntx.nodes())
        n_atoms = len(nodes)

        node_to_idx = {node: i for i, node in enumerate(nodes)}
        idx_to_node = {i: node for i, node in enumerate(nodes)}

        adj_matrix = np.zeros((n_atoms, n_atoms), dtype=int)
        for u, v in intermediate_ntx.edges():
            i, j = node_to_idx[u], node_to_idx[v]
            adj_matrix[i][j] = adj_matrix[j][i] = 1

        non_h_bond_totals = []
        non_h_conn_counts = []
        for i in range(n_atoms):
            node = idx_to_node[i]
            ndata = intermediate_ntx.nodes[node]
            actual_degree = intermediate_ntx.degree(node)
            if actual_degree == ndata['degree_in_mol']:
                target_valence = ndata['valence_in_mol']
            else:
                target_valence = ndata['valence_in_funcgroup'] + actual_degree - ndata['degree_in_funcgroup']
            non_h_bond_totals.append(target_valence)
            non_h_conn_counts.append(actual_degree)

        return {
            'adj_matrix': adj_matrix,
            'non_h_bond_totals': non_h_bond_totals,
            'non_h_conn_counts': non_h_conn_counts,
            'node_to_idx': node_to_idx,
            'idx_to_node': idx_to_node
        }

    def _apply_backtracking_bond_orders(self, intermediate_ntx: nx.Graph) -> nx.Graph:
        '''对 intermediate_ntx 运行回溯法求解 bond order，并将结果写回图的边'''
        bt_inputs = self._extract_backtracking_inputs_from_ntx(intermediate_ntx)

        bond_orders = infer_bond_orders_backtracking(
            adj_matrix=bt_inputs['adj_matrix'],
            non_h_bond_totals=bt_inputs['non_h_bond_totals'],
            non_h_conn_counts=bt_inputs['non_h_conn_counts'],
            h_conn_counts=[]
        )

        if bond_orders is None:
            return intermediate_ntx

        idx_to_node = bt_inputs['idx_to_node']
        for (i, j), order in bond_orders.items():
            u, v = idx_to_node[i], idx_to_node[j]
            if intermediate_ntx.has_edge(u, v):
                intermediate_ntx[u][v]['bond_type'] = order

        return intermediate_ntx

    def _check_valence_rationality(self, intermediate_ntx: nx.Graph) -> bool:
        '''
        检查每个节点的实际连接数与实际价键总和是否合理
        若实际连接数 = degree_in_mol，但实际价键总和 != valence_in_mol，返回 True (需要回溯)
        '''
        for n, ndata in intermediate_ntx.nodes(data=True):
            actual_degree = intermediate_ntx.degree(n)
            actual_valence = sum(
                intermediate_ntx[n][neighbor].get('bond_type', 1)
                for neighbor in intermediate_ntx.neighbors(n)
            )
            if actual_degree == ndata['degree_in_mol'] and actual_valence != ndata['valence_in_mol']:
                return True
        return False

    def _Update_Graph(self, intermediate_ntx: Dict, intermediate_clusters: List[Tuple]) -> Dict:
        '''
        基于更新后的节点 & 边信息，更新node信息，主要是多环稠合anchor的更新
        '''
        # 检查价键问题，决定是否需要回溯法更新化学键信息
        need_backtracking = self._check_valence_rationality(intermediate_ntx)
        if need_backtracking:
            intermediate_ntx = self._apply_backtracking_bond_orders(intermediate_ntx)

        for n, ndata in intermediate_ntx.nodes(data=True):
            # 更新稠合锚点信息  
            if ndata['anchor'] == -5 and sum([n in cluster for cluster in intermediate_clusters]) < 3:
                ndata['anchor'] = 5  # 三环稠合未满足，需要进一步稠合
            
            # 更新连接锚点信息，若价键未饱和，仍然是锚点 
            if ndata['anchor'] in (-1, -4): 
                ndata['anchor'] = np.abs(ndata['anchor']) if ndata['valence_in_funcgroup'] < ndata['valence_in_mol'] else ndata['anchor'] 
                if ndata['valence_in_mol'] - ndata['valence_in_funcgroup'] < 2 and ndata['anchor'] == 4: 
                    ndata['anchor'] = 1 # 双键连接锚点，剩余价键不足以连接双键，降级为单键连接锚点 
            intermediate_ntx.nodes[n].update(ndata)   
        return intermediate_ntx 

    def _Combine_two_rings(self, idx1: int, idx2: int, token1: Dict, token2: Dict, comb_traj: Dict) -> Optional[Dict]: 
        # acceptor anchor 此刻默认为token1 的 donor anchor    
        local_acceptor_anchor_idx, local_donor_anchor_idx = self._match_anchors(token1, token2) 
        intermediate_ntx, donor_ntx = token1['atom_ntx'], token2['atom_ntx']
        acceptor_anchor_type = min([token1['atoms'][idx][1] for idx in local_acceptor_anchor_idx])  # 受体锚点类型（最小）
    
        docking_type_k = self._extract_donor_docking_info(token2)  # 锚点总数 + 锚点类型（最大）+ 是否为环
        intermediate_cluster = [np.arange(len(intermediate_ntx.nodes()))]  # 初始原子簇列表  
        cg_nodes = [token1['smi']] # 初始smiles列表  
        ring_type = 1 # 始终为环 
        # 1 原子级node & egde 扩充 
        # 1.1 判断donor 是否存在共振结构
        cg_nodes.append(token2['smi']) 
        reasonance_donor = self._check_resonance_structure(donor_ntx, ring_type) 
        update_nodes, next_cluster = self._Update_nodes(
            intermediate_nodes=list(intermediate_ntx.nodes(data=True)),
            acceptor_anchor=(local_acceptor_anchor_idx, acceptor_anchor_type), 
            donor_anchor_idx=local_donor_anchor_idx,
            donor_nodes=list(donor_ntx.nodes(data=True))
        )
        intermediate_cluster.append(next_cluster)  # 更新原子簇列表 
        update_edges = self._Update_edges(
            intermediate_ntx = intermediate_ntx, 
            acceptor_anchor=(local_acceptor_anchor_idx, acceptor_anchor_type),
            donor_anchor_idx=local_donor_anchor_idx,
            donor_ntx = donor_ntx,
            reasonance_donor=reasonance_donor
        )
        atom_ntx = nx.Graph()
        atom_ntx.add_nodes_from(update_nodes)
        atom_ntx.add_edges_from(update_edges)
        atom_ntx = self._Update_Graph(atom_ntx, intermediate_cluster) 
        # 原子级信息 -> cg级信息更新
        # 原子级 & 粗粒化级锚点候选 
        acceptor_anchors, acceptor_cg_anchors = self._Detect_acceptor_anchors(intermediate_ntx=atom_ntx, intermediate_clusters=intermediate_cluster, cg=True)  
        if len(acceptor_anchors) == 0:
            return None  # 无可用锚点，跳过该组合  
        # node feature 
        cg_node_features = self._calc_cg_node_feature(atom_ntx, intermediate_cluster)  # 粗粒化节点特征 
        # edge feature 
        cg_edges = [(0, 1, 3)] # 首次必然环稠合 
        # 3d 坐标
        try:
            coordinates = self._get_3d_coordinates(atom_ntx)
        except:
            return None  # 避免不合理结构
        if len(coordinates) == 0:
            return None  # 避免不合理结构
        cg_coordinates = self._get_coarsegrained_coordinates({'coordinates': coordinates, 'cg_cluster': intermediate_cluster})
        # smiles
        smiles = self._ntx_2_smiles(atom_ntx, sanitize=True)

        comb_traj.append({
            # === Token_Predictor 需要的标准键名 ===
            'coordinates': coordinates,
            'atoms': [chemical_symbols[atom_data['Z']] for idx, atom_data in atom_ntx.nodes(data=True)],
            'atom_feature': self._get_atom_features(atom_ntx),
            'bonds': [(u, v, data['bond_type']) for u, v, data in atom_ntx.edges(data=True)],
            'cg_tokens': cg_nodes,  # 改名：cg_node -> cg_tokens
            'cg_coordinates': cg_coordinates,
            'cg_edge_type': cg_edges,  # 改名：cg_edge -> cd_edge_type
            'funcgroup_feature': cg_node_features,  # 改名：cg_node_feature -> funcgroup_feature
            'anchor_atom_index': [_anchor[0] for _anchor in acceptor_anchors], 
            'anchor_fg_index': [_cg_anchor[0] for _cg_anchor in acceptor_cg_anchors],

            # === 额外保留的辅助信息（非 Token_Predictor 必需） ===
            'acceptor_anchor_fp': [self._calc_anchor_fp(_anchor[0], atom_ntx.nodes(data=True)) for _anchor in acceptor_anchors],
            'next_donor_candidate_token_ids': [self._Match_candidate_tokens(fp) for fp in [self._calc_anchor_fp(_anchor[0], atom_ntx.nodes(data=True)) for _anchor in acceptor_anchors]], # 根据受体的锚点指纹匹配可供选择的donor token id 
            'atom_ntx': atom_ntx,
            'cg_cluster': intermediate_cluster,
            'curr_smiles': smiles,
            'atom_full_feature': self._get_full_atom_features(atom_ntx),
            'docking_type_k': docking_type_k, # 未新增官能团时的锚点类型，决定pb
            'docking_type_k_plus_1': [_cg_anchor[1] for _cg_anchor in acceptor_cg_anchors], # 新增官能团时的锚点类型, 决定pf 
            'terminated': len(acceptor_anchors) == 0,  # 是否终止
            'donor_token_sequence': (idx1, idx2),  # 官能团token 序列，用于pb计算时候拆解 
            'acceptor_cg_anchors': acceptor_cg_anchors,  # 新增cg锚点信息，用于下一步生长   

            # === GFlowNet 相关（后续添加） ===
            'pf': 1.0,  # 前向概率
            'pb': 1.0   # 后向概率
        }) # list[Dict] 作为单条轨迹  
        return comb_traj 

    def _Sample_initial_traj(self, spectrum_y: List, properties: List) -> List[Dict]:
        """随机采样n_samples个初始分子

        Returns:
            初始轨迹列表 (成功生成的分子数量可能 < n_samples)
        """
        if self.n_samples is None or self.n_samples <= 0:
            return []

        init_trajectories = []
        n_tokens = len(self.ring_token_library)
        attempted = 0
        max_attempts = self.n_samples * 3  # 允许一定失败率


        while len(init_trajectories) < self.n_samples and attempted < max_attempts:
            # 1. 随机选择两个不同的token
            idx1, idx2 = np.random.choice(n_tokens, size=2, replace=False)
            _idx1, token1 = self.ring_token_library[idx1]
            _idx2, token2 = self.ring_token_library[idx2]
            
            # 2. 检测稠合锚点元素&价键是否匹配
            if not self._check_fusion_anchors_compatibility(token1, token2):
                continue  # 不匹配则跳过 

            # 3. 若三原子稠合跳过
            if len(token1['curr_donor_anchors']) == 3 or len(token2['curr_donor_anchors']) == 3:
                continue  # 三原子稠合跳过

            combined_traj = [{'target_spectrum': spectrum_y, 'target_properties': properties}]  # 占位符


            # 4. 组合两个环
            combined_traj = self._Combine_two_rings(_idx1, _idx2, token1, token2, combined_traj)

            # 5. 检查是否成功
            if combined_traj is not None:
                init_trajectories.append(combined_traj)

            attempted += 1

        if len(init_trajectories) == 0:
            raise RuntimeError("Failed to generate any initial trajectories!")

        print(f"Generated {len(init_trajectories)} initial trajectories "
              f"from {attempted} attempts")

        return init_trajectories  

class Mol_Grower(Init_traj):
    ###############################
    # 分子生长主流程, 每次只接一个官能团
    ###############################
    def __init__(self, ar_model_pth: str, property_model_pth: str, dict_pth: str, cg_dict_pth: str, token_pth:str, spectrum_y: List, spectrum_x: List, properties: List, std: float = 1.0, n_samples: int = 256):
        super().__init__(token_library_pth=token_pth, n_samples=n_samples, spectrum_y=spectrum_y, properties=properties)  # 初始化父类 
        # 基于MolInfer.py 生成property & ar 预测器 
        atom_dict = Dictionary.load(dict_pth)  # 原子字典
        cg_dict = Dictionary.load(cg_dict_pth)  # 官能团字典 
        
        # 标记光谱区间 
        self.spectrum_min = spectrum_x[0]
        self.spectrum_max = spectrum_x[-1]  

        # 载入模型
        self.property_predictor = MI.Property_Predictor(property_model_pth, dictionary=atom_dict, std=std, spectrum_min=spectrum_x[0], spectrum_max=spectrum_x[-1], interpolate_points= len(spectrum_x))
        self.ar_model = MI.Token_Predictor(ar_model_pth, atom_dict=atom_dict, fung_dict=cg_dict, next_token_vocab_size= len(self.full_token_library))
        self.full_trajectories = []  
        
    # ==========================
    # 通用、无状态工具函数层（最底层）
    # ==========================
    def _update_trajectory_with_token_choice(self, traj: List[Dict], token_prob_id: tuple, constant_pf: float, constant_pb: float) -> List[Dict]:
        # 随机从token_prob_id中选择一组  
        if len(token_prob_id) == 0:
            traj[-1].update({'terminated': True, 'terminated_reason': 'no_candidate'})  # 无可选token，标记终止  
            return traj  # 无可选token，直接返回原traj
        random_idx = random.randint(0, len(token_prob_id) - 1)  
        anchor_id, token_id = token_prob_id[random_idx]
        traj[-1].update({'pf': constant_pf, 
                        'pb': constant_pb,
                        'anchor_atom_index': traj[-1]['anchor_atom_index'][anchor_id], 
                        'anchor_fg_index': traj[-1]['anchor_fg_index'][anchor_id],
                        'acceptor_anchor_fp': traj[-1]['acceptor_anchor_fp'][anchor_id],
                        'acceptor_cg_anchors': traj[-1]['acceptor_cg_anchors'][anchor_id],  
                        'next_donor_candidate_token_ids': traj[-1]['next_donor_candidate_token_ids'][anchor_id],
                        'next_token_id': token_id, 
        })
        return traj  

    def _graph_connectivity_check(self, G: nx.Graph, remove_node_idx: int) -> bool: 
        '''检查去除某个节点后，图是否连通'''
        G_copy = copy.deepcopy(G)
        G_copy.remove_node(remove_node_idx)
        return nx.is_connected(G_copy)  

   

    def _random_select_token(self, token_probs: List[float]) -> int:
        """根据概率分布随机选择token

        Args:
            token_probs: token概率分布列表

        Returns:
            selected_token_id: 选择的token id
        """
        token_probs = np.array(token_probs, dtype=np.float64)
        token_probs = token_probs / np.sum(token_probs)  # 归一化
        selected_id = np.random.choice(len(token_probs), p=token_probs)

        return selected_id

    def _prioritize_ring_tokens(self, next_token_ids: List[int]) -> List[int]: 
        """优先选择环类token

        Args:
            next_token_ids: 候选token id列表

        Returns:
            prioritized_token_ids: 优先环类token id列表
        """
        ring_token_ids = [(idx, token_id) for idx, token_id in enumerate(next_token_ids) if self.full_token_library[token_id]['is_ring']]
        return ring_token_ids if len(ring_token_ids) > 0 else [(idx, token_id) for idx, token_id in enumerate(next_token_ids)]
    
    def _extract_intermediate_mol_anchor_info(self, token: Dict) -> Tuple: 
        _atoms = [token['atom_full_feature'][idx] for idx in token['anchor_atom_index']]
        _Z = [token['atoms'][idx] for idx in token['anchor_atom_index']]
                
        feature = [[atomic_numbers[z], atom[0], atom[3], atom[4]] for z, atom in zip(_Z, _atoms)]  # (原子序数, anchor type, degree in mol & valence in mol) 
        if len(feature) > 2:
            assert feature[1][1] == 5, "triple fused anchor must be type 5."
        return feature 

    def _calc_cg_edge(self, acceptor_cg_anchor: Tuple, cg_edge: List, n_cgs: int) -> List:
        cg_edge = copy.deepcopy(cg_edge) 
        for u in acceptor_cg_anchor[0]:
            cg_edge.append((u, n_cgs, acceptor_cg_anchor[1]))
        return cg_edge

    
    def _convert_to_light_state_step(self, step: Dict) -> Dict:
        
        return {
            'num_atoms': len(step['atoms']),
            'num_cg': len(step['cg_tokens']),

            'coordinates': step['coordinates'],
            'atom_feature': step['atom_feature'],
            'cg_coordinates': step['cg_coordinates'],
            'funcgroup_feature': step['funcgroup_feature'],

            'anchor_atom_index': step['anchor_atom_index'],
            'anchor_fg_index': step['anchor_fg_index'],
            
            'target_token_id': -1 if step['terminated'] else step['next_token_id'], 
            'next_donor_candidate_token_id': self._Match_candidate_tokens(step['acceptor_anchor_fp']) if not step['terminated'] else [],

            'num_anchor_groups': int( 1. / step['pf'] ),
            
            'num_parents': int( 1. / step['pb'] ),

            'step_rewards': 10.5 if step['terminated'] else 0.0   
        }

    # ===============================
    # main函数调用的中间层
    # ===============================
    def _convert_to_light_state(self, traj: List[Dict]) -> Dict: 
        return {
            'atoms': traj[-1]['atoms'],
            'cg_tokens': traj[-1]['cg_tokens'],
            'cg_edges': traj[-1]['cg_edge_type'], 
            'target_spectrum': traj[0]['target_spectrum'], 
            'target_properties': traj[0]['target_properties'],
            'predicted_spectrum': traj[0]['predicted_spectrum'],
            'predicted_properties': traj[0]['predicted_properties'], 
            'steps': [self._convert_to_light_state_step(step) for step in traj[1:]],
        }

    def _match_token_anchors(self, token1, token2):
        '''匹配acceptor与donor锚点，通过排列donor使其与acceptor一致'''
        local_acceptor_idx = token1['anchor_atom_index']
        donor_idx = token2['curr_donor_anchors']
        if len(local_acceptor_idx) == 1 and len(donor_idx) == 1:
            return local_acceptor_idx, donor_idx  # 直接返回, 连接类锚点原子特征不同也允许连接
        atoms_1 = self._extract_intermediate_mol_anchor_info(token1)
        atoms_2 = self._extract_anchor_info(token2)
        assert len(atoms_1) == len(atoms_2), f"Anchor number mismatch: {atoms_1} vs {atoms_2}" 
        if len(atoms_1) == 2:  # 双原子稠合锚点，允许两种排列方式 
            if tuple(atoms_1[0]) == tuple(atoms_2[0]) and tuple(atoms_1[1]) == tuple(atoms_2[1]):
                return local_acceptor_idx, donor_idx  # 顺序匹配
            else:
                assert tuple(atoms_1[0]) == tuple(atoms_2[1]) and tuple(atoms_1[1]) == tuple(atoms_2[0]), f"Anchor feature mismatch: {atoms_1} vs {atoms_2}"
                return local_acceptor_idx, donor_idx[::-1]  # 逆序匹配  
        if len(atoms_1) == 3:  
            if tuple(atoms_1[0]) == tuple(atoms_2[0]) and tuple(atoms_1[1]) == tuple(atoms_2[1]) and tuple(atoms_1[2]) == tuple(atoms_2[2]):
                return local_acceptor_idx, donor_idx  # 顺序匹配
            else:
                assert tuple(atoms_1[0]) == tuple(atoms_2[2]) and tuple(atoms_1[1]) == tuple(atoms_2[1]) and tuple(atoms_1[2]) == tuple(atoms_2[0]), f"Anchor feature mismatch: {atoms_1} vs {atoms_2}"
                return local_acceptor_idx, donor_idx[::-1]  # 逆序匹配  


    def _Compute_pb(self, intermediate_traj: Dict) -> float:
        """计算反向概率"""
        docking_type_k = intermediate_traj['docking_type_k'] # 当前锚点类型 & 锚定的官能团为ring or not 
        donor_token_sequence = intermediate_traj['donor_token_sequence']  # 官能团token 序列，用于pb计算时候拆解   
        # 寻找donor_token_sequence 与 docking_type_k 匹配的官能团 
        _candidate_donor_token_ids = [idx for idx, token_id in enumerate(donor_token_sequence) if self._extract_donor_docking_info(self.full_token_library[token_id]) == docking_type_k]
        # 保证被分解的官能团不造成分子图不连通 
        fungmg_G = nx.Graph(); fungmg_G.add_nodes_from(np.arange(len(intermediate_traj['cg_tokens'])))
        fungmg_G.add_edges_from([(u, v) for u, v, _ in intermediate_traj['cg_edge_type']])
        candidate_donor_token_ids = [idx for idx in _candidate_donor_token_ids if self._graph_connectivity_check(fungmg_G, idx)]  # 去除断开分子图的官能团token id
        
        assert len(candidate_donor_token_ids) > 0, "No matching donor token found for the given docking type."
        return 1. / len(candidate_donor_token_ids)  

    def _Compute_pf(self, token_probs) -> float:
        """计算正向概率"""
        return 1. / len(token_probs)  # 相同优先级锚点，概率均等 
    
    def _expand_multi_anchor_to_single(self, traj_list: List[Dict]) -> Tuple[List[Dict], List[int]]:
        """扩展: 每个轨迹按锚点数扩展为多个单锚点轨迹

        Args:
            traj_list: 轨迹列表，每个轨迹有多个锚点

        Returns:
            expanded_list: 扩展后的单锚点数据列表
            anchor_counts: 每个原始轨迹的锚点数量，用于后续收缩
        """
        expanded_list = []
        anchor_counts = []

        for sample_idx, traj in enumerate(traj_list):
            n_anchors = len(traj['anchor_atom_index'])
            anchor_counts.append(n_anchors)

            for anchor_idx in range(n_anchors):
                single_data = {
                    'coordinates': traj['coordinates'],
                    'atoms': traj['atoms'],
                    'atom_feature': traj['atom_feature'],
                    'bonds': traj['bonds'],
                    'cg_tokens': traj['cg_tokens'],
                    'cg_coordinates': traj['cg_coordinates'],
                    'cg_edge_type': traj['cg_edge_type'],
                    'funcgroup_feature': traj['funcgroup_feature'],
                    # 关键：只取单个锚点
                    'anchor_atom_index': np.array(traj['anchor_atom_index'][anchor_idx]),
                    'anchor_fg_index': np.array(traj['anchor_fg_index'][anchor_idx]),
                    # candidate_token_ids 每个锚点相同
                    'next_donor_candidate_token_id': self._Match_candidate_tokens(traj['acceptor_anchor_fp'][anchor_idx]), # 根据受体的锚点指纹匹配可供选择的donor token id 
                }
                expanded_list.append(single_data)

        return expanded_list, anchor_counts

    def _collapse_predictions(self, predictions: List[Dict],
                              anchor_counts: List[int]) -> List[List[Dict]]:
        """收缩: flat预测结果 -> [Nsample][Nanchor] 格式

        Args:
            predictions: 长度为 sum(anchor_counts) 的预测结果列表
            anchor_counts: 每个sample的锚点数量

        Returns:
            results: [Nsample][Nanchor] 格式的预测结果
        """
        results = []
        idx = 0
        for n_anchors in anchor_counts:
            results.append(predictions[idx:idx + n_anchors])
            idx += n_anchors
        return results

    def _Compute_token_prob(self, traj_list: List[Dict],
                            batch_size: int = 8, top_k: int = 10) -> List[List[Dict]]:
        """计算 token 预测概率 (批量GPU并行)

        处理流程:
        1. 扩展: 将 Nsample 个多锚点轨迹扩展为 sum(Nanchor) 个单锚点数据
        2. 批量预测: 调用 ar_model.predict_batch() (GPU并行)
        3. 收缩: 重组为 [Nsample][Nanchor] 格式

        Args:
            traj_list: 轨迹列表，每个轨迹包含多个锚点
            batch_size: GPU批处理大小
            top_k: 返回概率最高的 k 个 token

        Returns:
            List[List[Dict]]: 形状为 [Nsample][Nanchor]
                每个内部 Dict 包含:
                - 'token_probs': 完整概率分布 [Vocab]
                - 'top_k_tokens': Top-K token IDs
                - 'top_k_probs': Top-K 概率值
        """
        # Step 1: 扩展
        expanded_data, anchor_counts = self._expand_multi_anchor_to_single(traj_list)

        # Step 2: 批量预测 (GPU并行)
        predictions = self.ar_model.predict_batch(expanded_data, batch_size=batch_size, top_k=top_k)

        # Step 3: 收缩
        return self._collapse_predictions(predictions, anchor_counts)
    
    def _Filt_token_prob(self, token_probs: List[List[Dict]], intermediate_trajs:  List[Dict]) -> List[List[Dict]]: 
        next_token_idxs = [] # 直接随机挑选，最终保存next token idx      
        for _token_prob, _intermediate_traj in zip(token_probs, intermediate_trajs):
            _next_token_idxs = [self._random_select_token(_token_prob_item['token_probs']) for _token_prob_item in _token_prob]  # 随机选择 
            if _intermediate_traj['docking_type_k_plus_1'] in (1, 4): # 连接锚点，需要优先环 
                _next_token_idxs = self._prioritize_ring_tokens(_next_token_idxs)  
            else:
                _next_token_idxs = [(idx, token_id) for idx, token_id in enumerate(_next_token_idxs)] # 锚点编号 & 锚点对应的token id  
            next_token_idxs.append(_next_token_idxs)
        return next_token_idxs  

    def _Filt_invalid_anchor_candidates(self, traj: List[Dict]) -> List[Dict]:
        '''过滤掉不合理锚点候选'''
        # 如果已经终止，直接返回
        if traj[-1].get('terminated', False):
            return traj

        valid_idxs = [idx for idx in range(len(traj[-1]['next_donor_candidate_token_ids'])) if len(traj[-1]['next_donor_candidate_token_ids'][idx]) > 0]
        if len(valid_idxs) == 0:
            traj[-1].update({'terminated': True, 'terminated_reason': 'no_candidate'})  # 无可选token，标记终止
            return traj  # 无可选token，直接返回原traj
        traj[-1].update({
            'anchor_atom_index': [traj[-1]['anchor_atom_index'][idx] for idx in valid_idxs],
            'anchor_fg_index': [traj[-1]['anchor_fg_index'][idx] for idx in valid_idxs],
            'acceptor_anchor_fp': [traj[-1]['acceptor_anchor_fp'][idx] for idx in valid_idxs],
            'acceptor_cg_anchors': [traj[-1]['acceptor_cg_anchors'][idx] for idx in valid_idxs],
            'next_donor_candidate_token_ids': [traj[-1]['next_donor_candidate_token_ids'][idx] for idx in valid_idxs],
        })
        return traj 

    
    def _Grow_trajectory_with_token(self, traj: List[Dict]) -> List[Dict]:
        if traj[-1]['terminated']:
            return traj  # 已终止轨迹不再生长 
        intermediate_mol = traj[-1] # 当前终端分子  
        donor_token = self.full_token_library[intermediate_mol['next_token_id']]

        local_acceptor_anchor_idx, local_donor_anchor_idx = self._match_token_anchors(intermediate_mol, donor_token) # 确定给受体锚点对应序号 
        intermediate_ntx, donor_ntx = intermediate_mol['atom_ntx'], donor_token['atom_ntx'] 
        acceptor_anchor_type = min([intermediate_mol['atom_feature'][idx] for idx in local_acceptor_anchor_idx])  # 受体锚点类型（最小） 
        docking_type_k = self._extract_donor_docking_info(donor_token)  # 锚点总数 + 锚点类型（最大）+ 是否为环  
        intermediate_cluster = intermediate_mol['cg_cluster']  # 粗粒化原子簇列表 
        cg_nodes = intermediate_mol['cg_tokens']  # 粗粒化smiles列表 
        ring_type = 1 if donor_token['is_ring'] else 0  # 环类 or 非环类 

        reasonance_donor = self._check_resonance_structure(donor_ntx, ring_type) 
        update_nodes, next_cluster = self._Update_nodes(
            intermediate_nodes=list(intermediate_ntx.nodes(data=True)),
            acceptor_anchor=(local_acceptor_anchor_idx, acceptor_anchor_type), 
            donor_anchor_idx=local_donor_anchor_idx,
            donor_nodes=list(donor_ntx.nodes(data=True))
        )
        intermediate_cluster.append(next_cluster)  # 更新原子簇列表 
        cg_nodes.append(donor_token['smi']) # 更新粗粒化smiles列表 
        update_edges = self._Update_edges(
            intermediate_ntx = intermediate_ntx, 
            acceptor_anchor=(local_acceptor_anchor_idx, acceptor_anchor_type),
            donor_anchor_idx=local_donor_anchor_idx,
            donor_ntx = donor_ntx,
            reasonance_donor=reasonance_donor
        )

        atom_ntx = nx.Graph()
        atom_ntx.add_nodes_from(update_nodes)
        atom_ntx.add_edges_from(update_edges)
        atom_ntx = self._Update_Graph(atom_ntx, intermediate_cluster)
        # 原子级信息 -> cg级信息更新
        # node feature
        cg_node_features = self._calc_cg_node_feature(atom_ntx, intermediate_cluster)  # 粗粒化节点特征
        # edge feature 
        cg_edges = self._calc_cg_edge(intermediate_mol['acceptor_cg_anchors'], intermediate_mol['cg_edge_type'], len(cg_nodes) - 1) # 粗粒化边特征
        
        # 原子级 & 粗粒化级锚点候选
    
        acceptor_anchors, acceptor_cg_anchors = self._Detect_acceptor_anchors(intermediate_ntx=atom_ntx, intermediate_clusters=intermediate_cluster, cg=True)  
        
        # 3d 坐标
        try:
            coordinates = self._get_3d_coordinates(atom_ntx)
        except:
            coordinates = []  # 避免不合理结构 
        if len(coordinates) == 0:
            # debug_failed_3d dumping disabled

            traj[-1].update({'terminated': True, 'terminated_reason': 'invalid_3d'})  # 结构不合理，标记终止  
            return traj # 避免不合理结构
        cg_coordinates = self._get_coarsegrained_coordinates({'coordinates': coordinates, 'cg_cluster': intermediate_cluster})
        # smiles
        smiles = self._ntx_2_smiles(atom_ntx, sanitize=True)
        traj.append({
            # === Token_Predictor 需要的标准键名 ===
            'coordinates': coordinates,
            'atoms': [chemical_symbols[atom_data['Z']] for idx, atom_data in atom_ntx.nodes(data=True)],
            'atom_feature': self._get_atom_features(atom_ntx),
            'bonds': [(u, v, data['bond_type']) for u, v, data in atom_ntx.edges(data=True)],
            'cg_tokens': cg_nodes,  # 改名：cg_node -> cg_tokens
            'cg_coordinates': cg_coordinates,
            'cg_edge_type': cg_edges,  # 改名：cg_edge -> cd_edge_type
            'funcgroup_feature': cg_node_features,  # 改名：cg_node_feature
            'anchor_atom_index': [_anchor[0] for _anchor in acceptor_anchors],
            'anchor_fg_index': [_cg_anchor[0] for _cg_anchor in acceptor_cg_anchors],

            # === 额外保留的辅助信息（非 Token_Predictor 必需） ===
            'acceptor_anchor_fp': [self._calc_anchor_fp(_anchor[0], atom_ntx.nodes(data=True)) for _anchor in acceptor_anchors],
            'next_donor_candidate_token_ids': [self._Match_candidate_tokens(fp) for fp in [self._calc_anchor_fp(_anchor[0], atom_ntx.nodes(data=True)) for _anchor in acceptor_anchors]], # 根据受体的锚点指纹匹配可供选择的donor token id  
            'atom_ntx': atom_ntx,
            'cg_cluster': intermediate_cluster,
            'curr_smiles': smiles,
            'atom_full_feature': self._get_full_atom_features(atom_ntx),
            'docking_type_k': docking_type_k, # 当前锚点类型 & 锚定的官能团为ring or not 
            'docking_type_k_plus_1': [_cg_anchor[1] for _cg_anchor in acceptor_cg_anchors], # 新增官能团时的锚点类型, 决定pf 
            'terminated': len(acceptor_anchors) == 0,  # 是否终止
            'donor_token_sequence': intermediate_mol['donor_token_sequence'] + (intermediate_mol['next_token_id'],),  # 官能团token 序列，用于pb计算时候拆解        
            'acceptor_cg_anchors': acceptor_cg_anchors,  # 新增cg锚点信息，用于下一步生长  
            # === GFlowNet 相关（后续添加） ===
            'pf': 1.0,  # 前向概率
            'pb': 1.0   # 后向概率
        }) # list[Dict] 作为单条轨迹  
        return traj

    
    def _Compute_final_properties(self):
        """计算最终分子光谱 & 性质"""  
        properties = [self.property_predictor.predict([traj[-1]['coordinates']], [traj[-1]['atoms']]) for traj in self.full_trajectories] # 仅最终分子计算，不需要batchsize 
        for traj, prop in zip(self.full_trajectories, properties):
            traj[0].update({
                'predicted_spectrum': prop[0]['predictions'],
                'predicted_properties': prop[0]['properties']
            }
            ) 
        return

    def _Save_trajectories(self):
        """保存轨迹, 目标分子的cg_tokens, cg_edges, atoms, """  
        return [self._convert_to_light_state(traj) for traj in self.full_trajectories]

 
    # ==================================================
    #        main function（顶层），调用内部函数
    # ==================================================
    
    def Traj_Growth_Flow(self, 
            max_steps: int = 20, # 最大生长步数
            batch_size: int = 32, # arg: 每次处理的中间体数目
            top_k: int = -1, # arg: -1 表示返回完整概率分布， 否则返回top_k概率分布 
            ): 
        # 1. 初始化轨迹，从token库环类体系两两组合，随机采样n_samples个初始分子    
        #self.init_trajectories = self._Sample_initial_traj(spectrum_y, properties)  # 采样初始轨迹  
        n_step = 0  
        
        while n_step < max_steps and len(self.init_trajectories) > 0:
            # 1. 过滤无效锚点候选
            self.init_trajectories = [self._Filt_invalid_anchor_candidates(traj) for traj in self.init_trajectories]
            
            # 2. 立即分离已终止和未终止的轨迹
            terminated_trajectories = [traj for traj in self.init_trajectories if traj[-1]['terminated']]
            continuing_trajectories = [traj for traj in self.init_trajectories if not traj[-1]['terminated']]
            
            # 3. 如果有已终止的轨迹，移到 full_trajectories（稍后计算光谱）
            if len(terminated_trajectories) > 0:
                self.full_trajectories.extend(terminated_trajectories)
            
            # 4. 只对未终止的轨迹继续处理
            if len(continuing_trajectories) == 0:
                break
            
            self.init_trajectories = continuing_trajectories
            
            # 5. 计算 token 概率（只针对未终止的轨迹）
            intermediate_trajs = [traj[-1] for traj in self.init_trajectories]
            _token_prob = self._Compute_token_prob(intermediate_trajs, batch_size=batch_size, top_k=top_k)
            token_prob_ids = self._Filt_token_prob(_token_prob, intermediate_trajs)
            constant_pfs = [self._Compute_pf(_token_prob) for _token_prob in token_prob_ids]
            constant_pbs = [self._Compute_pb(_intermediate_traj) for _intermediate_traj in intermediate_trajs]
            
            # 6. 更新轨迹（现在长度一致了）
            self.init_trajectories = [
                self._update_trajectory_with_token_choice(traj, token_prob_id, constant_pf, constant_pb)
                for traj, token_prob_id, constant_pf, constant_pb 
                in zip(self.init_trajectories, token_prob_ids, constant_pfs, constant_pbs)
            ]
            
            # 7. 生长新分子
            self.init_trajectories = [self._Grow_trajectory_with_token(traj) for traj in self.init_trajectories]
            
            # 8. 检查是否达到最大步数
            if n_step + 1 >= max_steps:
                for traj in self.init_trajectories:
                    traj[-1]['terminated'] = True
                self.full_trajectories.extend(self.init_trajectories)
                self.init_trajectories = []
            
            n_step += 1

        # 计算最终分子光谱 & 性质
        self._Compute_final_properties()
        lighted_trajectories = self._Save_trajectories() # 保存为ai需要的数据
        return lighted_trajectories  # 返回神经网络需要的数据格式

    def Traj_Growth_Flow_Random(self, max_steps: int = 20):
        '''
        完全随机版本的分子生长流程，用于测试。
        跳过 ar_model 推理，直接从每个锚点的候选 token 中均匀随机选择。
        其余逻辑与 Traj_Growth_Flow 完全一致。
        '''
        n_step = 0

        while n_step < max_steps and len(self.init_trajectories) > 0:
            # 1. 过滤无效锚点候选
            self.init_trajectories = [self._Filt_invalid_anchor_candidates(traj) for traj in self.init_trajectories]

            # 2. 分离已终止和未终止的轨迹
            terminated_trajectories = [traj for traj in self.init_trajectories if traj[-1]['terminated']]
            continuing_trajectories = [traj for traj in self.init_trajectories if not traj[-1]['terminated']]

            if len(terminated_trajectories) > 0:
                self.full_trajectories.extend(terminated_trajectories)

            if len(continuing_trajectories) == 0:
                break

            self.init_trajectories = continuing_trajectories

            # 5. 【替换模型推理】直接均匀随机选 token
            # 原来：_Compute_token_prob + _Filt_token_prob
            # 现在：对每条轨迹的每个锚点，从 next_donor_candidate_token_ids 中均匀随机选一个 token_id
            token_prob_ids = []
            for traj in self.init_trajectories:
                intermediate_traj = traj[-1]
                candidate_lists = intermediate_traj['next_donor_candidate_token_ids']  # List[List[token_id]]
                _next_token_idxs = [
                    random.choice(candidates) if len(candidates) > 0 else None
                    for candidates in candidate_lists
                ]
                # 过滤掉 None（无候选），格式对齐 (anchor_id, token_id)
                _next_token_idxs = [(anchor_id, token_id) for anchor_id, token_id in enumerate(_next_token_idxs) if token_id is not None]
                token_prob_ids.append(_next_token_idxs)

            # pf/pb 测试时均设为 1.0
            constant_pfs = [1.0] * len(self.init_trajectories)
            constant_pbs = [1.0] * len(self.init_trajectories)

            # 6. 更新轨迹
            self.init_trajectories = [
                self._update_trajectory_with_token_choice(traj, token_prob_id, constant_pf, constant_pb)
                for traj, token_prob_id, constant_pf, constant_pb
                in zip(self.init_trajectories, token_prob_ids, constant_pfs, constant_pbs)
            ]

            # 7. 生长新分子
            self.init_trajectories = [self._Grow_trajectory_with_token(traj) for traj in self.init_trajectories]

            if n_step + 1 >= max_steps:
                for traj in self.init_trajectories:
                    traj[-1]['terminated'] = True
                self.full_trajectories.extend(self.init_trajectories)
                self.init_trajectories = []

            n_step += 1

        self._Compute_final_properties()
        lighted_trajectories = self._Save_trajectories()
        return lighted_trajectories

if __name__ == "__main__":
    random.seed(42)
    np.random.seed(42)

    TOKEN_LIBRARY_PTH = '/fs_mol/zhengcheng/fs_projects/electronic_spectrum/finetune/mrtadf_frame/ar_data/tokens_strict.pkl'

    # 用 Mol_Grower 的子类覆盖掉依赖模型的方法，跳过模型加载
    class Mol_Grower_Random(Mol_Grower):
        def __init__(self, token_pth, n_samples):
            # 跳过父类的模型加载，直接调用祖父类 Init_traj
            Init_traj.__init__(self, token_library_pth=token_pth, n_samples=n_samples, spectrum_y=[], properties={})
            self.full_trajectories = []
            self.ar_model = None
            self.property_predictor = None

        def _Compute_final_properties(self):
            pass  # 跳过光谱预测

        def _Save_trajectories(self):
            results = []
            n_pass = 0
            n_fail = 0
            for traj_idx, traj in enumerate(self.full_trajectories):
                final_state = traj[-1]
                smiles = final_state.get('curr_smiles', 'N/A')
                ntx = final_state.get('atom_ntx')

                # 价键一致性检查
                violations = []
                if ntx is not None:
                    for node, ndata in ntx.nodes(data=True):
                        actual_valence = sum(
                            ntx[node][nb].get('bond_type', 1)
                            for nb in ntx.neighbors(node)
                        )
                        expected_valence = ndata['valence_in_mol']
                        actual_degree = ntx.degree(node)
                        expected_degree = ndata['degree_in_mol']
                        # 只检查连接数已满的原子
                        if actual_degree == expected_degree and actual_valence != expected_valence:
                            violations.append(
                                f"atom={node}(Z={ndata['Z']}) "
                                f"degree={actual_degree}/{expected_degree} "
                                f"valence={actual_valence}/{expected_valence}"
                            )

                if violations:
                    n_fail += 1
                    print(f"  [FAIL] traj[{traj_idx}] {smiles}")
                    for v in violations:
                        print(f"         {v}")
                else:
                    n_pass += 1
                    print(f"  [PASS] traj[{traj_idx}] {smiles}")

                results.append(smiles)

            print(f"\nValence check: {n_pass} PASS / {n_fail} FAIL / {n_pass + n_fail} total")
            return results

    print("Initializing...")
    grower = Mol_Grower_Random(token_pth=TOKEN_LIBRARY_PTH, n_samples=200)
    print(f"Init done. {len(grower.init_trajectories)} initial trajectories.")

    print("Starting random growth (max_steps=18)...")
    result = grower.Traj_Growth_Flow_Random(max_steps=18)

    print(f"Done. Generated {len(result)} molecules:")
    for i, smi in enumerate(result):
        print(f"  [{i}] {smi}")
    






    