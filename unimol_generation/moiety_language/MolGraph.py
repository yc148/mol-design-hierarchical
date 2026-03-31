#!/usr/bin/env python 
from typing import List, Tuple, Dict, Any 
import rdkit
from rdkit import Chem
import networkx as nx 
import copy 
from collections import defaultdict
import pickle 
import gc  # del unused variables; gc.collect() 
import numpy as np 
from itertools import product, chain 
#import sys 
#from pathlib import Path 
#sys.path.append(str(Path(__file__).resolve().parent))
from rdkit.Chem import AllChem
from rdkit.Chem.rdmolfiles import CanonicalRankAtoms
from rdkit.Chem.rdFingerprintGenerator import GetMorganGenerator 
from networkx.algorithms.isomorphism import GraphMatcher 
from collections import defaultdict 
from ase.data import chemical_symbols, atomic_numbers  # 转换为元素  
import os


class MolecularContext(object):
    """ 
    basic Class for intrinsic molecular context information from rdkit mol object
    """
    def __init__(self, mol: rdkit.Chem.Mol):
        non_decomposed_ring_group = ['C12C=CN=C1C=CC=C2'] # 原则上存在一些无法分解的官能团，可以以特例保留, 后续smrart匹配，这类体系，均无法共振，所以单双键唯一
        func_group = {
            'triethoxysilane': '[SiX4:1]([O][CH2][CH3])([O][CH2][CH3])([O][CH2][CH3])', \
            'tmscf3': '[SiX4:1]([CH3])([CH3])([CH2][C](F)(F)F)', \
            'silyl_ester': '[SiX4:1](=O)([O][#6])([O][#6])', \
            'fluorosilane': '[SiX4:1]([F])([#6])([#6])([#6])', \
            'formate': '[C][C](=[O])[O][C]', \
            'phosphate': '[PX4:1](=[OX1:2])([#8:3])([#8:4])([#8:5])', \
            'phosphine_oxide': '[PX4:1](=[OX1:2])([#6:3])([#6:4])([#6:5])', \
            'silyl_ether': '[SiX4:1]([O:2][#6:3])([#6])([#6])', \
            'silanol': '[SiX4:1]([O][H])([#6])([#6])', \
            'trimethylsilyl': '[SiX4:1]([CH3:2])([CH3:3])([CH3:4])', \
            'trialkylsilyl': '[SiX4:1]([#6:2])([#6:3])([#6:4])', \
            'tri_halide': '[#6:1]([F,Cl,I,Br:2])([F,Cl,I,Br:3])([F,Cl,I,Br:4])', \
            'amide_2': '[NX3:1][CX3:2](=[OX1:3])[NX3:4]', \
            'hydrosilane': '[SiX4H1:1]([#6:2])([#6:3])([#6:4])', \
            'phosphonate': '[P:1](=[OX1:2])([OX2H,OX1-:3])([OX2H,OX1-:4])', \
            'sulfonic_acid': '[#16X4:1](=[OX1:2])(=[OX1:3])[OX2H,OX1H0-:4]', \
            'sulfinamide': '[#16X4:1](=[OX1:2])(=[OX1:3])([NX3R0:4])', \
            'amide': '[#7:1][#6:2](=[#8:3])', \
            'amide_n': '[#7:1][#6:2](-[O-:3])', \
            'aldehyde': '[CX3H1:1](=[O:2])[#6:3]', \
            'sulfonyl': '[#16X4:1](=[OX1:2])=[OX1:3]', \
            'sulfinic_acid': '[#16X3:1](=[OX1:2])[OX2H,OX1H0-:3]', \
            'carboxylic_acid': '[CX3:1](=[O:2])[OX1H0-,OX2H1:3]', \
            'nitro_1': '[NX3+:1](=[O:2])[O-:3]', \
            'nitro_2': '[NX3:1](=[O:2])=[O:3]', \
            'ester': '[CX3:1](=[O:2])[OX2H0:3]', \
            'aryl_thiol': '[c][S][H]', \
            'sulfoxide_2': '[#16X3+:1][OX1-:2]', \
            'sulfoxide_1': '[#16X3:1]=[OX1:2]', \
            'nitric_oxide': '[N:1]-[O:2]', \
            'hydrazone': '[NX3:1][NX2:2]', \
            'hydrazine': '[NX3:1][NX3:2]', \
            'cyanide': '[C:1]#[N:2]', \
            'alkyne': '[CX2:1]#[CX2:2]', \
            'alkene': '[CX3:1]=[CX3:2]', \
            
            }
        bond_group = {
            "double": "[*:1]=[*:2]",
            "triple": "[*:1]#[*:2]"
        }
        # ==================================================
        # __init__ 作为 main function调用层 （顶层），调用内部函数
        # ==================================================

        # Compile SMARTS patterns 
        self.func_group = {name: self._compile_smarts(smarts) for name, smarts in func_group.items()}
        self.bond_group = {name: self._compile_smarts(smarts) for name, smarts in bond_group.items()}
        
        # extract molecular intrinsic context 
        self.mol = mol # rdkit mol 
        self.num_atoms = mol.GetNumAtoms() # num of atoms 
        self.atom_features = self._get_atom_features() # type list[Dict], intrinsic atomic_feature 
        self.edge_features = self._get_edge_features()  # type list[Dict], intrinsic edge_feature
        
        # extract functional group idx from target mol    
        self.visited_atoms = set() 
        self.ring_funcgroup = self._get_ring_funcgroup()  # 环类官能团信息
        self.nonring_funcgroup = [match for smarts in self.func_group.values() for match in self._match_nonring_funcgroup(smarts)] + [match for smarts in self.bond_group.values() for match in self._match_nonring_funcgroup(smarts)] + self._match_atom_funcgroup()  # 原子类官能团信息
        self.all_func_group_in_mol = self.ring_funcgroup + self.nonring_funcgroup  # 全部官能团信息 
        assert len(self.visited_atoms) == self.num_atoms, "Some atoms were not assigned to any functional group." 
        self.mol_ntx = self._build_ntx() 
    # ==========================
    # 通用、无状态工具函数层（最底层）
    # ==========================
    def _compile_smarts(self, smarts: str) -> rdkit.Chem.Mol:
        mol = Chem.MolFromSmarts(smarts)
        if mol is None:
            raise ValueError(f"Invalid SMARTS pattern: {smarts}")
        return mol
    
    # 非环的体系无法直接判断degree & valence，需根据官能团片段信息进行调整    
    def _get_degree_in_funcgroup(self, atom: rdkit.Chem.Atom) -> int:
        return 2 if atom.IsInRing() else None # 断言：单个环内原子非H连接数为2，避免大稠环->单一稠环连接度不一，非环内原子正常计算连接度

    def _get_valence_in_funcgroup(self, atom: rdkit.Chem.Atom) -> int:
        return atom.GetExplicitValence() - atom.GetDegree() + 2 if atom.IsInRing() else None # 非环内原子正常计算价态，单个环内原子价态+2，同_get_degree
    
    # 计算官能团片段内原子在分子环境中的degree & valence  
    def _get_degree_in_mol(self, atom: rdkit.Chem.Atom) -> int:
        return atom.GetDegree() 

    def _get_valence_in_mol(self, atom: rdkit.Chem.Atom) -> int:
        return atom.GetExplicitValence()
    
    def _get_bond_value(self, bond_type: rdkit.Chem.rdchem.BondType) -> int:
        bond_dict = {
            Chem.rdchem.BondType.SINGLE: 1,
            Chem.rdchem.BondType.DOUBLE: 2,
            Chem.rdchem.BondType.TRIPLE: 3,
            Chem.rdchem.BondType.AROMATIC: 1.5 # 保留aromatic类型
        }
        return bond_dict.get(bond_type, 0)  # Default to 0 if bond type not found, 保留aromatic类型 
    
    def _build_ntx(self) -> Dict:
        ntx = nx.Graph()
        ntx.add_nodes_from([(idx, fea) for idx, fea in enumerate(self.atom_features)])
        ntx.add_edges_from([(begin_idx, end_idx, {'bond_type': bond_type}) for begin_idx, end_idx, bond_type in self.edge_features])
        return ntx 
    
    # ===============================
    # main函数调用的分子特征提取层 （中层）
    # ===============================
    # 原子、分子特征 
    def _get_atom_features(self) -> List[Dict]: 
        return [
            {'Z': atom.GetAtomicNum(),
             'degree_in_funcgroup': self._get_degree_in_funcgroup(atom), # 官能团环境下的degree
             'valence_in_funcgroup': self._get_valence_in_funcgroup(atom), # 官能团环境下的valence 
             'global_atom_idx': atom.GetIdx(),
             'degree_in_mol': self._get_degree_in_mol(atom),  # 分子环境下的degreee
             'valence_in_mol': self._get_valence_in_mol(atom),  # 分子环境下的valence 
            }
             for atom in self.mol.GetAtoms()
        ] # 额外添加anchor   
        
    def _get_edge_features(self) -> List[Tuple[int, int, int]]:
        return [
            (bond.GetBeginAtomIdx(), bond.GetEndAtomIdx(), self._get_bond_value(bond.GetBondType())) 
            for bond in self.mol.GetBonds()
        ]
        
    # 官能团索引 
    def _get_ring_funcgroup(self) -> List[Tuple[int]]:
        """获取分子中的所有环信息，返回环原子idx列表的列表"""
        clusters = [tuple(x) for x in Chem.rdmolops.GetSSSR(self.mol)]
        self.visited_atoms.update({atom for cluster in clusters for atom in cluster}) 
        return clusters 

    def _match_nonring_funcgroup(self, func_smarts: rdkit.Chem.Mol) -> List[Tuple[int]]:
        """匹配非环类官能团，返回匹配到的原子idx列表的列表， func从大到小校验匹配"""
        matches = self.mol.GetSubstructMatches(
            func_smarts, 
            useChirality=False, 
            maxMatches=0,
            uniquify=True)    
        valid_matches = []
        for match in matches:
            if set(match).isdisjoint(self.visited_atoms):
                valid_matches.append(tuple(match))
                self.visited_atoms.update(match) 
        return valid_matches

    def _match_atom_funcgroup(self) -> List[Tuple[int]]: 
        """获取剩余原子idx列表的列表"""
        remaining_atoms = set(range(self.num_atoms)) - self.visited_atoms
        self.visited_atoms.update(remaining_atoms)
        return [(atom_idx,) for atom_idx in sorted(remaining_atoms)]  
        

class FuncGroup_Decomposer(object):
    """ 
    Class for functional group decomposition based on target molecule. 
    target mol -> sub functional groups + anchors in functional groups   
    """ 
    def __init__(self):
        self.target_mol = None  # 目标分子的特征 
        self.target_nx = None 
        self.bond_dict = {
                1: Chem.rdchem.BondType.SINGLE,
                2: Chem.rdchem.BondType.DOUBLE,
                3: Chem.rdchem.BondType.TRIPLE,
                4: Chem.rdchem.BondType.AROMATIC
            }
    

    def _construct_target_mol(self, mol: rdkit.Chem.Mol) -> Dict:
        '''构造目标分子的本征信息，如官能团原子索引等'''
        self.global_anchors = set()  # 目标分子的锚点列表
        self.global_donor_acceptor_map = defaultdict(set)  # 目标分子的给受体锚点map 
        self.triple_fused_anchors = set()  # 目标分子的三原子稠合锚点列表   
        self.target_mol = MolecularContext(mol) 
        self.target_mol_ntx = self.target_mol.mol_ntx 
        self.covalent_matrix = self._build_covalent_matrix(self.target_mol.num_atoms, [(begin_idx, end_idx) for begin_idx, end_idx, bond_type in self.target_mol.edge_features])
        self.target_mol_valence = [atom['valence_in_mol'] for atom in self.target_mol.atom_features]
        #self.target_mol_ntx, _, _ = self._convert_mol_2_ntx(fungroup_idx=0, cluster=range(self.target_mol.num_atoms))  

    # ==========================
    # 通用、无状态工具函数层（最底层）
    # ==========================
    def _build_covalent_matrix(self, n_atom: int, edges: List[Tuple]) -> List[List[int]]:
        '''构建分子的共价连接矩阵'''
        covalent_matrix = np.zeros((n_atom, n_atom), dtype=int)        
        for u, v in edges: 
            covalent_matrix[u, v], covalent_matrix[v, u] = 1, 1  # 共价键连接
        return covalent_matrix
    
    def _is_saturated(self, atom_idx: int, edge_type: Dict, atom_valence: int) -> bool:  
        '''判断某个原子是否饱和'''
        return sum(
            bond_order for (u, v), bond_order in edge_type.items()
            if atom_idx in (u, v)
        ) >= atom_valence
    
    def _check_double_bond_atom(self, double_bond_atom_idx: List, edge_info_of_fused_nodes: Dict, neibor_cluster: Tuple) -> List:
        '''进一步根据edge_info_of_fused_nodes 检查 double_bond_atom_idx 是否满足双键条件'''
        invalid_double_bond_atoms = []
        for atom_idx in double_bond_atom_idx:
            edge_info = edge_info_of_fused_nodes[atom_idx] 
            if list(edge_info.values())[0] is not None:  # 含有真实价键信息，可用于验证锚点valence  
                edge = [key for key, value in edge_info.items() if int(value) == 2][0]  # 找到双键边
                if edge[0] not in neibor_cluster or edge[1] not in neibor_cluster:
                    invalid_double_bond_atoms.append(atom_idx) 
        return list(set(double_bond_atom_idx) - set(invalid_double_bond_atoms))  


    def _update_saturated_fused_nodes(self, nodes: List[Tuple], edge_info_of_fused_nodes: Dict) -> Dict: 
        '''更新稠合原子节点信息，若本身饱和，直接跳过'''
        for idx, node in nodes:
            if node['global_atom_idx'] in edge_info_of_fused_nodes and node['valence_in_mol'] == 3: 
                edge_info_of_fused_nodes[node['global_atom_idx']].update({(u, v): 1 for u, v in edge_info_of_fused_nodes[node['global_atom_idx']].keys()})  # 饱和稠合锚点的边均为单键
        return edge_info_of_fused_nodes

    def _find_neighbor_fused_cluster(self, fused_in_mol: Tuple, funggroup_idx: int) -> Tuple: 
        '''寻找稠合边的另一个稠合环'''
        for idx, cluster in enumerate(self.target_mol.ring_funcgroup):
            if all(atom in cluster for atom in fused_in_mol) and idx != funggroup_idx: 
                return cluster, idx 
        assert False, "No neighboring fused cluster found"
        
    def _update_edge_info_of_fused_nodes(self, edge_info_of_fused_nodes: Dict, double_bond_idxs: List, edges_type: Dict) ->  Dict: 
        '''更新双键信息'''
        edge_info_of_fused_nodes = copy.deepcopy(edge_info_of_fused_nodes)  # 避免修改原始节点信息 
        for node in edge_info_of_fused_nodes.keys():
            edge_info = edge_info_of_fused_nodes[node] 
            if node in double_bond_idxs:
                # 更新所有键为1，双键位置更新为2 
                edge_info.update({(u, v): 2 if (u in double_bond_idxs and v in double_bond_idxs) else 1 for u, v in edge_info.keys()})
            defined_edge = [key for key in edges_type.keys() if key in edge_info]
            if len(defined_edge) == 3:
                for u, v in defined_edge:
                    edge_info.update({(u, v): edges_type[(u, v)]})
            elif len(defined_edge) == 2: 
                remain_valence = self.target_mol_valence[node] - sum([edges_type[key] for key in defined_edge])
                for u, v in edge_info.keys():
                    edge_info.update({(u, v): remain_valence if (u, v) not in defined_edge else edges_type[(u, v)]})
        return edge_info_of_fused_nodes 
    
    def _calc_current_valence(self, atom_idx: int, edge_type: Dict, neighbors: List[int]) -> int:
        '''计算某个原子的剩余价态'''
        return sum([
            edge_type[tuple(sorted([atom_idx, neighbor]))] for neighbor in neighbors
        ])

    def _update_valence(self, nodes, edge_info_of_fused_nodes, double_bond_idx = []) -> Dict:
        '''更新稠合原子连接的三条边的价键'''
        nodes = copy.deepcopy(nodes)  # 避免修改原始节点信息
        cluster_in_mol = [node['global_atom_idx'] for idx, node in nodes] 
        for idx, node in nodes:
            if node['global_atom_idx'] in edge_info_of_fused_nodes: # 稠合锚点 
                edge_info = edge_info_of_fused_nodes[node['global_atom_idx']] 
                if list(edge_info.values())[0] is not None:  # 含有真实价键信息，可用于验证锚点valence  
                    valence_in_ring = sum([edge_info[key0] for key0 in edge_info.keys() if key0[0] in cluster_in_mol and key0[1] in cluster_in_mol])  # 稠合锚点在环内的价键可更新
                    node['valence_in_funcgroup'] = valence_in_ring    
            if node['global_atom_idx'] in double_bond_idx:
                valence_in_ring = 3 if double_bond_idx[0] in cluster_in_mol and double_bond_idx[1] in cluster_in_mol else 2
                node['valence_in_funcgroup'] = valence_in_ring
        return nodes 

    def _mol_2_ntx(self, mol: rdkit.Chem.Mol) -> nx.Graph:
        '''将rdkit mol 转化为ntx图'''
        G = nx.Graph()
        for atom in mol.GetAtoms():
            G.add_node(atom.GetIdx(), Z=atom.GetAtomicNum())
        for bond in mol.GetBonds():
            u = bond.GetBeginAtomIdx(); v = bond.GetEndAtomIdx()
            G.add_edge(u, v, bond_type=int(bond.GetBondTypeAsDouble()))
        return G
    
    def _nx_2_mol(self, G: nx.Graph) -> rdkit.Chem.Mol:
        '''将ntx图转化为rdkit mol'''
        mol = Chem.RWMol()
        for node, data in G.nodes(data=True):
            atom = Chem.Atom(data['Z'])
            mol.AddAtom(atom) 
        for u, v, data in G.edges(data=True):
            bond_type = data['bond_type']
            mol.AddBond(u, v, order = self.bond_dict.get(bond_type, Chem.rdchem.BondType.SINGLE)) # u, v 必然 0 计数 
        return mol.GetMol()

    
    def _decide_fused_edge(self, u, v):
        return any(u in cluster and v in cluster for cluster in self.target_mol.all_func_group_in_mol) # 判断边u-v是否为稠合边 

    def _find_fused_anchors(self, cluster: Tuple[int], funggroup_idx: int) -> None:
        '''确认官能团内的稠合锚点'''
        for cluster_j in self.target_mol.all_func_group_in_mol[funggroup_idx+1:]: 
            shared_atoms = set(cluster).intersection(set(cluster_j)) 
            assert len(shared_atoms) < 3, "Only single-atom or double-atom can fused between two functional groups."
            if len(shared_atoms) > 0: # 单原子稠合标记2 (两个环共一个顶点、C=O双键等连接在环上)， 双原子稠合标记3 
                self.global_anchors.add((tuple(sorted(shared_atoms)), 2)) if len(shared_atoms) == 1 else self.global_anchors.add((tuple(sorted(shared_atoms)), 3)) 
        return

    def _find_connection_anchors(self, cluster: Tuple[int], funggroup_idx: int) -> None:
        '''确认官能团间的连接锚点'''
        for cluster_j in self.target_mol.all_func_group_in_mol[funggroup_idx + 1:]:
            # 跳过稠合官能团（共享原子）
            if set(cluster) & set(cluster_j): continue
            # 找到第一个有效连接边
            for ii, jj in product(cluster, cluster_j):
                if self.target_mol_ntx.has_edge(ii, jj) and not self._decide_fused_edge(ii, jj):
                    # 这里需要判断单键/双键连接, 4表示出现环与环 双键连接
                    self.global_anchors.add((tuple(sorted([ii, jj])), 1)) if self.target_mol_ntx.get_edge_data(ii,jj)['bond_type'] == 1 else self.global_anchors.add((tuple(sorted([ii, jj])), 4))
                    break  # 一旦找到连接边就跳出
        return

    def _find_triple_fused_anchors(self):
        '''确认目标分子内的三原子稠合锚点''' 
        for idx in range(self.target_mol.num_atoms):
            if sum(idx in cluster for cluster in self.target_mol.all_func_group_in_mol) >= 3:
                self.triple_fused_anchors.add(idx)
        return

    def _check_fused_node_overvalence(self, edge_info_of_fused_nodes: Dict, neibor_nodes: List) -> bool: 
        '''检查稠合节点是否存在过价态'''
        for idx, node in neibor_nodes:
            if node['global_atom_idx'] in edge_info_of_fused_nodes:
                edge_info = edge_info_of_fused_nodes[node['global_atom_idx']] 
                current_valence = sum(edge_info.values()) if list(edge_info.values())[0] is not None else 0 
                if current_valence > node['valence_in_mol']:
                    return True # 存在过价态 
        return False 

       

    def _calc_edge_info_of_fused_nodes(self, nodes: List[Tuple]) -> Dict:
        fused_nodes_tri = [node['global_atom_idx'] for idx, node in nodes if node['anchor'] == 5]
        fused_nodes = [node['global_atom_idx'] for idx, node in nodes if node['anchor'] == 3] 
        for idx in fused_nodes_tri:
            fused_nodes.extend([v for v in self.covalent_matrix[idx].nonzero()[0]]) # 三原子稠合锚点的邻接原子也为稠合锚点 
        fused_nodes = list(set(fused_nodes) | set(fused_nodes_tri)) 
        edge_infor_of_fused_nodes = {}
        for fused_node in fused_nodes: 
            edge_infor_of_fused_nodes[fused_node] = {tuple(sorted([fused_node, v])) : None for v in self.covalent_matrix[fused_node].nonzero()[0]}  # 初始没有信息 
        return edge_infor_of_fused_nodes 

    def _select_double_bond_candidates(self, double_bond_idx: int, fused_bond: Tuple, edge_info_of_fused_nodes: Dict) -> List: 
        double_bond_candidates = edge_info_of_fused_nodes[double_bond_idx].keys()  # 获取所有可能的双键候选边
        return [list(candidate) for candidate in double_bond_candidates if candidate != tuple(sorted(fused_bond))]  # 排除稠合边本身  

    def _node_match(self, node1: Dict, node2: Dict) -> bool:
        return node1['Z'] == node2['Z']

    def _edge_match(self, edge1: Dict, edge2: Dict) -> bool:
        return abs(edge1['bond_type'] - edge2['bond_type']) < 1e-6

    # ===============================
    # main函数调用的分子特征提取层 （中层）
    # ===============================
    # 原子、分子特征  
    def _nx_2_smiles(self, G: nx.Graph, sanitize=True) -> str:
        '''将ntx图转化为smiles字符串'''
        mol = self._nx_2_mol(G) 
        Chem.SanitizeMol(mol) if sanitize else None 
        return Chem.MolToSmiles(mol, canonical=True)     
       
    def _calculate_canonical_mapping(self, nodes: List[Tuple], edges: List[Tuple]): 
        # noncanonical graph 
        G_nocanonical = nx.Graph(); G_nocanonical.add_nodes_from(nodes); G_nocanonical.add_edges_from(edges) 
        # canonical graph 
        smile_canonical = Chem.MolToSmiles(Chem.MolFromSmiles(self._nx_2_smiles(G_nocanonical, sanitize=False), sanitize=False), canonical=True)
        mol_canonical = Chem.MolFromSmiles(smile_canonical, sanitize=False) 
        G_canonical = self._mol_2_ntx(mol_canonical)
        gm = GraphMatcher(G_nocanonical, G_canonical, node_match=self._node_match, edge_match=self._edge_match)
        if not gm.is_isomorphic():
            raise ValueError("Graphs are not isomorphic; cannot compute canonical mapping.")
        return gm.mapping 

    def _build_atom_nodes(self, fungroup_idx: int, cluster: Tuple[int]) -> List[Tuple]:
        '''初始化构建官能团/整个分子的原子节点列表，标注相关特征'''
        def _process_atom_feature(atom_feature: Dict, fungroup_idx: int) -> Any:
            atom_feature['fungroup_idx'] = fungroup_idx; atom_feature['anchor'] = 0 #  
            return atom_feature # 原始node信息 
        return [(i, _process_atom_feature(self.target_mol.atom_features[idx], fungroup_idx)) for i, idx in enumerate(cluster)]

    def _adjust_atom_nodes(self, nodes: List[Tuple], degree_in_funcgroup: List, valence_in_funcgroup: List, ring_type: int) -> List[Tuple]:
        '''根据anchor调整官能团/整个分子的原子节点列表，标注相关特征'''
        nodes = copy.deepcopy(nodes)  # 避免修改原始节点信息 
        anchor_type = {atom: bond_type for (atom_tuple, bond_type) in self.global_anchors for atom in atom_tuple}
        for idx, node in nodes:
            node['anchor'] = anchor_type.get(node['global_atom_idx'], 0)  
            node['anchor'] = 5 if node['global_atom_idx'] in self.triple_fused_anchors else node['anchor']  # 三原子稠合锚点标记5 
            if ring_type == 0:  
                node['degree_in_funcgroup'] = degree_in_funcgroup[idx] if degree_in_funcgroup else node['degree_in_funcgroup'] 
                node['valence_in_funcgroup'] = valence_in_funcgroup[idx] if valence_in_funcgroup else node['valence_in_funcgroup'] # 根据子图调整  
        return nodes 


    def _canonicalmap_nodes_and_edges(self, nodes: List[Tuple], edges: List[Tuple]) -> Tuple[List[Tuple], List[Tuple]]:
        '''官能团/整个分子的原子节点 & 边节点canonical化, 官能团/整个分子的原子节点canonical化'''
        canonical_mapping = self._calculate_canonical_mapping(nodes, edges)
        nodes = [(canonical_mapping[node], data) for node, data in nodes] if len(canonical_mapping) > 0 else nodes 
        return sorted(nodes, key=lambda x: x[0]), [(canonical_mapping[u], canonical_mapping[v], data) for u, v, data in edges]
    
    def _build_edges(self, cluster: Tuple[int], nodes: List[Tuple], fused_bonds = []) -> List[Tuple]: 
        '''初始化构建官能团/整个分子的边节点列表，标注相关特征'''
        target_2_local_idx_map = {atom_idx: i for i, atom_idx in enumerate(cluster)} 
        _edges = [(target_2_local_idx_map[begin_idx], target_2_local_idx_map[end_idx]) for begin_idx, end_idx, bond_type in self.target_mol.edge_features \
                  if begin_idx in cluster and end_idx in cluster] # 获取初始边列表 
        _edges_type = {tuple(sorted([u, v])): 1 for u, v in _edges}  # 默认边类型为单键     
        # 修改bond order: fused bond 是人为指定的local idx 
        for u, v, bond_order in fused_bonds: 
            _edges_type[tuple(sorted([u,v]))] = bond_order  
        covalent_matrix = self._build_covalent_matrix(len(cluster), _edges) # 构建共价连接矩阵  
        
        valence_list = [node['valence_in_funcgroup'] for idx, node in nodes] 
        
        # 基于贪心策略, 添加必要的双键   
        def _update_edge_type(_edges_type: Dict, cand_idx: int, cluster: Tuple[int]) -> Tuple[Dict, set]:
            edges_type = copy.deepcopy(_edges_type)
            saturated = {
                i for i in range(len(cluster)) if self._is_saturated(i, edges_type, valence_list[i])
            }
            for atom_idx in range(len(cluster)):
                if atom_idx in saturated:
                    continue
                neighbors = sorted(np.where(covalent_matrix[atom_idx] == 1)[0].tolist()) # 获取邻居原子列表  
                candidate_bonds = [
                    tuple(sorted([atom_idx, nb]))
                    for nb in neighbors if nb not in saturated
                ] 
                if candidate_bonds and self._calc_current_valence(atom_idx, edges_type, neighbors) < valence_list[atom_idx]:
                    u, v = sorted(candidate_bonds[cand_idx]); edges_type[(u, v)] = 2  # 升级为双键 
                    saturated.update(idx for idx in (u, v) if self._is_saturated(idx, edges_type, valence_list[idx]))
            
            return edges_type, saturated 
        
        edges_type, saturated = _update_edge_type(_edges_type, 0, cluster)  
        if len(saturated) < len(cluster):  # 仍有未饱和原子，尝试从另一侧边升级双键 
            edges_type, saturated = _update_edge_type(_edges_type, -1, cluster)
        
        return [(u, v, {'bond_type':order}) for (u, v), order in edges_type.items()], len(saturated) == len(cluster) 
    
    def _calc_degree_in_funcgroup(self, atom_idx: int, edges: List[Tuple]) -> int:
        '''计算某个原子在官能团/整个分子片段内的连接度'''
        return sum(
            1 for u, v, data in edges
            if atom_idx in (u, v)
        )

    def _calc_valence_in_funcgroup(self, atom_idx: int, edges: List[Tuple]) -> int:
        '''计算某个原子在官能团/整个分子片段内的价态'''
        return sum(
            data['bond_type'] for u, v, data in edges
            if atom_idx in (u, v)
        ) 


    def _extract_subgraph_nodes_and_edges(self, fungroup_idx: int, cluster: Tuple[int]) -> Tuple[List[Tuple], List[Tuple]]:
        '''从目标分子的ntx 提取子图的节点 & 边，针对非环类体系'''
        target_2_local_idx_map = {atom_idx: i for i, atom_idx in enumerate(cluster)}
        nodes = self._build_atom_nodes(fungroup_idx, cluster)
        edges = [] # 直接从target graph 提取边 
        for u, v, data in self.target_mol_ntx.edges(data=True):
            if u in cluster and v in cluster:
                data = copy.deepcopy(data); edges.append((target_2_local_idx_map[u], target_2_local_idx_map[v], data)) # u, v 为全局idx，我们需要转换为局部idx 
        return nodes, edges  

    def _calibration_atom_nodes(self, nodes: List[Tuple]) -> List[Tuple]:
        '''校准nodes, 环的锚点上连接多个重原子需要把可能的双键价键贡献去除
        '''
        for node in nodes:
            if node[1]['anchor'] == 4:
                # 寻找连接的锚点, 然后利用self.target_mol_ntx.get_edge_data(idx0,idx1)
                curr_idx = node[1]['global_atom_idx']
                connected_anchors = self.global_donor_acceptor_map.get(tuple([curr_idx]), set()) 
                residue_valence_correction = sum([self.target_mol_ntx.get_edge_data(curr_idx, anchor_idx)['bond_type'] - 1 for anchor_idx in connected_anchors])
                node[1]['valence_in_funcgroup'] -= residue_valence_correction
        return nodes

    def _init_node_and_edge(self, fungroup_idx: int, cluster: Tuple[int]) -> Tuple[List[Tuple], List[Tuple]]:
        '''初始化官能团/整个分子的原子节点 & 边节点列表，标注相关特征'''
        nodes_from_mol, edges_from_mol = self._extract_subgraph_nodes_and_edges(fungroup_idx, cluster) 
        nodes = self._adjust_atom_nodes(nodes_from_mol, [], [], 1) 
        nodes = self._calibration_atom_nodes(nodes) # 校正连接锚点的原子价态 
        return nodes, edges_from_mol 

    def _convert_mol_2_ntx(self, fungroup_idx: int, cluster: Tuple[int]) -> Dict:
        '''将某个官能团/整个分子的原子idx列表 转化为 ntx格式，标注相关特征，针对环类体系'''
        nodes, edges_from_mol = self._init_node_and_edge(fungroup_idx, cluster)  
        edges, kekulize_flag = self._build_edges(cluster, nodes) 
        
        if kekulize_flag is False:
            print("Warning: Unable to fully satisfy valence for functional group, revaluate the valece in nodes") 
            ###################### 更新node上稠合位点的价键，部分位点的双键可能在环外 ######################
            # 1. 提取所有的稠合边
            fused_edges = [anchor[0] for anchor in self.global_anchors if anchor[1] == 3]  # 双原子以上稠合边
            fused_edges_in_cluster = [fused_edge for fused_edge in fused_edges if fused_edge[0] in cluster and fused_edge[1] in cluster] 
            target_2_local_idx_map = {atom_idx: i for i, atom_idx in enumerate(cluster)}  
            local_fused_edges_in_cluster = [(target_2_local_idx_map[u], target_2_local_idx_map[v]) for u, v in fused_edges_in_cluster] 
            # 2. 维护稠合原子相关的稠合边 
            edge_info_of_fused_nodes = self._calc_edge_info_of_fused_nodes(nodes) # 获取稠合原子相关的边信息  
            edge_info_of_fused_nodes = self._update_saturated_fused_nodes(nodes, edge_info_of_fused_nodes) # 若为饱和原子，三根键均为单键 
           
            for fused_in_cluster, fused_in_mol in zip(local_fused_edges_in_cluster, fused_edges_in_cluster): 
                neibor_cluster, neibor_idx = self._find_neighbor_fused_cluster(fused_in_mol, fungroup_idx) # 寻找另一个稠合环
                neibor_nodes, neibor_edges_from_mol = self._init_node_and_edge(neibor_idx, neibor_cluster) # 提取另一个稠合环的node & edge
                # 根据fused_in_cluster的两个原子，来给出双键边候选，若稠合边满足双键，候选直接维稠合边； 否则，非饱和原子另外两条边选择一条，此刻需要copy nodes & edges来验证，
                # 建议新开两个函数 1. 寻找候选边 2. 检查双键候选的环合理性
                # 检查 fused_in_cluster 是否可能形成双键
                double_bond_atom_idx = [node['global_atom_idx'] for idx, node in nodes if idx in fused_in_cluster and node['valence_in_mol'] > node['degree_in_mol']]
                # 进一步根据edge_info_of_fused_nodes 检查 double_bond_atom_idx 是否满足双键条件
                double_bond_atom_idx = self._check_double_bond_atom(double_bond_atom_idx, edge_info_of_fused_nodes, neibor_cluster)

                # 采用全局idx 方便后续处理, 若稠合键不能双键，找另外两个可能的edge 
                double_bond_idxs_candidate = [double_bond_atom_idx] if len(double_bond_atom_idx) == 2 else self._select_double_bond_candidates(double_bond_atom_idx[0], fused_in_mol, edge_info_of_fused_nodes) 
                
                # 通过edge_info_of_fused_nodes 备份 & 更新候选node, 尝试生成edge (假定已知双键，然后更新node上funcgroup下的valence)
                for idx, double_bond_idxs in enumerate(double_bond_idxs_candidate):
                    neibor_nodes_tmp = self._update_valence(neibor_nodes, edge_info_of_fused_nodes, double_bond_idxs) 
                    local_2_target_idx_map_tmp = {i: atom_idx for i, atom_idx in enumerate(neibor_cluster)}
                    target_2_local_idx_map_tmp = {atom_idx: i for i, atom_idx in enumerate(neibor_cluster)}
                    if double_bond_idxs[0] not in neibor_cluster or double_bond_idxs[1] not in neibor_cluster: # 需要找到neibor内的edge位置 
                        single_bond_idxs = double_bond_idxs_candidate[1 - idx] # 只有两个候选1-idx
                        fused_bonds = [(target_2_local_idx_map_tmp[single_bond_idxs[0]], target_2_local_idx_map_tmp[single_bond_idxs[1]], 1)]
                    else:
                        fused_bonds = [(target_2_local_idx_map_tmp[double_bond_idxs[0]], target_2_local_idx_map_tmp[double_bond_idxs[1]], 2)]
                    neibor_edges_tmp, neibor_kekulize_flag_tmp = self._build_edges(neibor_cluster, neibor_nodes_tmp, fused_bonds = fused_bonds) 
                    global_neibor_edges_tmp = {tuple(sorted([local_2_target_idx_map_tmp[u], local_2_target_idx_map_tmp[v]])): data['bond_type'] for u, v, data in neibor_edges_tmp}
                    if neibor_kekulize_flag_tmp:  
                        # 更新稠合边信息，便于后续使用 
                        _edge_info_of_fused_nodes = self._update_edge_info_of_fused_nodes(edge_info_of_fused_nodes, double_bond_idxs, global_neibor_edges_tmp) # 更新保存双键的字典      
                        # 进一步检查稠合位点是否存在化学键超出阈值
                        if self._check_fused_node_overvalence(_edge_info_of_fused_nodes, neibor_nodes_tmp) is False: 
                            edge_info_of_fused_nodes = _edge_info_of_fused_nodes  # 确认更新
                            break 
            # 利用最终更新的edge_info_of_fused_nodes 来更新最终的nodes  
            nodes = self._update_valence(nodes, edge_info_of_fused_nodes, []) 
            edges, kekulize_flag = self._build_edges(cluster, nodes)
            assert kekulize_flag is True, "Failed to kekulize even after calibration, please check the functional group structure."

    
        nodes, edges = self._canonicalmap_nodes_and_edges(nodes, edges)
        G = nx.Graph()
        G.add_nodes_from(nodes); G.add_edges_from(edges)
        return G, self._nx_2_smiles(G), self._nx_2_smiles(G,sanitize=False), [node[1]['global_atom_idx'] for node in nodes]  # 返回canonical后的ntx & smiles & 全局原子idx列表 

    def _extract_subgraph_2_ntx(self, fungroup_idx: int, cluster: Tuple[int]) -> Dict:
        '''从目标分子的ntx 提取子图，针对非环类体系'''
        nodes_from_mol, edges_from_mol = self._extract_subgraph_nodes_and_edges(fungroup_idx, cluster)  
        # 获取原子degree & valence 
        degree_in_funcgroup = {idx: self._calc_degree_in_funcgroup(idx, edges_from_mol) for idx, node in nodes_from_mol} 
        valence_in_funcgroup = {idx: self._calc_valence_in_funcgroup(idx, edges_from_mol) for idx, node in nodes_from_mol}  
        nodes = self._adjust_atom_nodes(nodes_from_mol, degree_in_funcgroup, valence_in_funcgroup, 0) 
        
        nodes, edges = self._canonicalmap_nodes_and_edges(nodes, edges_from_mol) 

        G = nx.Graph()
        G.add_nodes_from(nodes); G.add_edges_from(edges)
        return G, self._nx_2_smiles(G), self._nx_2_smiles(G,sanitize=False), [node[1]['global_atom_idx'] for node in nodes]  # 返回canonical后的ntx & smiles & 全局原子idx列表  

    # 官能团级的连接 & 位点确认, coarse grain 暂时不需要， 下一个class需要
    # anchors需要确定位点连接化学键类型(可能存在双键、三键连接)
    def _identify_fungroup_anchors(self):    
        for funggroup_idx, cluster in enumerate(self.target_mol.all_func_group_in_mol):
            self._find_fused_anchors(cluster, funggroup_idx); self._find_connection_anchors(cluster, funggroup_idx) # 确认锚点 
        
        for anchor in self.global_anchors:
            # anchor: ((atom_idx1, atom_idx2), anchor_type) / ((atom_idx1,), anchor_type) 
            if anchor[1] == 1 or anchor[1] == 4:  # 连接锚点, 1单键；4双键 
                self.global_donor_acceptor_map[tuple([anchor[0][0]])].add(anchor[0][1]); self.global_donor_acceptor_map[tuple([anchor[0][1]])].add(anchor[0][0])
            else:  # 稠合锚点 
                self.global_donor_acceptor_map[tuple(sorted(anchor[0]))].update(tuple(sorted(anchor[0]))) 
        
        return  

    def _to_dict(self, FuncGroup_withring_ntx: List, FuncGroup_nonring_ntx: List, Smiles_withring: List, Smiles_nonring: List, Global_atomidx_withring: List, Global_atomidx_nonring: List, Smiles_withring_noncanonical: List, Smiles_nonring_noncanonical: List) -> Dict:
        '''将分解结果打包为字典形式返回'''
        return {'funcgroup_withring_ntx': FuncGroup_withring_ntx, 
                'funcgroup_nonring_ntx': FuncGroup_nonring_ntx,
                'funcgroup_smiles_withring': Smiles_withring,
                'funcgroup_smiles_nonring': Smiles_nonring,
                'funcgroup_smiles_withring_noncanonical': Smiles_withring_noncanonical,
                'funcgroup_smiles_nonring_noncanonical': Smiles_nonring_noncanonical,
                'global_anchors': self.global_anchors, 
                'global_donor_acceptor_map': dict(self.global_donor_acceptor_map),
                'global_atomidx_withring': Global_atomidx_withring,
                'global_atomidx_nonring': Global_atomidx_nonring
                }
    
    # ==================================================
    #        main function（顶层），调用内部函数
    # ==================================================
    def decompose(self, mol: rdkit.Chem.Mol) -> Dict: 
        '''主入口：执行分子分解流程，得到官能团的ntx, 官能团粗粒化连接，目标分子下锚点间的map等'''
        # target mol 的 原子 + 边 + 官能团索引 
        self._construct_target_mol(mol) # 得到target_mol object 

        # 获取目标分子内的给受体锚点anchor & anchor map  
        self._identify_fungroup_anchors()  

        # 寻找同时属于三个环的稠合原子 
        self._find_triple_fused_anchors() 

        # 获取官能团级ntx, 包含rdkit获取的本征特征 & 锚点等自定义特征
        # ring 官能团 

        FuncGroup_withring_ntx, Smiles_withring, Smiles_withring_noncanonical, Global_atomidx_withring = (zip(*[
                self._convert_mol_2_ntx(fungroup_idx, cluster)
        for fungroup_idx, cluster in enumerate(self.target_mol.ring_funcgroup)]) if len(self.target_mol.ring_funcgroup) > 0 else ([], [], [], [])
        ) 


        # nonring官能团
        FuncGroup_nonring_ntx, Smiles_nonring, Smiles_nonring_noncanonical, Global_atomidx_nonring = (zip(*[
            self._extract_subgraph_2_ntx(fungroup_idx, cluster)
        for fungroup_idx, cluster in enumerate(self.target_mol.nonring_funcgroup)]) if len(self.target_mol.nonring_funcgroup) > 0 else ([], [], [], [])
        )
        return self._to_dict(list(FuncGroup_withring_ntx) , list(FuncGroup_nonring_ntx), 
                             list(Smiles_withring), list(Smiles_nonring), 
                             list(Global_atomidx_withring), list(Global_atomidx_nonring),
                             list(Smiles_withring_noncanonical), list(Smiles_nonring_noncanonical)
                             ) # 返回的的均为canonical后的结果


class FuncGroup_Tokenizer(object):
    """ 
    Class for functional group tokenization based on target molecule. 
    canonical functional groups + all anchor sites in functional groups + donor anchors in functional groups  -> tokens  
    """
    def __init__(self):
        self.bond_dict = {
                1: Chem.rdchem.BondType.SINGLE,
                2: Chem.rdchem.BondType.DOUBLE,
                3: Chem.rdchem.BondType.TRIPLE,
                4: Chem.rdchem.BondType.AROMATIC    
            }

    def _construct_global_context(self, mol: rdkit.Chem.Mol, funcgroup_data: Dict, priority_ring_first : bool = True) -> None:
        '''构造目标分子的全局上下文信息，如官能团ntx, 锚点等'''
        # class MolecularContext 数据 
        self.target_mol = MolecularContext(mol) 
        self.target_mol_ntx = self.target_mol.mol_ntx 
        self.token_vocab = [] # 全局token vocab 
        # class FuncGroup_Decomposer 数据 
        self.funcgroup_data = {'funcgroup_withring_ntx': funcgroup_data['funcgroup_withring_ntx'],
                               'funcgroup_nonring_ntx': funcgroup_data['funcgroup_nonring_ntx'],
                               'funcgroup_smiles_withring': funcgroup_data['funcgroup_smiles_withring'],
                               'funcgroup_smiles_nonring': funcgroup_data['funcgroup_smiles_nonring'], 
                               'funcgroup_smiles_withring_noncanonical': funcgroup_data['funcgroup_smiles_withring_noncanonical'],
                               'funcgroup_smiles_nonring_noncanonical': funcgroup_data['funcgroup_smiles_nonring_noncanonical'],
                               'global_atomidx_withring': funcgroup_data['global_atomidx_withring'],
                               'global_atomidx_nonring': funcgroup_data['global_atomidx_nonring']
                                }
        self.global_anchors = funcgroup_data['global_anchors']
        self.global_donor_acceptor_map = funcgroup_data['global_donor_acceptor_map']  
        self.priority_ring_first = priority_ring_first 
        return  
    
    # ==========================
    # 通用、无状态工具函数层（最底层）
    # ==========================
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

    def _nx_2_mol(self, G: nx.Graph) -> rdkit.Chem.Mol:
        '''将ntx图转化为rdkit mol'''
        mol = Chem.RWMol()
        for node, data in G.nodes(data=True):
            atom = Chem.Atom(data['Z'])
            mol.AddAtom(atom) 
        for u, v, data in G.edges(data=True):
            bond_type = data['bond_type']
            mol.AddBond(u, v, order = self.bond_dict.get(bond_type, Chem.rdchem.BondType.SINGLE)) # u, v 必然 0 计数 
        return mol.GetMol()
    
    def _nx_2_smiles(self, G: nx.Graph, sanitize=True) -> str:
        '''将ntx图转化为smiles字符串'''
        mol = self._nx_2_mol(G)
        Chem.SanitizeMol(mol) if sanitize else None
        return Chem.MolToSmiles(mol, canonical=True)  

    def _get_global_atom_idx(self, ntx: Dict) -> List[int]:
        '''获取ntx图中所有原子的全局idx'''
        return [node['global_atom_idx'] for idx, node in ntx.nodes(data=True)]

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
    
    def _anchor_type_match(self, acceptor_anchor_type: int, donor_nodes: List[Tuple], donor_global_anchor_idx: tuple) -> bool:
        '''判断给体锚点类型与受体锚点类型是否匹配'''
        donor_anchor_type, donor_free_valence = [(node['anchor'], node['valence_in_mol'] - node['valence_in_funcgroup']) for idx, node in donor_nodes if node['global_atom_idx'] in donor_global_anchor_idx][0]
        if abs(acceptor_anchor_type) == 4:
            return abs(donor_anchor_type) == 4 
        return (abs(donor_anchor_type) == 1 or donor_free_valence > 2)  # 单键锚点或自由价键大于2的双键均可连接
    
    def _calc_last_anchor_idx(self, ring_anchor):
        return max([idx[0] for idx in ring_anchor if idx[1] !=0])  # 若无锚点，返回-1
        
    def _resort_nodes(self, ring_anchor):
        return sorted(ring_anchor, key=lambda x: x[0]) # 根据原子idx排序
    
    def _compare_nodes(self, ring_forward, ring_reverse, compare_idx):
        for ring_f, ring_r in zip(ring_forward, ring_reverse):
            if ring_f[compare_idx] == ring_r[compare_idx]: # 若相等，继续比较下一位 
                continue
            return 0 if ring_f[compare_idx] > ring_r[compare_idx] else 1 
        return -1  # 完全相等 
    
    def _locate_ringfuncgroup_token(self, donor_global_anchor: Tuple, intermediate_funcgroup_id: List, acceptor_anchor_type: int) -> Any:
        func_idx = None; funcgroup_id = [idx[0] for idx in intermediate_funcgroup_id if idx[1] == 1]
        for idx, cluster in enumerate(self.funcgroup_data['global_atomidx_withring']):
            if all(atom in cluster for atom in donor_global_anchor) and idx not in funcgroup_id:
                # 若锚点类型为连接锚点，需进一步判断给受体锚点类型是否匹配 
                if acceptor_anchor_type in (1, 4, -1, -4) and not self._anchor_type_match(acceptor_anchor_type, self.funcgroup_data['funcgroup_withring_ntx'][idx].nodes(data=True), donor_global_anchor):
                    continue 
                func_idx = idx; break
        if func_idx is None:
            return None
        ntx = self.funcgroup_data['funcgroup_withring_ntx'][func_idx] 
        intermediate_idx = [idx for idx, node in ntx.nodes(data=True) if node['global_atom_idx'] in donor_global_anchor]
        global_idx = [node['global_atom_idx'] for idx, node in ntx.nodes(data=True) if node['global_atom_idx'] in donor_global_anchor] 
        return (func_idx, tuple(intermediate_idx), tuple(global_idx), 1)
    
    def _locate_noringfuncgroup_token(self, donor_global_anchor: Tuple, intermediate_funcgroup_id: List, acceptor_anchor_type: int) -> Any:
        func_idx = None; funcgroup_id = [idx[0] for idx in intermediate_funcgroup_id if idx[1] == 0]
        for idx, cluster in enumerate(self.funcgroup_data['global_atomidx_nonring']):
            if all(atom in cluster for atom in donor_global_anchor) and idx not in funcgroup_id:
                # 若锚点类型为连接锚点，需进一步判断给受体锚点类型是否匹配 
                if acceptor_anchor_type in (1, 4, -1, -4) and not self._anchor_type_match(acceptor_anchor_type, self.funcgroup_data['funcgroup_nonring_ntx'][idx].nodes(data=True), donor_global_anchor):
                    continue     
                func_idx = idx; break
        if func_idx is None:
            return None
        ntx = self.funcgroup_data['funcgroup_nonring_ntx'][func_idx] 
        intermediate_idx = [idx for idx, node in ntx.nodes(data=True) if node['global_atom_idx'] in donor_global_anchor]
        global_idx = [node['global_atom_idx'] for idx, node in ntx.nodes(data=True) if node['global_atom_idx'] in donor_global_anchor]
        return (func_idx, tuple(intermediate_idx), tuple(global_idx), 0) 
               
    def _select_candidate_tokens(self, candidate_tokens: List[Tuple], intermediate_funcgroup_id: Tuple) -> Tuple:
        _candidates = [token for token in candidate_tokens if (token[0],token[2]) not in intermediate_funcgroup_id] # 过滤掉已经使用过的funcgroup  
        assert len(_candidates) > 0, "No valid candidate tokens found for the given donor anchor."  
        return _candidates[0] # 选择第一个候选token

    def _calc_cycle_atom_map(self, donor_edges: List) -> Dict:
        n_donor_atoms = max([max(u, v) for u, v, data in donor_edges]) + 1 
        covalent_max = np.zeros((n_donor_atoms, n_donor_atoms), dtype=int)
        for u, v, data in donor_edges:
            covalent_max[u, v], covalent_max[v, u] = 1, 1  # 共价键连接 
        atom_cycle = nx.cycle_basis(nx.from_numpy_array(covalent_max))[0]  # 计算环信息 
        cycle_atom_map = {atom_cycle[-1]: atom_cycle[0]}  # 环内原子映射
        for i in range(len(atom_cycle) -1):
            cycle_atom_map[atom_cycle[i]] = atom_cycle[i + 1] 
        return cycle_atom_map 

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
        _donor_edges = []; donor_edge_type = {tuple(sorted([u, v])): data['bond_type'] for u, v, data in donor_edges}  # donor边类型字典  
        if donor_edge_type[tuple(sorted([donor_anchor_idx[0],donor_anchor_idx[1]]))] == 2:  # 双键连接锚点
            return donor_edges  # 默认不变   
        
        for u, v, data in donor_edges:
            _donor_edges.append((u, v, {'bond_type': donor_edge_type[tuple(sorted([cycle_atom_map[u], cycle_atom_map[v]]))]}))  # 默认不变
        return _donor_edges

    def _remove_redundant_id(self, intermediate_ntxs: List) -> List: 
        intermediate_id = [
              tuple(sorted([node_data['global_atom_idx'] for _, node_data in ntx.nodes(data=True)]))
              for ntx in intermediate_ntxs
        ]
        return [i for i, smi in enumerate(intermediate_id) if smi not in intermediate_id[:i]]  
        
    def _remove_redundant_intermediates(self, intermediate_ntxs: List[Dict], intermediate_clusters: List[Tuple], intermediate_funcgroup_id: List[Tuple]) -> Tuple[List[Dict], List[Tuple], List[Tuple]]:
        unique_id = self._remove_redundant_id(intermediate_ntxs)
        return [intermediate_ntxs[i] for i in unique_id], [intermediate_clusters[i] for i in unique_id], [intermediate_funcgroup_id[i] for i in unique_id] 
    
    def _remove_nonring_id(self, intermediate_cg_idxs: List) -> List[int]:
        unique_id = [i for i, cg_idx in enumerate(intermediate_cg_idxs) if cg_idx[-1][1] == 1] 
        return unique_id if len(unique_id) > 0 else [ii for ii in range(len(intermediate_cg_idxs))]
        
    def _remove_nonring_intermediates(self, intermediate_ntxs: List[Dict], intermediate_clusters: List[Tuple], intermediate_funcgroup_id: List[Tuple]) -> Tuple[List[Dict], List[Tuple], List[Tuple]]:
        unique_id = [i for i, funcgroup_id in enumerate(intermediate_funcgroup_id) if funcgroup_id[-1][1] == 1]
        if len(unique_id) == 0: return intermediate_ntxs, intermediate_clusters, intermediate_funcgroup_id 
        return [intermediate_ntxs[i] for i in unique_id], [intermediate_clusters[i] for i in unique_id], [intermediate_funcgroup_id[i] for i in unique_id] 

    def _locate_double_bond_anchor_idx(self, intermediate_edges_type: Dict, intermediate_acceptor_anchor_idx: Tuple, global_anchor_idx: Tuple) -> Tuple:  
        local_to_global_map = {idx: global_idx for idx, global_idx in zip(intermediate_acceptor_anchor_idx, global_anchor_idx)} 
        local_double_anchor_idx = (intermediate_acceptor_anchor_idx[0], intermediate_acceptor_anchor_idx[1]) if intermediate_edges_type.get(tuple(sorted([intermediate_acceptor_anchor_idx[0], intermediate_acceptor_anchor_idx[1]])), 1) == 2 else (intermediate_acceptor_anchor_idx[1], intermediate_acceptor_anchor_idx[2])
        double_anchor_idx = (local_to_global_map[local_double_anchor_idx[0]], local_to_global_map[local_double_anchor_idx[1]])
        return double_anchor_idx if intermediate_edges_type.get(double_anchor_idx, 1) == 2 else ()
    
    def _convert_anchor_to_cg(self, anchor_idx: Tuple, intermediate_clusters: List[int]) -> Tuple:
        curr_anchor = anchor_idx[0]; cg_type = anchor_idx[2]
        if len(curr_anchor) == 3: # 三原子稠合存在两个cg
            cg_idx_0 = [ii for ii, cluster in enumerate(intermediate_clusters) if curr_anchor[0] in cluster and curr_anchor[1] in cluster]
            cg_idx_1 = [ii for ii, cluster in enumerate(intermediate_clusters) if curr_anchor[1] in cluster and curr_anchor[2] in cluster]
            assert len(cg_idx_0) == 1 and len(cg_idx_1) == 1, "Failed to locate coarse-grained indices for triple-fused anchor." 
            return ((cg_idx_0[0], cg_idx_1[0]), cg_type)
        else:
            cg_idx = [ii for ii, cluster in enumerate(intermediate_clusters) if all(atom in cluster for atom in curr_anchor)] 
            assert len(cg_idx) == 1, "Failed to locate coarse-grained index for double-fused anchor."
            return ((cg_idx[0],), cg_type)

    
    def _Canonicaled_candidate(self, candidates_forward: List[List[int]], candidates_forward_anchor: List[List[Tuple]], candidates_reverse: List[List[int]], candidates_reverse_anchor: List[List[Tuple]]) -> List[int]:
        '''选择最佳的canonical化结果，最大编号锚点尽可能靠前，三原子锚点尽可能靠前，双原子稠合锚点尽可能靠前，双键连接锚点尽可能靠前，单键连接锚点分子环境下价态多的尽可能靠前 '''
        # 先取出candidates_forward & candidates_reverse 各自最大锚点最小的list 
        forward_idx_level_0 = np.argmin([self._calc_last_anchor_idx(ring_anchor) for ring_anchor in candidates_forward_anchor]) if len(candidates_forward) >0 else 100 
        reverse_idx_level_0 = np.argmin([self._calc_last_anchor_idx(ring_anchor) for ring_anchor in candidates_reverse_anchor]) if len(candidates_reverse) >0 else 100
        candidate_forward, candidate_forward_anchor = (candidates_forward[forward_idx_level_0], candidates_forward_anchor[forward_idx_level_0]) if forward_idx_level_0 < 100 else ([], [])
        candidate_reverse, candidate_reverse_anchor = (candidates_reverse[reverse_idx_level_0], candidates_reverse_anchor[reverse_idx_level_0]) if reverse_idx_level_0 < 100 else ([], [])
        
        assert forward_idx_level_0 < 100 or reverse_idx_level_0 < 100, "No valid candidate found for canonicalization." 
        if reverse_idx_level_0 == 100: return candidate_forward
        if forward_idx_level_0 == 100: return candidate_reverse 
        # 正反向第一个非0锚点 
        forward_anchor_idx_level_0 = self._calc_last_anchor_idx(candidate_forward_anchor)
        reverse_anchor_idx_level_0 = self._calc_last_anchor_idx(candidate_reverse_anchor)
        if forward_anchor_idx_level_0 == reverse_anchor_idx_level_0:  #  若相等，进入下一级判断,锚点类型评分
            candidate_forward_anchor_resorted = self._resort_nodes(candidate_forward_anchor)
            candidate_reverse_anchor_resorted = self._resort_nodes(candidate_reverse_anchor) 
            idx_level_1 = self._compare_nodes(candidate_forward_anchor_resorted, candidate_reverse_anchor_resorted, 1)  # 根据锚点类型比较 
            if idx_level_1 == -1: # 三级判断，连接锚点的价态评分
                idx_level_2 = self._compare_nodes(candidate_forward_anchor_resorted, candidate_reverse_anchor_resorted, 2)  # 根据连接锚点价态比较 
                return candidate_forward if idx_level_2 == 0 else candidate_reverse # 若为-1，说明完全相等，随机选择即可
            else:
                return candidate_forward if idx_level_1 == 0 else candidate_reverse 
        else:
            return candidate_forward if forward_anchor_idx_level_0 < reverse_anchor_idx_level_0 else candidate_reverse
    
    def _Reverse_nonring_anchor(self, ntx: Dict, donor_anchor_idx: Tuple) -> Tuple[List[Tuple], Tuple]: 
        '''主要针对全同双原子体系，锚点重新排序'''
        # 1. 取 node 特征, 包括 anchor, valence, Z
        anchor_list = [d['anchor'] for n, d in ntx.nodes(data=True)]
        valence_list = [d['valence_in_funcgroup'] for n, d in ntx.nodes(data=True)] 
        valence_in_mol_list = [d['valence_in_mol'] for n, d in ntx.nodes(data=True)] 
        Z_list = [d['Z'] for n, d in ntx.nodes(data=True)] 
        if len(anchor_list) != 2:
            return [(idx, anchor_list[idx], valence_list[idx], valence_in_mol_list[idx], Z_list[idx]) for idx in range(len(anchor_list))], donor_anchor_idx  # 仅处理双原子全同体系
        
        # 生成特征 
        fingerprint_0 = [(0, anchor_list[0], valence_list[0], valence_in_mol_list[0], Z_list[0]), (1, anchor_list[1], valence_list[1], valence_in_mol_list[1], Z_list[1])]
        fingerprint_1 = [(0, anchor_list[1], valence_list[1], valence_in_mol_list[1], Z_list[1]), (1, anchor_list[0], valence_list[0], valence_in_mol_list[0], Z_list[0])]
       
        if Z_list[0] != Z_list[1]: return fingerprint_0, donor_anchor_idx  # 仅处理双原子全同体系
        # 对比全同双原子锚点的顺反向特征 
        if anchor_list[0] < anchor_list[1]: return fingerprint_1, tuple([1 - donor_anchor_idx[0]]) # 给体锚点翻转 （可选0， 1） 
        if anchor_list[0] == anchor_list[1] and valence_in_mol_list[0] < valence_in_mol_list[1]: return fingerprint_1, tuple([1 - donor_anchor_idx[0]])
        if anchor_list[0] == anchor_list[1] and valence_in_mol_list[0] == valence_in_mol_list[1]: return fingerprint_0, tuple([0]) # 全同锚点下，给体锚点设置为0
        return fingerprint_0, donor_anchor_idx  # 非环一律0


    def _Move_anchor_forward(self, ntx: Dict, donor_anchor_idx: Tuple) -> Tuple[List[Tuple], Tuple]:
        # 1. 取 node 特征, 包括 anchor, valence, Z   
        anchor_list = [d['anchor'] for n, d in ntx.nodes(data=True)]
        valence_list = [d['valence_in_funcgroup'] for n, d in ntx.nodes(data=True)] 
        valence_in_mol_list = [d['valence_in_mol'] for n, d in ntx.nodes(data=True)] 
        Z_list = [d['Z'] for n, d in ntx.nodes(data=True)] 
        # 2. 得到环的索引 
        node_map_0 = {u:v for (u,v,_) in nx.find_cycle(ntx, orientation='ignore')} 
        node_map_1 = {v:u for (u,v,_) in nx.find_cycle(ntx, orientation='ignore')}
        ring = np.arange(len(Z_list)).tolist()  # 环的索引列表
        # 确认canonical化的 ring 排序就是0,1,2,3,4 
        assert all([node_map_0[ring[ii]] == (ring[(ii+1) % len(ring)]) for ii in range(len(ring))]) or \
                  all([node_map_1[ring[ii]] == (ring[(ii+1) % len(ring)]) for ii in range(len(ring))]), "The ring nodes are not in expected order."    
        
        # 3. 寻找锚点的的起点
        start_idx = [idx for idx in ring if anchor_list[idx] != 0][0]  # 第一个锚点位置 
        # 基于该起点， 构造anchor & 化学键信息 
        anchor_list_from_start = [anchor_list[(start_idx + i) % len(ring)] for i in range(len(ring))] 
        valence_in_mol_list_from_start = [valence_in_mol_list[(start_idx + i) % len(ring)] for i in range(len(ring))]
        
        # 构造特征
        donor_feature_full = [(valence_list[(start_idx + i) % len(ring)], valence_in_mol_list[(start_idx + i) % len(ring)], Z_list[(start_idx + i) % len(ring)]) for i in range(len(ring))]
        donor_feature = [(valence_list[(start_idx + i) % len(ring)], Z_list[(start_idx + i) % len(ring)]) for i in range(len(ring))]
        # 顺反遍历环，寻找相同特征的起点， 同时检查何时锚点总量最小  
        candiates_forward = []; candidates_reverse = []; candidates_forward_anchor = []; candidates_reverse_anchor = [] 
        for idx in ring:
            candidate_feature_forward = [(valence_list[(idx + i) % len(ring)], Z_list[(idx + i) % len(ring)]) for i in range(len(ring))]
            candidate_feature_reverse = [(valence_list[(idx - i) % len(ring)], Z_list[(idx - i) % len(ring)]) for i in range(len(ring))]
            if candidate_feature_forward == donor_feature:
                ring_list = [(idx + i) % len(ring) for i in range(len(ring))]
                candiates_forward.append(ring_list)
                candidates_forward_anchor.append([(ring_idx, anchor, valence_in_mol) for anchor, ring_idx, valence_in_mol in zip(anchor_list_from_start, ring_list, valence_in_mol_list_from_start)])
                
            if candidate_feature_reverse == donor_feature:
                ring_list = [(idx - i) % len(ring) for i in range(len(ring))]
                candidates_reverse.append(ring_list)
                candidates_reverse_anchor.append([(ring_idx, anchor, valence_in_mol) for anchor, ring_idx, valence_in_mol in zip(anchor_list_from_start, ring_list, valence_in_mol_list_from_start)])
        
        canonicaled_idxs = self._Canonicaled_candidate(candiates_forward, candidates_forward_anchor, candidates_reverse, candidates_reverse_anchor)
        
        canonical_map = {old_idx: new_idx for new_idx, old_idx in zip(canonicaled_idxs, [(start_idx + i) % len(ring) for i in range(len(ring))])}
        canonical_donor_anchor_idx = tuple([canonical_map[idx] for idx in donor_anchor_idx])
        sorted_feature = sorted([(idx, anchor, feature[0], feature[1], feature[2]) for idx, anchor, feature in zip(canonicaled_idxs, anchor_list_from_start, donor_feature_full)], key=lambda x: x[0])
        # 修改canonical_donor_anchor_idx 顺序，保证连续性
        for ii in range(len(sorted_feature)):
            donor_candidate = [(ii+idx) % len(sorted_feature) for idx in range(len(donor_anchor_idx))] 
            if set(donor_candidate) == set(canonical_donor_anchor_idx):
                canonical_donor_anchor_idx = tuple(donor_candidate)
                break 
        return sorted_feature, canonical_donor_anchor_idx 
    
    def _Move_donor_anchor_forward(self, donor_anchors: Tuple[int], anchor_feature: List[Tuple]) -> List[int]:
        '''如果存在相同类型锚点，通过正反向平移检查同构图，将锚点位置尽可能前移'''
        attrs = {feature[0]: (feature[1], feature[2], feature[3], feature[4]) for feature in anchor_feature}  # 取 node 特征
        ring = [i for i in range(len(anchor_feature))]  # 环的索引列表, _move_anchor_forward 已经保证环的canonical化顺序为0,1,2,3,4... 
        donor_feature = [attrs[a] for a in donor_anchors] # 取给体锚点特征 （必连续）
        candidates = []; candidate_max_anchor = []
        for idx in ring:
            candidate_feature_forward = [attrs[ring[(idx + i) % len(ring)]] for i in range(len(donor_anchors))]
            candidate_feature_reverse = [attrs[ring[(idx - i) % len(ring)]] for i in range(len(donor_anchors))]
            if candidate_feature_forward == donor_feature:
                ring_list = [ring[(idx + i) % len(ring)] for i in range(len(donor_anchors))]
                candidates.append(ring_list)
                candidate_max_anchor.append(max(ring_list))  
            if candidate_feature_reverse == donor_feature:
                ring_list = [ring[(idx - i) % len(ring)] for i in range(len(donor_anchors))]
                candidates.append(ring_list)
                candidate_max_anchor.append(max(ring_list)) 
        return sorted(candidates[candidate_max_anchor.index(min(candidate_max_anchor))])  
        
    def _Locate_anchor_information_in_funcgroup(self, token: Tuple) -> Tuple:
        '''基于token信息，定位官能团内的所有锚点'''
        ntx = self.funcgroup_data['funcgroup_withring_ntx'][token[0]] if token[3] == 1 else self.funcgroup_data['funcgroup_nonring_ntx'][token[0]]
        # 更新数据: 给体锚点， 全部锚点， 锚点类型            
        donor_anchors = tuple([idx for idx, node in ntx.nodes(data=True) if node['global_atom_idx'] in token[2]])  
        
        atoms = [(node['Z'], node['anchor'], node['degree_in_funcgroup'], node['valence_in_funcgroup'], node['degree_in_mol'], node['valence_in_mol']) for idx, node in ntx.nodes(data=True)]
        bonds = [(u, v, data['bond_type']) for u, v, data in ntx.edges(data=True)] 
        
        # 生成环类的描述符， 锚点尽可能前移，锚点前移后，给体锚点尽可能前移, 生成非环类描述符时，若为全同双原子锚点，同样需要前移锚点位置 
        anchor_features, _donor_anchors = self._Move_anchor_forward(ntx, donor_anchors) if token[3] == 1 else self._Reverse_nonring_anchor(ntx, donor_anchors)
        _donor_anchors = self._Move_donor_anchor_forward(_donor_anchors, anchor_features) if token[3] == 1 else sorted(_donor_anchors) # 构造排序后的给体锚点
        
        anchor_descriptor = 'allanchor_' + '_'.join([f'{feature[0]}*{feature[1]}*{feature[2]}*{feature[3]}*{feature[4]}' for feature in anchor_features]) + \
                            '_donor_' + '_'.join([f'{anchor_features[_idx][0]}*{anchor_features[_idx][1]}*{anchor_features[_idx][2]}*{anchor_features[_idx][3]}*{anchor_features[_idx][4]}' for _idx in _donor_anchors]) 
        #anchor_descriptor =  'anchor_' + '_'.join([f'{anchor_idx}*{atype}*{valence}*{valence_in_mol}*{Z}' for anchor_idx, atype, valence, valence_in_mol in all_anchors]) + '_donor_' + '_'.join([f'{anchor}' for anchor in _donor_anchors]) 
        return atoms, bonds, donor_anchors, anchor_descriptor 
    
    def _Update_nodes(self, intermediate_nodes: List, acceptor_anchor: Tuple, donor_anchor_idx: Tuple, donor_nodes: List) -> Tuple[Dict, Tuple]: 
        '''基于acceptor anchor & donor anchor 更新节点信息，需要同时考虑给受体锚点类型'''
        intermediate_nodes = copy.deepcopy(intermediate_nodes); donor_nodes = copy.deepcopy(donor_nodes) 
        intermediate_acceptor_anchor_idx, global_anchor_idx, acceptor_anchor_type = acceptor_anchor # 受体idx, 受体global idx, 锚点类型
        
        # 更新受体 
        for idx in intermediate_acceptor_anchor_idx:
            intermediate_nodes[idx].update({'anchor': -intermediate_nodes[idx]['anchor'], 'degree_in_funcgroup': intermediate_nodes[idx]['degree_in_funcgroup'] + 1, 'valence_in_funcgroup': intermediate_nodes[idx]['valence_in_funcgroup'] + 1})  # 更新anchor类型 & 连接度 & 价态
            if acceptor_anchor_type in (4, -4) and donor_nodes[donor_anchor_idx[0]]['anchor'] == 4: intermediate_nodes[idx].update({'valence_in_funcgroup': intermediate_nodes[idx]['valence_in_funcgroup'] + 1})  # 双键连接锚点，调整价态# 双键连接锚点，调整价态
            # 检查价键
            #if intermediate_nodes[idx]['valence_in_mol'] - intermediate_nodes[idx]['valence_in_funcgroup'] > 1:  # 仍然可以连接双键
            #    intermediate_nodes[idx].update({'anchor': -4})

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
            #if _donor_nodes[conn_idx]['valence_in_mol'] - _donor_nodes[conn_idx]['valence_in_funcgroup'] < 4: # 不足以连接两个双键
            #    _donor_anchor_type = 1 if (_donor_anchor_type == 4 and acceptor_anchor_type == 4) else _donor_anchor_type  # 双键连接双键锚点，调整锚点类型为单键 
            _donor_nodes[conn_idx].update({'anchor': -_donor_anchor_type, 'degree_in_funcgroup': _donor_nodes[conn_idx]['degree_in_funcgroup'] + 1, 'valence_in_funcgroup': _donor_nodes[conn_idx]['valence_in_funcgroup'] + 1}) 
            if acceptor_anchor_type in (4, -4) and _donor_anchor_type in (4, -4): _donor_nodes[conn_idx].update({'valence_in_funcgroup': _donor_nodes[conn_idx]['valence_in_funcgroup'] + 1})  # 双键连接锚点，调整价态  
            next_cluster = np.arange(len(donor_nodes)) + len(intermediate_nodes)  # 更新下一个原子簇索引 
        update_nodes = [node[1] for node in intermediate_nodes] + list(_donor_nodes)  # 更新节点列表
        return [(idx, node) for idx, node in enumerate(update_nodes)], list(next_cluster) 

    def _Update_edges(self, intermediate_ntx: Dict, acceptor_anchor: Tuple, token: Tuple, donor_ntx: Dict, reasonance_donor: bool) -> List[Dict]: 
        '''基于acceptor anchor & donor anchor 更新边信息'''
        intermediate_edges = copy.deepcopy(intermediate_ntx.edges(data=True)); donor_edges = copy.deepcopy(donor_ntx.edges(data=True)) 
        intermediate_nodes = copy.deepcopy(intermediate_ntx.nodes(data=True)); donor_nodes = copy.deepcopy(donor_ntx.nodes(data=True))
        n_acceptor_atoms, n_donor_atoms = len(intermediate_nodes), len(donor_nodes)  
        intermediate_acceptor_anchor_idx, global_anchor_idx, acceptor_anchor_type = acceptor_anchor # 受体idx, 受体global idx, 锚点类型
        local_token_id, donor_anchor_idx, donor_global_anchor_idx, funcgroup_type = token  # donor anchor idx, donor global anchor idx     
        
        intermediate_edges_type = {tuple(sorted([u, v])): data['bond_type'] for u, v, data in intermediate_edges}  # 中间体边类型字典 
        donor_edges_type = {tuple(sorted([u, v])): data['bond_type'] for u, v, data in donor_edges}  # donor边类型字典
        
        

        if acceptor_anchor_type == 2 or acceptor_anchor_type == 3 or acceptor_anchor_type == 5:  # 多原子稠合锚点
            donor_anchor_map = {global_idx : local_idx for local_idx, global_idx in zip(donor_anchor_idx, donor_global_anchor_idx)}
            acceptor_anchor_map = {global_idx : local_idx for local_idx, global_idx in zip(intermediate_acceptor_anchor_idx, global_anchor_idx)} 
            # 对齐锚点顺序 
            donor_anchor_idx = [donor_anchor_map[global_idx] for global_idx in donor_global_anchor_idx]  # donor anchor idx
            intermediate_acceptor_anchor_idx = [acceptor_anchor_map[global_idx] for global_idx in donor_global_anchor_idx]  
            node_map_fused = {donor_idx: acceptor_idx for donor_idx, acceptor_idx in zip(donor_anchor_idx, intermediate_acceptor_anchor_idx)} # donor anchor -> acceptor anchor 映射
            _node_unfused = [idx for idx in range(n_donor_atoms) if idx not in donor_anchor_idx]  # donor 非anchor节点列表
            node_unfused = {node_idx: idx + n_acceptor_atoms for idx, node_idx in enumerate(_node_unfused)}  # donor 非anchor节点映射
        else:
            node_unfused = {idx: idx + n_acceptor_atoms for idx in range(n_donor_atoms)} # donor 非anchor节点映射 

        if reasonance_donor and acceptor_anchor_type in (3, 5):  # 若给体存在共振结构， 可能需要调整donor边的bond type
            cycle_atom_map = self._calc_cycle_atom_map(donor_edges)  # 计算环内原子映射  
            # _donor_anchor_idx 为应当为双键的锚点idx, 需要自己找  
            # 根据global_anchor_idx, donor_global_anchor_idx, intermediate_acceptor_anchor_idx & donor_anchor_idx 确认双键的边 
            _acceptor_double_anchor_idx = self._locate_double_bond_anchor_idx(intermediate_edges_type, intermediate_acceptor_anchor_idx, global_anchor_idx) if len(intermediate_acceptor_anchor_idx) == 3 else global_anchor_idx
            _donor_anchor_idx =  [donor_anchor_idx[i] for i, global_idx in enumerate(donor_global_anchor_idx) if global_idx in _acceptor_double_anchor_idx] if len(donor_anchor_idx) ==3 else donor_anchor_idx 
            donor_edges = self._adjust_donor_edge_types(donor_edges, cycle_atom_map, tuple(sorted(_donor_anchor_idx))) if len(_donor_anchor_idx) > 0 else donor_edges  
        
        # 添加donor的edges 
        if acceptor_anchor_type == 2 or acceptor_anchor_type == 3 or acceptor_anchor_type == 5:  # 多原子稠合锚点    
            _donor_edges = []
            for u, v, data in donor_edges: 
                _u = node_map_fused[u] if u in node_map_fused else node_unfused[u]
                _v = node_map_fused[v] if v in node_map_fused else node_unfused[v] 
                if u in node_map_fused and v in node_map_fused:
                    bond_type = intermediate_edges_type[tuple(sorted([_u, _v]))] if u in node_map_fused and v in node_map_fused else data['bond_type']
                    _donor_edges.append((_u, _v, {'bond_type': bond_type})) 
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

    def _Update_Graph(self, intermediate_ntx: Dict, intermediate_clusters: List[Tuple]) -> Dict:
        '''
        基于更新后的节点 & 边信息，更新node信息，主要是多环稠合anchor的更新
        '''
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

    # ===============================
    # main函数调用的中间层 
    # ===============================
    def _decompose_nodes(self, site_clusters: List[Tuple], intermediate_clusters: List[Tuple], covalent_matrix: List[List[int]], intermediate_and_global_acceptor_sites: List[Tuple]) -> Tuple[List[Tuple], List[Tuple]]:
        '''将多原子稠合锚点拆解为三原子 & 双原子锚点'''
        node_type = {anchor_idx : anchor_type for anchor_idx, _, anchor_type in intermediate_and_global_acceptor_sites}
        double_fused_anchors = [cluster for cluster in site_clusters if len(cluster) == 2] # 本征双原子稠合锚点  
        _multiple_sites = [tuple(cluster) for cluster in site_clusters if len(cluster) > 2] # 多原子稠合锚点 
        _multiple_site_types = [tuple([node_type[idx] for idx in cluster]) for cluster in _multiple_sites]

        _anchors = list(chain.from_iterable(
            self._find_triple_fused_subclusters(cluster, cluster_type, intermediate_clusters, covalent_matrix) for cluster, cluster_type in zip(_multiple_sites, _multiple_site_types)
        )) # 基于chain 收集anchor 
        triple_fused_anchors = [anchor for anchor in _anchors if len(anchor) == 3]
        double_fused_anchors += [anchor for anchor in _anchors if len(anchor) == 2]
        return double_fused_anchors, triple_fused_anchors 

    def _locate_next_token(self, donor_global_anchor: Tuple, intermediate_funcgroup_id: List, acceptor_anchor_type: int) -> Tuple:
        # 若anchor为((0),(3)..) # 证明存在多个候选，先选择其中第一个
        token0 = self._locate_ringfuncgroup_token(donor_global_anchor, intermediate_funcgroup_id, acceptor_anchor_type)
        token1 = self._locate_noringfuncgroup_token(donor_global_anchor, intermediate_funcgroup_id, acceptor_anchor_type)
        assert(token0 is None or token1 is None), "only one type of funcgroup can match the donor anchor." 
        return token0 if token0 is not None else token1


    def _Attach_Funcgroup_to_Intermediate(self, intermediate_ntx: Dict, intermediate_cluster: List[Tuple], token: Tuple, acceptor_anchor: Tuple) -> Tuple: 
        '''基于token & acceptor anchor 拼接下一个中间体'''
        # 获取给体官能团信息, 需要global donor & accetor anchor 对比， 才能拼接/融合分子 
        funcgroup_idx, local_donor_anchor_idx, global_donor_anchor_idx, ring_or_noring = token 
        donor_ntx = self.funcgroup_data['funcgroup_withring_ntx'][funcgroup_idx] if ring_or_noring == 1 else self.funcgroup_data['funcgroup_nonring_ntx'][funcgroup_idx] 
        ######## 更新节点 & 边 & 原子簇信息 ######## 
        reasonance_donor = all([node['degree_in_funcgroup']== 2 and node['valence_in_funcgroup'] == 3 for idx, node in donor_ntx.nodes(data=True)])  # 判断给体官能团中是否存在共振结构  
        reasonance_donor = all([reasonance_donor, ring_or_noring == 1])  # 仅ring官能团考虑共振结构
        update_nodes, next_cluster = self._Update_nodes(intermediate_ntx.nodes(data=True), acceptor_anchor, local_donor_anchor_idx, donor_ntx.nodes(data=True))
        update_edges = self._Update_edges(intermediate_ntx, acceptor_anchor, token, donor_ntx, reasonance_donor)
        
        next_ntx = nx.Graph(); next_ntx.add_nodes_from(update_nodes); next_ntx.add_edges_from(update_edges)
        
        intermediate_cluster = list(intermediate_cluster) + list([tuple(next_cluster)])   
        next_ntx = self._Update_Graph(next_ntx, intermediate_cluster) 
        return next_ntx, intermediate_cluster 

    def _Detect_acceptor_anchors(self, intermediate_ntx: Dict, intermediate_clusters: List[Tuple], cg: bool = False) -> Any:
        '''检测中间体中的acceptor anchors, 连续四个以上原子时，需要拆解，保证中间原子为多环公有原子, intermediate_clusters需要拼接过程更新，类似：[(0,1,2,3),(1,2,4,6)]'''
        intermediate_and_global_acceptor_sites = [(intermediate_idx, node['global_atom_idx'], node['anchor']) for intermediate_idx, node in intermediate_ntx.nodes(data=True)] 
        intermediate_2_global_map = {intermediate_idx: node['global_atom_idx'] for intermediate_idx, node in intermediate_ntx.nodes(data=True)} 
        # 寻找连接型锚点 [(local anchor atom site tuple, global anchor atom site tuple, anchor type), ...] anchor type: 1-连接锚点 2-单原子稠合锚点 3-双原子稠合锚点  4-双键连接锚点
        single_atom_anchors_type0 = [(tuple([intermediate_idx]), tuple([global_idx]), anchor_type) for intermediate_idx, global_idx, anchor_type in intermediate_and_global_acceptor_sites if anchor_type == 1]
        single_atom_anchors_type1 = [(tuple([intermediate_idx]), tuple([global_idx]), anchor_type) for intermediate_idx, global_idx, anchor_type in intermediate_and_global_acceptor_sites if anchor_type == 4]         
        # 寻找单原子稠合锚点 
        single_fused_anchors = [(tuple([intermediate_idx]), tuple([global_idx]), anchor_type) for intermediate_idx, global_idx, anchor_type in intermediate_and_global_acceptor_sites if anchor_type == 2] 
        # 获取covalent matrix 
        covalent_matrix = nx.to_numpy_array(intermediate_ntx, dtype=int)  
        # 寻找多原子稠合锚点
        multiple_fused_sites = [(intermediate_idx, global_idx) for intermediate_idx, global_idx, anchor_type in intermediate_and_global_acceptor_sites if anchor_type in (3,5)]      
        # 获取连通子簇信息 
        subG = intermediate_ntx.subgraph([intermediate_idx for intermediate_idx, _, in multiple_fused_sites]) # 多原子子图
        # 分解多原子稠合锚点为三原子 & 双原子 
        double_fused_anchors, triple_fused_anchors = self._decompose_nodes(list(nx.connected_components(subG)), intermediate_clusters, covalent_matrix, intermediate_and_global_acceptor_sites) # cluster & cov_mat 需要指定 
        
        
        double_fused_anchors = [(tuple(idx for idx in anchor), tuple(intermediate_2_global_map[idx] for idx in anchor), 3) for anchor in double_fused_anchors] # 标记为双原子稠合锚点
        triple_fused_anchors = [(tuple(idx for idx in anchor), tuple(intermediate_2_global_map[idx] for idx in anchor), 3) for anchor in triple_fused_anchors] # 标记为三原子稠合锚点 
        #按优先级 三原子稠合锚点， 双原子稠合锚点，单原子稠合锚点，双键连接锚点，单键连接锚点
        # if smiles == 'C1=CC2NC3C=CC4[SiH2]C5C=CC=C6C7=CC=CC8B(C2C=C1)C3C4N(C65)C78':
        #     import pdb; pdb.set_trace()
        anchor_list = list(set(triple_fused_anchors)) if len(triple_fused_anchors) > 0 else list(set(double_fused_anchors)) if len(double_fused_anchors) > 0 else list(set(single_fused_anchors)) if len(single_fused_anchors) > 0 else list(set(single_atom_anchors_type1)) if len(single_atom_anchors_type1) > 0 else list(set(single_atom_anchors_type0))
        if cg:
            cg_list = [self._convert_anchor_to_cg(_anchor_list, intermediate_clusters) for _anchor_list in anchor_list]
            return anchor_list, cg_list
        else:
            return anchor_list  

    def _Detect_next_token(self, acceptor_anchors: List[Tuple], intermediate_funcgroup_id: Tuple) -> List[Tuple]:
        '''基于acceptor anchor & intermediate_ntx 选择下一个funcgroup + donor anchor -> token '''  
        tokens = []  # [(funcgroup_idx, donor anchor idx, ring or noring),...]
        for anchor in acceptor_anchors: 
            donor_global_anchor = tuple(self.global_donor_acceptor_map.get(anchor[1])) if (anchor[2] in (1, 4)) else anchor[1]  # 若是anchor 稠合点，原子是重复的
            assert donor_global_anchor is not None, "No donor anchor found for the given acceptor anchor."  
            # 基于acceptor anchor 找到对应的funcgroup idx, ring or nonring
            if anchor[2] == 1 or anchor[2] ==4:  # 连接锚点
                _tokens = [self._locate_next_token((donor_atom,), intermediate_funcgroup_id, anchor[2]) for donor_atom in donor_global_anchor]  
            else:  # 稠合锚点
                _tokens = [self._locate_next_token(donor_global_anchor, intermediate_funcgroup_id, anchor[2])] 
            _tokens = [_token for _token in _tokens if _token is not None]  # 过滤掉无法匹配的token
            tokens.append(_tokens[0] if len(_tokens) == 1 else self._select_candidate_tokens(_tokens, intermediate_funcgroup_id)) # 若存在多个，随机选择不在中间体中的token  
        
        return tokens 
    
    def _Grow_mol(self, intermediate_ntx: Dict, intermediate_cluster: List[Tuple], intermediate_funcgroup_idx: List[Tuple], token: Tuple, acceptor_anchor: Tuple) -> Tuple: 
        '''在acceptor anchors, intermediate_ntx, funcgroup, donor anchor基础上生成下一步中间体''' 
        next_ntxs = []; next_clusters = []; next_funcgroup_idxs = [] 
        for _token, _acceptor_anchor in zip(token, acceptor_anchor):
            next_funcgroup_idxs.append(intermediate_funcgroup_idx + [(_token[0], _token[3]),])  # 更新funcgroup idx 列表 
            next_ntx, next_cluster = self._Attach_Funcgroup_to_Intermediate(
                intermediate_ntx, intermediate_cluster, _token, _acceptor_anchor
            )  # 基于token & acceptor anchor 拼接下一个中间体
            next_ntxs.append(next_ntx); next_clusters.append(next_cluster) 

        return next_ntxs, next_clusters, next_funcgroup_idxs 
    
    # ==================================================
    #        main function（顶层），调用内部函数
    #     func1 基于分子获取token & func2 收集token 去重 
    # ==================================================
    def _FuncGroup_Tokenize(self, funcgroup_ntx: Dict, fungroup_idx: int, max_mol_num: int = 1000) -> List:
        '''单个分子，单个起始官能团，基于分子获取token'''
        tokens = [] # [(funcgroup_idx, donor anchor idx),...]，初始的token不需要，后续任选给体token并将给体token的anchor转变的受体anchor
        n_step = 0  # 步数累计，达到官能团总数说明目标分子拼接结束
        intermediate_ntxs = [funcgroup_ntx,]  # 初始中间体为起始官能团, 中间体: [intermediate_ntx ...]
        intermediate_clusters = [[tuple([idx for idx, node in funcgroup_ntx.nodes(data=True)])],]  # 初始中间体的func_idx
        intermediate_funcgroup_idxs = [[(fungroup_idx, 1),]]  # 初始中间体的(func_idx, 标记为环），后续新增会涉及(func_idx, 0: 标记为非环)
        
        while n_step < len(self.target_mol.all_func_group_in_mol):
            # 寻找所有可能的中间体位点，该class主要寻找给体token，暂时不考虑对称性中间体
            acceptor_anchors = [self._Detect_acceptor_anchors(intermediate_ntx, intermediate_cluster) for intermediate_ntx, intermediate_cluster in zip(intermediate_ntxs, intermediate_clusters)] # 所有可能中间体的acceptor anchors
            # 基于acceptor anchor + intermediate_ntx 选择下一个funcgroup + donor anchor -> token 
            next_tokens = [self._Detect_next_token(acceptor_anchor, intermediate_funcgroup_idx) for acceptor_anchor, intermediate_funcgroup_idx in zip(acceptor_anchors, intermediate_funcgroup_idxs)]
            
            tokens.extend(chain.from_iterable(next_tokens))  # 收集token  
            # 在acceptor anchors, intermediate_ntx, funcgroup, donor anchor基础上生成下一步中间体  
            results = [
                 self._Grow_mol(ntx, cluster, func_idx, token, accpetor_anchor)
                 for ntx, cluster, func_idx, token, accpetor_anchor in zip(
                     intermediate_ntxs, intermediate_clusters, intermediate_funcgroup_idxs, next_tokens, acceptor_anchors)
                 ]
            intermediate_ntxs, intermediate_clusters, intermediate_funcgroup_idxs = map(list, zip(*results))  # 更新中间体列表
            intermediate_ntxs, intermediate_clusters, intermediate_funcgroup_idxs = self._remove_redundant_intermediates(list(chain.from_iterable(intermediate_ntxs)), 
                                                                                                        list(chain.from_iterable(intermediate_clusters)), 
                                                                                                        list(chain.from_iterable(intermediate_funcgroup_idxs)))  # 去除冗余中间体                         
            if self.priority_ring_first and len(intermediate_ntxs) > max_mol_num * 0.2: # 数据量过大，优先考虑环类官能团拼接 
                intermediate_ntxs, intermediate_clusters, intermediate_funcgroup_idxs = self._remove_nonring_intermediates(intermediate_ntxs, intermediate_clusters, intermediate_funcgroup_idxs)  # 优先考虑环类官能团拼接
            sample_idx = np.arange(0, len(intermediate_ntxs), int(max(1, len(intermediate_ntxs)/max_mol_num)))  # 限制中间体数量
            intermediate_ntxs = [intermediate_ntxs[idx] for idx in sample_idx]
            intermediate_clusters = [intermediate_clusters[idx] for idx in sample_idx]
            intermediate_funcgroup_idxs = [intermediate_funcgroup_idxs[idx] for idx in sample_idx]
            n_step += 1
        return tokens 

    def _Build_Token_Vocab(self, save_pth: str) -> None:
        '''单个目标分子内收集token并去重，构建token vocab'''
        # tokens [(funcgroup_idx, local donor anchor idx, global donor anchor idx, ring_or_nonring_type),...] -> anchor idx  
        # 对称化检查 -> cannoical smiles + donor anchor idx  + anchor idx = token -> 去重汇总得到所有的tokens  
        unique_tokens = []; Donors = []
        for token in self.token_vocab: 
            canonical_smiles = self.funcgroup_data['funcgroup_smiles_withring'][token[0]] if token[3] == 1 else self.funcgroup_data['funcgroup_smiles_nonring'][token[0]]
            smi_noncanonical = self.funcgroup_data['funcgroup_smiles_withring_noncanonical'][token[0]] if token[3] == 1 else self.funcgroup_data['funcgroup_smiles_nonring_noncanonical'][token[0]]
            # 所有原子信息：0,1,2,3,4,5 (不连接，单键连接， 单原子稠合，双原子稠合，双键连接，三原子稠合）)
            # 当前给体锚点信息：0,1,2,3,4,5 (不连接，单键连接， 单原子稠合，双原子稠合，双键连接，三原子稠合）)   
            atoms, bonds, curr_donor_anchors, anchor_id = self._Locate_anchor_information_in_funcgroup(token) 

            if canonical_smiles + '_' + anchor_id not in unique_tokens:
                unique_tokens.append(canonical_smiles + '_' + anchor_id)
                Donors.append({'smi':canonical_smiles, 'smi_noncanonical': smi_noncanonical, 'atoms': atoms, 'curr_donor_anchors': curr_donor_anchors, 'anchor_id': anchor_id, 'bonds': bonds})  # 存储token信息

        with open(save_pth, 'wb') as f:
            pickle.dump(Donors, f)
        return 

    def Tokenize_Flow(self, mol: rdkit.Chem.Mol, funcgroup_data: Dict, max_mol_num: int, save_pth: str) -> Dict: 
        '''调用FuncGroup_Tokenize & Build_Token_Vocab 完成单分子内tokenization流程，借助slurm脚本并行化完成多分子tokenization, 该函数也可并发''' 
        self._construct_global_context(mol, funcgroup_data) # 初始化target mol & func group data  
        # 调用_FuncGroup_Tokenize 获取单分子token
        # 可以先看funcgroup数目 & funcgroup_withring数目，过大可以只取部分   
        for fungroup_idx, funcgroup_ntx in enumerate(self.funcgroup_data['funcgroup_withring_ntx']):  
            # 检查环是否包含六个双原子锚点，若是，跳过
            if len([node['anchor'] for idx, node in funcgroup_ntx.nodes(data=True) if node['anchor'] == 3]) == 6:
                continue  # 跳过该官能团 
            self.token_vocab.extend(self._FuncGroup_Tokenize(funcgroup_ntx, fungroup_idx, max_mol_num = max_mol_num))  # 单分子单官能团tokenization
        # 调用_Build_Token_Vocab 后处理，保存单分子的token vocab 
        self._Build_Token_Vocab(save_pth)
        return self.token_vocab # 返回单分子的token vocab，供savepth=None时使用
    

class Token_Trajectory_Generator(FuncGroup_Tokenizer):
    """ 
    Class for generating token trajectories based on target molecule. 
    target mol -> token trajectory (intermediate mol + acceptor anchor site + next token (canonical functional group + anchor site + donor anchor site))
    """
    def __init__(self):
        super(Token_Trajectory_Generator, self).__init__() 
        # with open(f'{donor_pth}', 'rb') as f:
        #     self.donor_tokens  = pickle.load(f) # 加载全局donor token 信息. 
        # with open(f'{acceptor_pth}', 'rb') as f:
        #     self.acceptor_tokens = pickle.load(f) # 加载全局acceptor token 信息.
        self.single_step_trajectories = []  # 存储单步轨迹   
    
    # ==========================
    # 通用、无状态工具函数层（最底层）
    # ==========================
    def _locate_token_id_in_global_vocab(self, token: Tuple) -> str:
        '''基于token信息，定位全局token id'''
        _, _, _, anchor_id, _ = self._Locate_anchor_information_in_funcgroup(token) 
        canonical_smiles = self.funcgroup_data['funcgroup_smiles_withring'][token[0]] if token[3] == 1 else self.funcgroup_data['funcgroup_smiles_nonring'][token[0]]
        token_id = canonical_smiles + '_' + anchor_id    
        return token_id  # 全局token id 
    
    def _calc_cg_node(self, cg_idx: List[Tuple]) -> List:
        cg_nodes = []
        for idx in cg_idx:
            smi = self.funcgroup_data['funcgroup_smiles_withring'][idx[0]] if idx[1] == 1 else self.funcgroup_data['funcgroup_smiles_nonring'][idx[0]]
            cg_nodes.append(smi)
        return cg_nodes 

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
        intermediate_anchor_type = [anchor[2] for anchor in acceptor_anchor]  # 中间体anchor类型 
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

    def _calc_anchor_fp(self, anchor_idx: Tuple, nodes: List) -> str:
        '''基于受体锚点的fp, 便于和给体的给体锚点指纹比对'''
        anchor_fea = [(node['anchor'], node['Z'], node['valence_in_mol'], node['degree_in_mol']) for idx, node in nodes if idx in anchor_idx]
        anchor_fea.sort(reverse=True)
        return '_'.join([f'{fea[0]}*{fea[1]}*{fea[2]}*{fea[3]}' for fea in anchor_fea])  # 基于anchor类型获取原子特征字符串  

    # def _locate_matching_token_id_in_global_vocab(self, token_id: str) -> List:
    #     '''基于token信息，定位给受体位点吻合的全局token id 列表'''
    #     # 稠合锚点：原子类型，分子环境下总价键 & 总连接数，锚点类型
    #     # 连接锚点：锚点类型，分子环境下总价键数未饱和，且适用于锚点类型 
    #     # 目前的代码存在问题 
    #     def _match_anchor(donor_anchor_type: str, donor: Dict) -> bool:
    #         return any([donor_anchor_type == donor[key] for key in ['triple_anchor_type', 'double_anchor_type', 'double_anchor_type_0', 'double_anchor_type_1', 'single_anchor_type'] if donor[key] is not None])
    #     donor_token = self.donor_tokens[token_id] # 当前donor token
    #     donor_anchor_type = donor_token['triple_anchor_type'] if donor_token['triple_anchor_type'] is not None else donor_token['double_anchor_type'] if donor_token['double_anchor_type'] is not None else donor_token['single_anchor_type'] 
    #     return [token_id for token_id, donor in self.donor_tokens.items() if _match_anchor(donor_anchor_type, donor) or donor['unsaturated_single_atom']]  # 返回所有符合的token id 列表

    def _get_3d_coordinates(self, ntx: Dict) -> np.ndarray: 
        def _check_bond(coords, bonds):
            for a1, a2, _ in bonds:
                dist = np.linalg.norm(coords[a1] - coords[a2])
                if dist > 1.9:
                    return False
            return True       
        mol = self._nx_2_mol(ntx) # 转换为非canonical mol 
        Chem.SanitizeMol(mol)
        mol = Chem.AddHs(mol)
        bonds = [(bond.GetBeginAtomIdx(), bond.GetEndAtomIdx(), bond.GetBondType()) for bond in mol.GetBonds()]
        AllChem.EmbedMolecule(mol, randomSeed=0xf00d)
        AllChem.UFFOptimizeMolecule(mol, maxIters=100) 
        conf = mol.GetConformer()
        coords = np.array([list(conf.GetAtomPosition(i)) for i in range(mol.GetNumAtoms())])
        symbols = [atom.GetSymbol() for atom in mol.GetAtoms()]
        if not _check_bond(coords, bonds):
            return [] # 避免不合理结构
        else:
            return np.array([cc for cc, ss in zip(coords, symbols) if ss != 'H'], dtype=np.float32)  # 去除氢原子坐标  
    
    def _get_atom_features(self, ntx: Dict) -> np.ndarray:
        '''基于traj_data获取原子特征, 单键连接'''
        return [max(node['anchor'],0) for idx, node in ntx.nodes(data=True)]  # 基于anchor类型获取原子特征 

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

    def _select_by_id(self, x: List, idx: List[int]) -> List:
        return [x[i] for i in idx] 
    
    # ===============================
    # main函数调用的中间层 
    # ===============================
    def _get_mol_features(self, traj_data: Dict) -> str: 
        atom_features = traj_data['atom_feature']
        return '_'.join([str(anchor_num) for anchor_num in self._static_unsaturated_anchors(atom_features)])  # 基于anchor类型获取分子特征字符串

    def _sample_idx_by_group(self, group_labels: List, max_num: int) -> List[int]: 
        '''基于group labels 分组采样idx，保证每个group 至少有一个样本'''  
        group_to_idxs = {}
        for g, idx in group_labels:
            group_to_idxs.setdefault(g, []).append(idx)
        num_groups = len(group_to_idxs)
        if num_groups == 0:
            return []
        per_group = max(max_num // num_groups, 1)
        sampled = []
        for idxs in group_to_idxs.values():
            sampled.extend(idxs[: per_group])
        return sorted(sampled)


    def _Calc_fp(self, tokens: List) -> List:
        fps = []
        for token in tokens:
            canonical_smiles = self.funcgroup_data['funcgroup_smiles_withring'][token[0]] if token[3] == 1 else self.funcgroup_data['funcgroup_smiles_nonring'][token[0]]
            _, _, _, anchor_id = self._Locate_anchor_information_in_funcgroup(token)
            fps.append(canonical_smiles + '_' + anchor_id)
        return fps 

    def _Calc_cg_node(self, cg_idx: List) -> List:
        return [self._calc_cg_node(_cg_idx) for _cg_idx in cg_idx] 

    def _Calc_cg_node_feature(self, intermediate_ntxs: List, intermediate_clusters: List) -> List: 
        return [self._calc_cg_node_feature(intermediate_ntx, intermediate_cluster) for intermediate_ntx, intermediate_cluster in zip(intermediate_ntxs, intermediate_clusters)]

    def _Calc_cg_edge(self, acceptor_cg_anchors: List, cg_edges: List) -> List:
        n_cgs = max([max(u,v) for u, v, _ in cg_edges]) + 1 if len(cg_edges) > 0 else 1 
        return [self._calc_cg_edge(acceptor_cg_anchor, cg_edges, n_cgs) for acceptor_cg_anchor in acceptor_cg_anchors] 
        
    def _Update_traj(self, traj: Dict, intermediate_idx: int, gen_3d = False) -> Dict:
        if len(traj['next_donor_token_fp']) == 0:
            return []
        traj.update({
                'atoms': [chemical_symbols[data['Z']] for idx, data in traj['atom_ntx'].nodes(data=True)],  # 原子元素列表 
                'bonds': [(u, v, data['bond_type']) for u, v, data in traj['atom_ntx'].edges(data=True)],  # 键列表 
                'atom_feature': self._get_atom_features(traj['atom_ntx']),  # 原子特征列表 
                'atom_full_feature': self._get_full_atom_features(traj['atom_ntx']),  # 原子完整特征列表
            }) 
        traj['mol_feature'] = self._get_mol_features(traj)  # 分子锚点相关类型（单键锚点数， 双键锚点数， 单原子稠合点数， 双原子稠合点数， 三原子稠合点数 未饱和数目） 
        if gen_3d:
            try:
                traj['coordinates'] = self._get_3d_coordinates(traj['atom_ntx'])  # 原子坐标，后处理更佳，速度相对慢
                traj['cg_coordinates'] = self._get_coarsegrained_coordinates(traj), # 粗粒化3d信息 )
            except:
                print('no 3d conformation found!')
            return traj
        else:
            _traj = (intermediate_idx, traj['curr_smiles']) 
            return _traj 
    
    # def _Detect_next_global_token(self, token_data: List) -> Tuple[List, List]:
    #     target_tokens = []; candiate_tokens = []  # [(funcgroup_idx, donor anchor idx, ring or noring),...] 
    #     for _token in token_data: 
    #         # 基于_token信息，定位全局token id 
    #         target_token_id = self._locate_token_id_in_global_vocab(_token) 
    #         target_tokens.append(self.donor_tokens[target_token_id]['idx'])  
    #         candiate_tokens.append([self.donor_tokens[token_id]['idx'] for token_id in self._locate_matching_token_id_in_global_vocab(target_token_id)])  # 所有符合的token id 列表
    #     return target_tokens, candiate_tokens # 当前中间体下的下一个目标token id & 符合锚点类型的token id 列表 
    
    # ==================================================
    #        main function（顶层），调用内部函数
    # ==================================================
    def _Multi_Step_Growth(self, funcgroup_ntx: Dict, funcgroup_smiles: str, fungroup_idx: int, target_mol_idx: int, max_mol_num: int) -> List: 
        # 定义单步轨迹数据： 原子级的数据 & CG级的数据； 原子级的包括：intermediate_ntx; intermediate_cluster
        # cg级别的： intermediate_funcgroup_idx (官能团idx+ 环/非环标记)-> canonical_smiles; intermediate_funcgroup_edges 
        # 锚点相关的： 原子级的acceptor_anchor (local & global idx + anchor type) 对应的cg级别的（cg_idx + 连接类型） 
        # 3d坐标： 原子坐标 & cg坐标  
        # next token：  token指纹 + 给体锚点指纹  
         
        single_step_trajectories = [] # 在分子生长过程中存储单步轨迹
        n_step = 0  # 步数累计，达到官能团总数说明目标分子拼接结束 
        
        # 初始化单步生长过程的变量 
        intermediate_ntxs = [funcgroup_ntx,]  # 初始中间体为起始官能团, 中间体: [intermediate_ntx ...]  
        intermediate_clusters = [[tuple([idx for idx, node in funcgroup_ntx.nodes(data=True)])],]  # 中间体第一个cg的idx 组合
        intermediate_cg_idxs = [[(fungroup_idx, 1),]]  # 初始中间体的(func_idx, 标记为环），后续新增会涉及(func_idx, 0: 标记为非环) 
        # cg的维护 node & edges 
        cg_nodes = [self._calc_cg_node(cg_idx) for cg_idx in intermediate_cg_idxs]  # 初始cg节点信x息 
        cg_features = [self._calc_cg_node_feature(intermediate_ntx, intermediate_cluster) for intermediate_ntx, intermediate_cluster in zip(intermediate_ntxs, intermediate_clusters)] #从原子级的ntx, cluster; 当前分子下cg_idx获取smiles + 特征    
        cg_edges = [[],] # 后续随着cg添加单独维护
      
        
        while n_step < len(self.target_mol.all_func_group_in_mol):
            ############ 受体锚点 & next 给体 信息 
            acceptor_anchors, acceptor_cg_anchors = map(list, zip(*[
                self._Detect_acceptor_anchors(intermediate_ntx, intermediate_cluster, cg=True) 
                for intermediate_ntx, intermediate_cluster in zip(
                    intermediate_ntxs, intermediate_clusters)])) # 所有可能中间体的acceptor anchors
            # 当前分子环境下的token获取 
            next_tokens = [self._Detect_next_token(acceptor_anchor, intermediate_cg_idx) for acceptor_anchor, intermediate_cg_idx in zip(acceptor_anchors, intermediate_cg_idxs)]
            # token的指纹获取  
            next_tokens_fp = [self._Calc_fp(_tokens) for _tokens in next_tokens] 
            # 给受体信息汇总 
            infors = zip(
                intermediate_ntxs, intermediate_clusters, #原子信息 
                acceptor_anchors, acceptor_cg_anchors, #锚点信息
                next_tokens_fp, #token信息
                cg_nodes, cg_edges, cg_features # cg信息
            )
            _single_step_trajectory = [
                {'target_mol_idx': target_mol_idx,
                 'next_donor_token_fp': token_fp, # token 指纹 
                 'anchor_atom_index': [_anchor[0] for _anchor in anchors], 
                 'acceptor_anchor_fp': [self._calc_anchor_fp(_anchor[0], ntx.nodes(data=True)) for _anchor in anchors],  # acceptor anchor fp
                 'anchor_fg_index': [_cg_anchor[0] for _cg_anchor in cg_anchors], # anchor & cg_anchor  idx 
                 'atom_ntx': ntx, # 原子级中间体图 
                 'cg_cluster': cluster, # 中间体cg的原子索引 
                 'curr_smiles': self._ntx_2_smiles(ntx), # 当前中间体smiles, 若相同则视为冗余，后续去除 
                 'cg_node': cg_node, 
                 'cg_node_feature': cg_feature,
                 'cg_edge': cg_edge, # cg信息 
                } for ntx, cluster, anchors, cg_anchors, token_fp, cg_node, cg_edge, cg_feature in infors
            ]
            single_step_trajectories.extend(_single_step_trajectory)  # 记录单步轨迹信息
            ########## 基于给体 & 受体 生成 next 中间体 （原子级，分子级信息）
            results = [
                self._Grow_mol(ntx, cluster, cg_idx, token, accpetor_anchor)
                for ntx, cluster, cg_idx, token, accpetor_anchor in zip(
                    intermediate_ntxs, intermediate_clusters, intermediate_cg_idxs, next_tokens, acceptor_anchors) 
                ]
            intermediate_ntxs, intermediate_clusters, intermediate_cg_idxs = map(list, zip(*results))  # 更新原子级中间体列表 
            # 更新cg节点 & 边 & 特征  
            cg_nodes = [self._Calc_cg_node(cg_idx) for cg_idx in intermediate_cg_idxs]  # 更新cg节点信息  
            cg_features = [self._Calc_cg_node_feature(intermediate_ntx, intermediate_cluster) for intermediate_ntx, intermediate_cluster in zip(intermediate_ntxs, intermediate_clusters)] #从原子级的ntx, cluster; 当前分子下cg_idx获取smiles + 特征
            cg_edges = [self._Calc_cg_edge(acceptor_cg_anchor, cg_edge) for acceptor_cg_anchor, cg_edge in zip(acceptor_cg_anchors, cg_edges)] # 更新cg边信息 
            ########## 去除冗余分子 
            remain_id = self._remove_redundant_id(list(chain.from_iterable(intermediate_ntxs))) 
            (intermediate_ntxs, intermediate_clusters, intermediate_cg_idxs, cg_nodes, cg_edges, cg_features) = map(
                lambda x: self._select_by_id(x, remain_id),
                (
                    list(chain.from_iterable(intermediate_ntxs)),
                    list(chain.from_iterable(intermediate_clusters)),
                    list(chain.from_iterable(intermediate_cg_idxs)),
                    list(chain.from_iterable(cg_nodes)),
                    list(chain.from_iterable(cg_edges)),
                    list(chain.from_iterable(cg_features)),
                ),
            )   
            if self.priority_ring_first and len(intermediate_ntxs) > max_mol_num * 0.2: # 数据量过大，优先考虑环类官能团拼接 
                ring_idx = self._remove_nonring_id(intermediate_cg_idxs)  # 优先考虑环类官能团拼接 
                (intermediate_ntxs, intermediate_clusters, intermediate_cg_idxs, cg_nodes, cg_edges, cg_features) = map(
                    lambda x: self._select_by_id(x, ring_idx),
                    (
                        intermediate_ntxs,
                        intermediate_clusters,
                        intermediate_cg_idxs,
                        cg_nodes,
                        cg_edges,
                        cg_features,
                    ),
                )
            sample_idx = np.arange(0, len(intermediate_ntxs), int(max(1 , len(intermediate_ntxs)/max_mol_num)))  # 限制中间体数量
            (intermediate_ntxs, intermediate_clusters, intermediate_cg_idxs, cg_nodes, cg_edges, cg_features) = map(
                lambda x: self._select_by_id(x, sample_idx),
                (
                    intermediate_ntxs,
                    intermediate_clusters,
                    intermediate_cg_idxs,
                    cg_nodes,
                    cg_edges,
                    cg_features,
                ),
            )
            n_step += 1
        return single_step_trajectories 

    def _Build_Traj_Lib(self, save_pth: str, max_sample_num: int = 20, do_3d_idx = []) -> None:
        '''
        需要额外的删除冗余数据, 随机从不同的smiles中采样20条数据, 后续可能避开已经出现的smiles   
        '''
        samples_id = [(traj['curr_smiles'], idx) for idx, traj in enumerate(self.single_step_trajectories)]
        sampled_idx = self._sample_idx_by_group(samples_id, max_num=max_sample_num) 

        Traj_data = []
        for ii in sampled_idx:
            traj = self._Update_traj(self.single_step_trajectories[ii], ii)
            if len(traj) > 0:
                Traj_data.append(traj)
        with open(save_pth, 'wb') as f:
            pickle.dump(Traj_data, f) # 提取ntx文件后，直接保存

        # 保存 mol_idx.pkl 用于后续 3D 轨迹生成
        mol_idx_pth = os.path.join(os.path.dirname(save_pth), 'mol_idx.pkl')
        with open(mol_idx_pth, 'wb') as f:
            pickle.dump(sampled_idx, f)

        return Traj_data

    def _Build_Traj_Lib_3d(self, save_pth: str, max_sample_num: int = 20, do_3d_idx = []) -> None:
        '''
        需要额外的删除冗余数据, 随机从不同的smiles中采样20条数据, 后续可能避开已经出现的smiles   
        '''
        Traj_data = []
        for idx in do_3d_idx:
            traj = self._Update_traj(self.single_step_trajectories[idx], idx, gen_3d=True) 
            if len(traj) > 0:
                Traj_data.append(traj) 
        with open(save_pth, 'wb') as f:
            pickle.dump(Traj_data, f) # 提取ntx文件后，直接保存 
        return Traj_data

    def Token_Trajectory_Flow(self, mol: rdkit.Chem.Mol, funcgroup_data: Dict, save_pth: str, target_mol_idx: int, max_mol_num: int = 1000, do_3d_idx = []) -> List:  
        '''调用主流程，基于目标分子 & donor token vocab 生成token trajectory -> 当前分子原子级&官能团级ntx图，3D坐标数组，受体原子级ntx，给体token id'''
        self._construct_global_context(mol, funcgroup_data) # 初始化target mol & func group data 
        # 还原分子生长过程，保留每一步的中间体信息 & 下一步 token 信息 
        # 返回1. 目标分子下的token id 2. 化学允许的所有id (除了单原子外，其他原子类型必须匹配，若有双键，需要单原子也有) 
        for fungroup_idx, (funcgroup_ntx, funcgroup_smiles) in enumerate(zip(self.funcgroup_data['funcgroup_withring_ntx'], self.funcgroup_data['funcgroup_smiles_withring'])):
            self.single_step_trajectories.extend(
                self._Multi_Step_Growth(funcgroup_ntx, funcgroup_smiles, fungroup_idx, target_mol_idx, max_mol_num=max_mol_num) 
            )
        self._Build_Traj_Lib(save_pth, do_3d_idx=do_3d_idx) if len(do_3d_idx) == 0 else self._Build_Traj_Lib_3d(save_pth, do_3d_idx=do_3d_idx) 
        return self.single_step_trajectories 



if __name__ == "__main__":
    import signal 
    class TimeoutException(Exception):
        pass
    def _timeout_handler(signum, frame):
        raise TimeoutException

    signal.signal(signal.SIGALRM, _timeout_handler)

    def check_valance(mol: rdkit.Chem.Mol) -> bool:
        '''检查分子价键总和，大于4直接返回False'''
        for atom in mol.GetAtoms():
            valance = sum([bond.GetBondTypeAsDouble() for bond in atom.GetBonds()])
            if valance > 4:
                return False
        return True


    # 官能团分解测试
    # smi = 'O=C/C=C/c1ccc2c(c1)c1cccc3c1n2-c1cc(N(c2ccccc2)c2ccccc2)cc2c1B3c1cc3c(cc1N2c1ccccc1)N(c1ccccc1)c1cc(N(c2ccccc2)c2ccccc2)cc2c1B3c1cccc3c4c(C5CC/C(=C6\\CCC7(CCCC7)C6)C5)cccc4n-2c13'
    
    # mol = Chem.MolFromSmiles(smi) 
    # funcgroup_decomposer = FuncGroup_Decomposer()
    # mol_data = funcgroup_decomposer.decompose(mol)
    # save_pth = '/fs_mol/zhengcheng/fs_users/spectrum_develop/unimol/utils/ntx.pkl'
    # with open(save_pth, 'wb') as fp:
    #     pickle.dump(mol_data, fp)
    # a = 1 

    # 测试tokenizer  
    # smi = 'O=C/C=C/c1ccc2c(c1)c1cccc3c1n2-c1cc(N(c2ccccc2)c2ccccc2)cc2c1B3c1cc3c(cc1N2c1ccccc1)N(c1ccccc1)c1cc(N(c2ccccc2)c2ccccc2)cc2c1B3c1cccc3c4c(C5CC/C(=C6\\CCC7(CCCC7)C6)C5)cccc4n-2c13'
    # mol = Chem.MolFromSmiles(smi) 
    # funcgroup_pth = '/fs_mol/zhengcheng/fs_users/spectrum_develop/unimol/utils/ntx.pkl'
    # with open(funcgroup_pth, 'rb') as fp:
    #     funcgroup_data = pickle.load(fp)
    # save_pth = '/fs_mol/zhengcheng/fs_users/spectrum_develop/unimol/utils/token_vocab.pkl' 
    # tokenizer = FuncGroup_Tokenizer()
    # tokenizer.Tokenize_Flow(mol, funcgroup_data, save_pth)
    # a = 1 


    # 测试donor token 收集 
    smi = 'CC(C)(C)C1=CC2=C3N4C5=C6C(N(C7=C8N9C%10=C7C=CC(C(C)(C)C)=C%10C%11=C9C=CC=C%11)C%12=C8C=C(C(C)(C)C)C=C%12B6C3=C1)=CC=C5[Si]%13(C(C=C(C(C)(C)C)C=C%14)=C%14C%15=C%13C=C(C(C)(C)C)C=C%15)C%16=CC(C(C)(C)C)=CC2=C4%16'
    mol = Chem.MolFromSmiles(smi)  
    funcgroup_decomposer = FuncGroup_Decomposer()
    funcgroup_token_traj = Token_Trajectory_Generator() 
    funcgroup_data = funcgroup_decomposer.decompose(mol)
    funcgroup_token_traj.Token_Trajectory_Flow(mol, funcgroup_data, './', 0, max_mol_num=50)  

    
    # donor_token_pth =  '/fs_mol/zhengcheng/fs_users/spectrum_develop/unimol/utils/donor_vocab.pkl'
    # with open(donor_token_pth, 'rb') as fp:
    #     donor_token_data = pickle.load(fp)  
    
    # acceptor_token_pth = '/fs_mol/zhengcheng/fs_users/spectrum_develop/unimol/utils/acceptor_vocab.pkl'
    # with open(acceptor_token_pth, 'rb') as fp:
    #     acceptor_token_data = pickle.load(fp) 

    # funcgroup_pth = '/fs_mol/zhengcheng/fs_users/spectrum_develop/unimol/utils/ntx.pkl' 
    # with open(funcgroup_pth, 'rb') as fp:
    #     funcgroup_data = pickle.load(fp) 

    # save_pth = '/fs_mol/zhengcheng/fs_users/spectrum_develop/unimol/utils/single_step_trajectory.pkl' 
    # Token_Trajectory_Generator = Token_Trajectory_Generator(donor_token_pth, acceptor_token_pth) 
    # Token_Trajectory_Generator.Token_Trajectory_Flow(mol, funcgroup_data, save_pth, target_mol_idx=0) 
    
    # print('Finished!')

    # 测试acceptor mol + donor func group 轨迹收集  

    # 测试整条轨迹生长 
    #Mol_Grower = Mol_Grower(donor_pth='/fs_mol/zhengcheng/fs_users/spectrum_develop/unimol/utils/donor_vocab.pkl')  
    
    
    
    def Donor_Token_Generation_workflow(f_pth, n_start=0, n_end=-1):
        # with open(f'{f_pth}/smi.pkl','rb') as f:
        #     smis = pickle.load(f) # 获取smiles结构 
        # smis = smis[n_start:n_end] if n_end!=-1 else smis[n_start:]
        smi = 'O=C/C=C/c1ccc2c(c1)c1cccc3c1n2-c1cc(N(c2ccccc2)c2ccccc2)cc2c1B3c1cc3c(cc1N2c1ccccc1)N(c1ccccc1)c1cc(N(c2ccccc2)c2ccccc2)cc2c1B3c1cccc3c4c(C5CC/C(=C6\\CCC7(CCCC7)C6)C5)cccc4n-2c13'
        mol = Chem.MolFromSmiles(smi)
        Chem.SanitizeMol(mol)
        smis = [Chem.MolToSmiles(mol, canonical=True), ]  # 测试单个分子

        funcgroup_decomposer = FuncGroup_Decomposer() 
        funcgroup_token_traj = Token_Trajectory_Generator()  
        for idx, smi in enumerate(smis):
            if idx < 0:
                continue
            #signal.alarm(3000)  # 设置超时时间为300秒 
            # try:
            mol = Chem.MolFromSmiles(smi)
            mol1 = Chem.MolFromSmiles(smi)  # 备份分子，防止后续修改
            #Chem.SanitizeMol(mol1)
            mol1 = Chem.AddHs(mol1)
            AllChem.EmbedMolecule(mol1, randomSeed=0xf00d)
            Chem.MolToMolFile(mol1, f'mol_{idx}.sdf')
            #if not check_valance(mol1):
            #    print(f'Valance Error: {smi}')
            #    continue  
            # !!!! 全局变量存在累积存储， 可采用signal计时，超时任务直接结束 
            
            funcgroup_data = funcgroup_decomposer.decompose(mol)  # 分解分子 
            funcgroup_token_traj.Token_Trajectory_Flow(mol, funcgroup_data, f'{f_pth}/token_traj_{idx}.pkl', idx, max_mol_num=500)  
            #except TimeoutException:
            #    print(f'Timeout Error at idx {idx}, smi: {smi}')
            #    continue
            # except Exception as e:
            #     print(f'Error at idx {idx}, smi: {smi}, error msg: {e}')
            #     continue
            # finally:
            #     signal.alarm(0)  # 取消闹钟 
            
    # tadf测试
    #Donor_Token_Generation_workflow(f_pth = '/fs_mol/zhengcheng/fs_users/spectrum_develop/Chem-MLM/tests', n_start=0, n_end=100) 
    
    # 染料测试 
    #Donor_Token_Generation_workflow(f_pth = '/fs_mol/zhengcheng/fs_projects/electronic_spectrum/smis_data/dye', n_start=0, n_end=100)

    # 激光测试 
    #Donor_Token_Generation_workflow(f_pth = '/fs_mol/zhengcheng/fs_projects/electronic_spectrum/smis_data/laser', n_start=0, n_end=100)

    # opv测试
    #Donor_Token_Generation_workflow(f_pth = '/fs_mol/zhengcheng/fs_projects/electronic_spectrum/smis_data/opv', n_start=0, n_end=100)

    # 预训练数据测试 
    #Donor_Token_Generation_workflow(f_pth = '/fs_mol/zhengcheng/fs_projects/electronic_spectrum/smis_data/pretrain', n_start=0, n_end=5000)
    # mrtadf测试 
    #Donor_Token_Generation_workflow(f_pth = '/fs_mol/zhengcheng/fs_projects/electronic_spectrum/smis_data/mrtadf', n_start=0, n_end=100)

    # 奇异token测试 
#     test_data = {'smi': 'C1=COC=CN1',
#  'smi_noncanonical': 'C1=COC=CN1',
#  'atoms': [(6, 5, 2, 3, 3, 4),
#   (6, 3, 2, 3, 3, 4),
#   (8, 0, 2, 2, 2, 2),
#   (6, 3, 2, 3, 3, 4),
#   (6, 3, 2, 3, 3, 4),
#   (7, 3, 2, 2, 3, 3)],
#  'curr_donor_anchors': (0, 5),
#  'anchor_id': 'allanchor_0*5*3*4*6_1*3*3*4*6_2*0*2*2*8_3*3*3*4*6_4*3*3*4*6_5*3*2*3*7_donor_0*5*3*4*6_1*3*3*4*6',
#  'bonds': [(0, 1, 2), (0, 5, 1), (1, 2, 1), (2, 3, 1), (3, 4, 2), (4, 5, 1)]}

#     # 生成ntx 
#     donor_anchor_idx = test_data['curr_donor_anchors']
#     ntx = nx.Graph()
#     for idx, atom in enumerate(test_data['atoms']):
#         ntx.add_node(idx, Z=atom[0], degree_in_funcgroup=atom[2], valence_in_funcgroup=atom[3], degree_in_mol=atom[4], valence_in_mol=atom[5], anchor=atom[1])
#     for bond in test_data['bonds']:
#         ntx.add_edge(bond[0], bond[1], bond_type=bond[2])
    
#     FuncGroup_Tokenizer_instance = FuncGroup_Tokenizer()
#     sorted_feature, canonical_donor_anchor_idx = FuncGroup_Tokenizer_instance._Move_anchor_forward(ntx, donor_anchor_idx)
#     candidate = FuncGroup_Tokenizer_instance._Move_donor_anchor_forward(canonical_donor_anchor_idx, sorted_feature)    



