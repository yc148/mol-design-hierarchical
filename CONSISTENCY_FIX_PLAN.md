# inverse_design_v2 自洽性审计与修复清单

本文件用于统一 `cg pretraining -> next_token pretraining -> gflownet + 外部光谱模型` 三阶段链路。
结论：当前版本存在多处“会直接阻塞运行”的不一致，优先处理阻塞项后再调参。

## 1. 阻塞级问题（必须先改）

### 1.1 GFlowNet 启动脚本的 task/loss/arch 名称与注册名不一致
- 现状（脚本）
  - `inverse_design_v2/script/run_test_gflownet.sh`
    - `--task gflownet_generation`
    - `--loss subtb_loss_new`
    - `--arch gflownet_model_v2_base`
- 实际注册名（代码）
  - `inverse_design_v2/unimol_generation/tasks/gflownet_generation_stop.py`
    - `@register_task("gflownet_generation_stop")`
  - `inverse_design_v2/unimol_generation/losses/subtb_loss_stop.py`
    - `@register_loss("subtb_loss_stop")`
  - `inverse_design_v2/unimol_generation/models/gflownet_model_v2_stop.py`
    - `@register_model_architecture("gflownet_model_v2_stop", "gflownet_model_v2_stop_base")`
- 必改
  - 脚本参数改为 stop 版本三元组：
    - `--task gflownet_generation_stop`
    - `--loss subtb_loss_stop`
    - `--arch gflownet_model_v2_stop_base`

### 1.2 `tasks/__init__.py` 导入了不存在模块（import 阶段就会崩）
- 现状
  - `inverse_design_v2/unimol_generation/tasks/__init__.py` 导入：
    - `gflownet_generation`
    - `hierarchical_spec_finetune`
    - `unimol_finetune_spec`
- 目录实际仅有
  - `cg_pretraining.py`
  - `generation.py`
  - `gflownet_generation_stop.py`
- 必改（二选一）
  - 方案 A：删掉不存在模块的导入，只保留现有模块。
  - 方案 B：若确实需要旧模块，补齐对应 `.py` 文件并保证可注册。

### 1.3 `losses/__init__.py` 导入了不存在模块
- 现状
  - `inverse_design_v2/unimol_generation/losses/__init__.py` 导入：
    - `subtb_loss`
    - `subtb_loss_new`
    - `reg_loss_spec`
- 目录实际仅有
  - `cg_loss.py`
  - `generation_loss.py`
  - `subtb_loss_stop.py`
- 必改（二选一）
  - 方案 A：删除不存在模块导入。
  - 方案 B：补回缺失 loss 文件并验证注册名不冲突。

## 2. 工作目录与相对路径冲突（高风险）

当前脚本同时依赖两种互相冲突的执行假设：

- 假设 X：在 `inverse_design_v2` 根目录执行
  - 优点：`--user-dir .` 可以找到 `unimol_generation`
  - 缺点：`../data/...`、`../weights/...` 会指向仓库外同级目录，不是 `inverse_design_v2/data`、`inverse_design_v2/weight`

- 假设 Y：在 `inverse_design_v2/script` 目录执行
  - 优点：`../data/...` 会落到 `inverse_design_v2/data`
  - 缺点：`--user-dir .` 将指向 `script`，无法直接加载 `unimol_generation`

### 必须统一一套规则（建议）
推荐固定为“在项目根目录执行”：
1. 所有脚本开头加入根目录定位：
   - 进入脚本所在目录上一级（项目根）后再启动。
2. 所有路径改为相对项目根（例如 `data/...`、`weight/...`、`checkpoints/...`）。
3. `--user-dir .` 保持不变。

如果坚持从 `script/` 执行，则 `--user-dir` 必须改成 `..`，并同步检查所有 `../` 路径是否仍正确。

## 3. 三阶段链路的权重/数据放置约定（建议落地）

为避免继续混用历史目录，建议在 `inverse_design_v2` 内固定以下结构：

- stage1 cg pretraining
  - 数据：`inverse_design_v2/data/cg_v2/`
  - 输出：`inverse_design_v2/checkpoints/cg_pretrain/`

- stage2 next_token pretraining
  - 数据：`inverse_design_v2/data/next_token_v3/mrtadf_frame/`
  - 初始化权重（来自 stage1 或迁移来源）：`inverse_design_v2/checkpoints/init/` 
  - 输出：`inverse_design_v2/checkpoints/next_token/mrtadf_frame/`

- stage3 gflownet
  - 数据：`inverse_design_v2/data/gfn_data/mrtadf_frame/`
  - 初始化权重（来自 stage2）：`inverse_design_v2/checkpoints/next_token/mrtadf_frame/checkpoint_last.pt`
  - 输出：`inverse_design_v2/checkpoints/gfn/mrtadf_frame/`
  - token 库：`inverse_design_v2/data/gflownet_raw_data/mrtadf_frame/ar_data/tokens_standardized.pkl`

- 外部光谱模型（property predictor）
  - 模型：`inverse_design_v2/checkpoints/property_predictor/<exp>/modified.pt`
  - 字典：与其训练时一致的 dict 文件，建议固定在：
    - `inverse_design_v2/data/property_predictor_dict/dict.txt`

## 4. 必需的“函数/模块补齐”清单

这里按你当前重构目标（stop 版本）给出最小可运行要求：

1. `tasks/__init__.py` 与 `losses/__init__.py`
- 最小要求：仅导入真实存在的模块。
- 若要兼容旧脚本命名（非 stop 名称），则需要新增别名模块文件，例如：
  - `tasks/gflownet_generation.py`（内部转发到 stop task 或重新注册旧名）
  - `losses/subtb_loss_new.py`（转发到 stop loss 或保留旧实现）
- 建议：不要再保留“导入不存在文件”的写法。

2. 入口兼容策略（二选一）
- 严格模式：只保留 stop 名称，统一改脚本。
- 兼容模式：在 Python 端补“别名注册”，让旧脚本也能跑。

3. README 最低运行说明
- `inverse_design_v2/README.md` 目前过于简略，建议至少补：
  - 推荐执行目录
  - 三阶段脚本启动顺序
  - 每阶段输入/输出路径约定
  - 外部 property model 所需文件与维度参数来源

## 5. 外部光谱模型集成契约（必须满足）

针对 `run_test_gflownet.sh` 与 `online_inference_stop.py`/`MolInfer.py` 的接口，至少保证：

1. `--property-model-path` 指向可加载 checkpoint。
2. `--property-dict-path` 与该 checkpoint 对应的原子字典一致。
3. `--property-spectrum-min/max/points` 与模型输出维度一致。
4. 若 checkpoint 内不含完整 `interpolate_points` 等元数据，需在脚本显式提供一致值。

## 6. 执行前快速自检（建议）

1. 能否成功 import（不训练）
- 在项目根测试：
  - `python -c "import unimol_generation.tasks, unimol_generation.losses, unimol_generation.models; print('ok')"`

2. 注册名是否可见
- 启动命令前确认 task/loss/arch 与注册名完全一致。

3. 路径存在性
- 数据路径、dict、checkpoint、token pkl、save-dir 全部 `test -e` 通过。

---

如果你确认采用“严格 stop 命名 + 项目根执行”方案，下一步可以直接按本清单提交一个最小修复补丁（仅改脚本与 `__init__.py`，不动模型逻辑）。
