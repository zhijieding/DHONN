# run_local.py
import os, json, wandb

# 1. 强制离线
os.environ['WANDB_MODE'] = 'offline'

# het_mode 两种取值   heterophily  和 homophily 其他的没用

# 2. 把 YAML 里那组默认参数抄过来（或读 JSON） actor 37.9%  38.9%
# params_default = {
#     "add_self_loops": False,
#     "agent_package": 100,
#     "chunk_size": 64,
#     "diff_or": True,
#     "dropout_rate": 0.0,
#     "dropout_rate2": 0.0,
#     "epochs": 5000,
#     "global_gating": False,
#     "hidden_channel": 256,
#     "index_split": 0,          # 单跑第 0 折，后续可改 1-9
#     "learning_rate": 0.015,
#     "log_freq": 200,
#     "model": "ONGNN",
#     "het_mode":"heterophily",
#     "num_layers": 20,
#     "num_layers_input": 2,
#     "patience": 200,
#     "save_model": False,
#     "seed": 42,
#     "simple_gating": False,
#     "task": "Actor",
#     "tm": True,
#     "gpu_index": 0,
#     "weight_decay": 0.0005,
#     "weight_decay2": 0.01,
#     # runner 内部需要
#     "hash_keys": [],
#     "ignore_keys": ["index_split", "index_runs", "seed"],
#     "wandb_log_code_path": "/mnt",
# }



# params_default = {
#     "add_self_loops": False,
#     "agent_package": 100,
#     "chunk_size": 64,
#     "diff_or": True,
#     "dropout_rate": 0.0,
#
#     "dropout_rate2": 0.0,
#     "epochs": 2000,
#     "global_gating": False,
#     "hidden_channel": 256,
#     "index_split": 0,          # 单跑第 0 折，后续可改 1-9
#     "learning_rate": 0.01,
#     "log_freq": 200,
#     "model": "ONGNN",
#        "het_mode":"heterophily",
#     "num_layers": 8,
#     "num_layers_input": 2,
#     "patience": 200,
#     "save_model": False,
#     "seed": 42,
#     "simple_gating": False,
#     "task": "Actor",
#     "tm": True,
#     "gpu_index": 0,
#     "weight_decay": 5e-04,
#     "weight_decay2": 0.05,
#     # runner 内部需要
#     "hash_keys": [],
#     "ignore_keys": ["index_split", "index_runs", "seed"],
#     "wandb_log_code_path": "/mnt",
# }







#hete-homo_Chameleon_OrderedGNN_8.yaml 74.4% 75.4%
# params_default = {
#     "add_self_loops": False,
#     "agent_package": 100,
#     "chunk_size": 64,
#     "diff_or": True,
#     "dropout_rate": 0.1,
#     "dropout_rate2": 0.2,
#     "epochs": 2000,
#     "global_gating": False,
#     "het_mode":"heterophily",
#     "hidden_channel": 256,
#     "index_split": 0,        # 可手动切 0-9
#     "learning_rate": 0.005,
#     "log_freq": 200,
#     "model": "ONGNN",
#     "num_layers": 20,
#     "num_layers_input": 1,
#     "patience": 200,
#     "save_model": False,
#     "seed": 42,
#     "simple_gating": False,
#     "task": "Chameleon",
#     "tm": True,
#     "weight_decay": 5.0e-04,
#     "weight_decay2": 5.0e-04,
#     # runner 内部需要
#     "gpu_index": 0,
#     "hash_keys": [],
#     "ignore_keys": ["index_split", "index_runs", "seed"],
#     "wandb_log_code_path": "/mnt",
# }

# params_default = {
#     "add_self_loops": False,
#     "agent_package": 100,
#     "chunk_size": 64,
#     "diff_or": True,
#     "dropout_rate": 0.1,
#     "dropout_rate2": 0.1,
#     "epochs": 2000,
#     "global_gating": False,
#     "hidden_channel": 256,
#     "index_split": 0,        # 可手动切 0-9
#     "learning_rate": 0.005,
#     "log_freq": 200,
#     "model": "ONGNN",
#     "het_mode":"heterophily",
#     "num_layers": 8,
#     "num_layers_input": 1,
#     "patience": 200,
#     "save_model": False,
#     "seed": 42,
#     "simple_gating": False,
#     "task": "Chameleon",
#     "tm": True,
#     "weight_decay": 5.0e-04,
#     "weight_decay2": 0,
#     # runner 内部需要
#     "gpu_index": 0,
#     "hash_keys": [],
#     "ignore_keys": ["index_split", "index_runs", "seed"],
#     "wandb_log_code_path": "/mnt",
# }



#hete-homo_CiteSeer_OrderedGNN_8.yaml 75.8%
# params_default = {
#     "add_self_loops": False,
#     "agent_package": 100,
#     "chunk_size": 64,
#     "diff_or": True,
#     "dropout_rate": 0.1,
#     "dropout_rate2": 0.1,
#     "epochs": 2000,
#     "global_gating": False,
#     "hidden_channel": 256,
#     "index_split": 0,        # 可手动切 0-9
#     "learning_rate": 0.001,
#     "log_freq": 200,
#     "model": "ONGNN",
#     "het_mode": "homophily",
#     "num_layers": 3,
#     "num_layers_input": 1,
#     "patience": 200,
#     "save_model": False,
#     "seed": 42,
#     "simple_gating": False,
#     "task": "CiteSeer_geom",
#     "tm": True,
#     "weight_decay": 0.0005,
#     "weight_decay2": 5.0e-04,
#     # runner 内部需要
#     "gpu_index": 0,
#     "hash_keys": [],
#     "ignore_keys": ["index_split", "index_runs", "seed"],
#     "wandb_log_code_path": "/mnt",
# }

# params_default = {
#     "add_self_loops": False,
#     "agent_package": 100,
#     "chunk_size": 64,
#     "diff_or": True,
#     "dropout_rate": 0.4,
#     "dropout_rate2": 0,
#     "epochs": 2000,
#     "global_gating": False,
#     "hidden_channel": 256,
#     "index_split": 0,        # 可手动切 0-9
#     "learning_rate": 0.001,
#     "log_freq": 200,
#     "model": "ONGNN",
#     "het_mode": "original",
#     "num_layers": 8,
#     "num_layers_input": 2,
#     "patience": 200,
#     "save_model": False,
#     "seed": 42,
#     "simple_gating": False,
#     "task": "CiteSeer_geom",
#     "tm": True,
#     "weight_decay": 0.0005,
#     "weight_decay2": 5.0e-08,
#     # runner 内部需要
#     "gpu_index": 0,
#     "hash_keys": [],
#     "ignore_keys": ["index_split", "index_runs", "seed"],
#     "wandb_log_code_path": "/mnt",
# }

# hete-homo_Cornell_OrderedGNN_8.yaml
# params_default = {
#     "add_self_loops": False,
#     "agent_package": 100,
#     "chunk_size": 64,
#     "diff_or": True,
#     "dropout_rate": 0.1,
#     "dropout_rate2": 0.3,
#     "epochs": 2000,
#     "global_gating": False,
#     "hidden_channel": 256,
#     "index_split": 0,        # 可手动切 0-9
#     "learning_rate": 0.01,
#     "log_freq": 200,
#     "model": "ONGNN",
#     "het_mode": "heterophily",
#     "num_layers": 4,
#     "num_layers_input": 1,
#     "patience": 200,
#     "save_model": False,
#     "seed": 42,
#     "simple_gating": False,
#     "task": "Cornell",
#     "tm": True,
#     "weight_decay": 0.05,
#     "weight_decay2": 0.05,
#     # runner 内部需要
#     "gpu_index": 0,
#     "hash_keys": [],
#     "ignore_keys": ["index_split", "index_runs", "seed"],
#     "wandb_log_code_path": "/mnt",
# }


# params_default = {
#     "add_self_loops": False,
#     "agent_package": 100,
#     "chunk_size": 64,
#     "diff_or": True,
#     "dropout_rate": 0.1,
#     "dropout_rate2": 0.1,
#     "epochs": 2000,
#     "global_gating": False,
#     "hidden_channel": 256,
#     "index_split": 0,        # 可手动切 0-9
#     "learning_rate": 0.005,
#     "log_freq": 200,
#     "model": "ONGNN",
#     "het_mode": "original",
#     "num_layers": 8,
#     "num_layers_input": 1,
#     "patience": 200,
#     "save_model": False,
#     "seed": 42,
#     "simple_gating": False,
#     "task": "Cornell",
#     "tm": True,
#     "weight_decay": 0.0005,
#     "weight_decay2": 0.05,
#     # runner 内部需要
#     "gpu_index": 0,
#     "hash_keys": [],
#     "ignore_keys": ["index_split", "index_runs", "seed"],
#     "wandb_log_code_path": "/mnt",
# }

# # hete-homo_PubMed_OrderedGNN_8.yaml   90.8%
# params_default = {
#     "add_self_loops": False,
#     "agent_package": 100,
#     "chunk_size": 64,
#     "diff_or": True,
#     "dropout_rate": 0.4,
#     "dropout_rate2": 0,
#     "epochs": 2000,
#     "global_gating": True,
#     "hidden_channel": 256,
#     "index_split": 0,        # 可手动切 0-9
#     "learning_rate": 0.005,
#     "log_freq": 200,
#     "model": "ONGNN",
#     "het_mode": "original",
#     "num_layers": 8,
#     "num_layers_input": 3,
#     "patience": 200,
#     "save_model": False,
#     "seed": 42,
#     "simple_gating": False,
#     "task": "PubMed_geom",
#     "tm": True,
#     "weight_decay": 0.05,
#     "weight_decay2": 5.0e-06,
#     # runner 内部需要
#     "gpu_index": 0,
#     "hash_keys": [],
#     "ignore_keys": ["index_split", "index_runs", "seed"],
#     "wandb_log_code_path": "/mnt",
# }


# params_default = {
#     "add_self_loops": False,
#     "agent_package": 100,
#     "chunk_size": 64,
#     "diff_or": True,
#     "dropout_rate": 0.4,
#     "dropout_rate2": 0,
#     "epochs": 2000,
#     "global_gating": True,
#     "hidden_channel": 256,
#     "index_split": 0,        # 可手动切 0-9
#     "learning_rate": 0.005,
#     "log_freq": 200,
#     "model": "ONGNN",
#     "het_mode": "original",
#     "num_layers": 6,
#     "num_layers_input": 3,
#     "patience": 200,
#     "save_model": False,
#     "seed": 42,
#     "simple_gating": False,
#     "task": "PubMed_geom",
#     "tm": True,
#     "weight_decay": 0.05,
#     "weight_decay2": 5.0e-06,
#     # runner 内部需要
#     "gpu_index": 0,
#     "hash_keys": [],
#     "ignore_keys": ["index_split", "index_runs", "seed"],
#     "wandb_log_code_path": "/mnt",
# }



# hete-homo_Squirrel_OrderedGNN_8.yaml 原来64.3% 68.9%
# params_default = {
#     "add_self_loops": False,
#     "agent_package": 100,
#     "chunk_size": 64,
#     "diff_or": True,
#     "dropout_rate": 0.1,
#     "dropout_rate2": 0.05,
#     "epochs": 2000,
#     "global_gating": False,
#     "hidden_channel": 256,
#     "index_split": 0,        # 0–9 折交叉验证时在外层循环依次替换
#     "learning_rate": 0.001,
#     "log_freq": 200,
#     "het_mode":"original",
#     "model": "ONGNN",
#     "num_layers": 5,
#     "num_layers_input": 1,
#     "patience": 200,
#     "save_model": False,
#     "seed": 42,
#     "simple_gating": False,
#     "task": "Squirrel",
#     "tm": True,
#     "weight_decay": 5.0e-03,
#     "weight_decay2": 5.0e-03,
#     # runner 内部需要
#     "gpu_index": 0,
#     "hash_keys": [],
#     "ignore_keys": ["index_split", "index_runs", "seed"],
#     "wandb_log_code_path": "/mnt",
# }

# params_default = {
#     "add_self_loops": False,
#     "agent_package": 100,
#     "chunk_size": 64,
#     "diff_or": True,
#     "dropout_rate": 0.3,
#     "dropout_rate2": 0.1,
#     "epochs": 2000,
#     "global_gating": False,
#     "hidden_channel": 256,
#     "index_split": 0,        # 0–9 折交叉验证时在外层循环依次替换
#     "learning_rate": 0.005,
#     "log_freq": 200,
#     "model": "ONGNN",
#     "het_mode": "original",
#     "num_layers": 8,
#     "num_layers_input": 1,
#     "patience": 200,
#     "save_model": False,
#     "seed": 42,
#     "simple_gating": False,
#     "task": "Squirrel",
#     "tm": True,
#     "weight_decay": 5.0e-04,
#     "weight_decay2": 0.0,
#     # runner 内部需要
#     "gpu_index": 0,
#     "hash_keys": [],
#     "ignore_keys": ["index_split", "index_runs", "seed"],
#     "wandb_log_code_path": "/mnt",
# }



# hete-homo_Texas_OrderedGNN_8.yaml 86.2%   91.8%
# params_default = {
#     "add_self_loops": False,
#     "agent_package": 100,
#     "chunk_size": 64,
#     "diff_or": True,
#     "dropout_rate": 0.25,
#     "dropout_rate2": 0.05,
#     "epochs": 2000,
#     "global_gating": True,
#     "hidden_channel": 256,
#     "index_split": 0,        # 0–9 折交叉验证时在外层循环依次替换
#     "learning_rate": 0.008,
#     "log_freq": 200,
#     "model": "ONGNN",
#     "het_mode": "heterophily",
#     "num_layers": 15,
#     "num_layers_input": 1,
#     "patience": 200,
#     "save_model": False,
#     "seed": 42,
#     "simple_gating": False,
#     "task": "Texas",
#     "tm": True,
#     "weight_decay": 0.05,
#     "weight_decay2": 0.05,
#     # runner 内部需要
#     "gpu_index": 0,
#     "hash_keys": [],
#     "ignore_keys": ["index_split", "index_runs", "seed"],
#     "wandb_log_code_path": "/mnt",
# }



# params_default = {
#     "add_self_loops": False,
#     "agent_package": 100,
#     "chunk_size": 64,
#     "diff_or": True,
#     "dropout_rate": 0.3,
#     "dropout_rate2": 0.1,
#     "epochs": 2000,
#     "global_gating": True,
#     "hidden_channel": 256,
#     "index_split": 0,        # 0–9 折交叉验证时在外层循环依次替换
#     "learning_rate": 0.005,
#     "log_freq": 200,
#     "model": "ONGNN",
#     "het_mode": "original",
#     "num_layers": 8,              # 从4增加
#     "num_layers_input": 1,        # 从1增加
#     "patience": 200,
#     "save_model": False,
#     "seed": 42,
#     "simple_gating": False,
#     "task": "Texas",
#     "tm": True,
#     "weight_decay": 5.0e-06,
#     "weight_decay2": 0.05,
#     # runner 内部需要
#     "gpu_index": 0,
#     "hash_keys": [],
#     "ignore_keys": ["index_split", "index_runs", "seed"],
#     "wandb_log_code_path": "/mnt",
# }

# hete-homo_Wisconsin_OrderedGNN_8.yaml   88.0% 84%
params_default = {
    "add_self_loops": False,
    "agent_package": 100,
    "chunk_size": 64,
    "diff_or": True,
    "dropout_rate": 0.12,  # Slight increase to prevent overfitting
    "dropout_rate2": 0.12, # Match dropout_rate to reduce overfitting
    "epochs": 2000,
    "global_gating": False,
    "hidden_channel": 256, # Increased to capture more complex patterns
    "index_split": 0,
    "learning_rate": 0.005, # Slightly lower learning rate for better stability
    "log_freq": 200,
    "model": "ONGNN",
    "het_mode": "heterophily",
    "num_layers": 15,  # Increased to allow more complex representation
    "num_layers_input": 1,
    "patience": 200,
    "save_model": False,
    "seed": 42,
    "simple_gating": False,
    "task": "Wisconsin",
    "tm": True,
    "weight_decay": 0.02,  # Slightly lower weight decay to improve generalization
    "weight_decay2": 0.02,
    "gpu_index": 0,
    "hash_keys": [],
    "ignore_keys": ["index_split", "index_runs", "seed"],
    "wandb_log_code_path": "/mnt",
}

# params_default = {
#     "add_self_loops": False,
#     "agent_package": 100,
#     "chunk_size": 64,
#     "diff_or": True,
#     "dropout_rate": 0.0,
#     "dropout_rate2": 0.2,
#     "epochs": 2000,
#     "global_gating": False,
#     "hidden_channel": 256,
#     "index_split": 0,        # 0–9 折交叉验证时在外层循环依次替换
#     "learning_rate": 0.005,
#     "log_freq": 200,
#     "model": "ONGNN",
#         "het_mode": "original",
#         "num_layers": 8,
#         "num_layers_input": 1,
#     "patience": 200,
#     "save_model": False,
#     "seed": 42,
#     "simple_gating": False,
#     "task": "Wisconsin",
#     "tm": True,
#     "weight_decay": 5.0e-06,
#     "weight_decay2": 0.05,
#     # runner 内部需要
#     "gpu_index": 0,
#     "hash_keys": [],
#     "ignore_keys": ["index_split", "index_runs", "seed"],
#     "wandb_log_code_path": "/mnt",
# }





# hete-homo_Cora_OrderedGNN_8.yaml  88.3% 89.5%
#
# params_default = {
#     "add_self_loops": False,
#     "agent_package": 100,
#     "chunk_size": 64,
#     "diff_or": True,
#     "dropout_rate": 0.3,
#     "dropout_rate2": 0.6,
#     "epochs": 2000,
#     "global_gating": False,
#     "hidden_channel": 256,
#     "index_split": 0,        # 先跑第 0 折，后续换 1-9
#     "learning_rate": 0.01,
#     "log_freq": 200,
#     "model": "ONGNN",
#     "het_mode": "original",
#     "num_layers": 3,
#     "num_layers_input": 1,
#     "patience": 200,
#     "save_model": False,
#     "seed": 42,
#     "simple_gating": False,
#     "task": "Cora_geom",     # 关键：几何版 Cora
#     "tm": True,
#     "weight_decay": 5.0e-03,
#     "weight_decay2": 5.0e-03,
#     # runner 内部需要
#     "gpu_index": 0,
#     "hash_keys": [],
#     "ignore_keys": ["index_split", "index_runs", "seed"],
#     "wandb_log_code_path": "/mnt",
# }





# params_default = {
#     "add_self_loops": False,
#     "agent_package": 100,
#     "chunk_size": 64,
#     "diff_or": True,
#     "dropout_rate": 0.1,
#     "dropout_rate2": 0.2,
#     "epochs": 2000,
#     "global_gating": False,
#     "hidden_channel": 256,
#     "index_split": 0,        # 先跑第 0 折，后续换 1-9
#     "learning_rate": 0.005,
#     "log_freq": 200,
#     "model": "ONGNN",
#         "het_mode": "original",
#     "num_layers": 8,              # 从4增加
#     "num_layers_input": 1,        # 从1增加
#     "patience": 200,
#     "save_model": False,
#     "seed": 42,
#     "simple_gating": False,
#     "task": "Cora_geom",     # 关键：几何版 Cora
#     "tm": True,
#     "weight_decay": 5.0e-06,
#     "weight_decay2": 5.0e-06,
#     # runner 内部需要
#     "gpu_index": 0,
#     "hash_keys": [],
#     "ignore_keys": ["index_split", "index_runs", "seed"],
#     "wandb_log_code_path": "/mnt",
# }







# 3. 构造 wandb 最小配置  entity  输入自己的wandb账号名称 project 自己的项目名称 将数据保留在本地
wandb_config = {
    "entity": os.getenv("WANDB_entity", ""),
    "project": os.getenv("WANDB_project", ""),
}


# 4. 启动！
from run import runner
import numpy as np



# 2. 跑 10 折
z=[]
# for i in range(5,11):
results = []
# params_default['num_layers'] = i
for split in range(10):
    params_default['index_split'] = split
    acc = runner(wandb_config, params_default)   # 直接拿到 float
    results.append(acc)
print(f"{np.mean(results)*100:.2f} ± {np.std(results)*100:.2f}")

    # 3. 汇报
mean_acc = np.mean(results) * 100
std_acc  = np.std(results)  * 100
# z.append(mean_acc)
print(f"10-split summary: {mean_acc:.2f} ± {std_acc:.2f}")

# print(z)