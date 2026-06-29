import torch
import torch.nn.functional as F
import torch_sparse
from torch import spmm
from torch_scatter import scatter
import torch.nn as nn
from mp_deterministic import MessagePassing
from torch_geometric.utils import remove_self_loops, add_self_loops
from torch_sparse import SparseTensor, fill_diag
from calculation import calculate_homophily

class ONGNNConv(MessagePassing):
    def __init__(self, tm_net, tm_norm, params,het_mode):
        super(ONGNNConv, self).__init__('mean')
        self.params = params
        self.tm_net = tm_net
        self.tm_norm = tm_norm
        self.het_mode = params['het_mode']
        hidden_dim = params['hidden_channel']
        self.temperature_net = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim // 4),
            nn.ReLU(),
            nn.Linear(hidden_dim // 4, 1),
            nn.Softplus()  # 保证温度为正
        )
        self.temp_min = params.get('temp_min', 0.1)
        # 温度的最大值，防止过大导致梯度消失
        self.temp_max = params.get('temp_max', 5.0)
        self.__user_args__ = ['x', 'scaling']  # 必须包含这两个参数
        self.alpha_param = nn.Parameter(torch.tensor(0.0))

    def compute_adaptive_temperature(self, x, m):
        """
        计算自适应温度参数
        Args:
            x: 节点表示 [N, D]
            m: 聚合消息 [N, D]
        Returns:
            temperature: [N, 1] 每个节点的温度
        """
        if self.temperature_net is None:
            return 1.0

        # 拼接节点表示和消息
        combined = torch.cat([x, m], dim=1)

        # 预测温度
        temp = self.temperature_net(combined)

        # 限制温度范围
        temp = torch.clamp(temp, self.temp_min, self.temp_max)

        return temp
    def forward(self, x, edge_index, last_tm_signal,het_mode=None):
        if isinstance(edge_index, SparseTensor):
            edge_index = fill_diag(edge_index, fill_value=0)
            if self.params['add_self_loops']==True:
                edge_index = fill_diag(edge_index, fill_value=1)
        else:
            edge_index, _ = remove_self_loops(edge_index)
            if self.params['add_self_loops']==True:
                edge_index, _ = add_self_loops(edge_index, num_nodes=x.size(0))
        scaling = calculate_homophily(x, edge_index, het_mode=het_mode)

        m = self.propagate(edge_index, x=x, scaling=scaling)

        if isinstance(edge_index, SparseTensor):
            row, col = edge_index.storage.row(), edge_index.storage.col()
        else:
            row, col = edge_index
        num_nodes = x.size(0)
        s_v = scatter(src=scaling, index=row, dim=0, dim_size=num_nodes, reduce='mean')        # 扩展为 [N, 1] 以便拼接
        s_v = s_v.unsqueeze(-1)

        # # 拼成 [N, 2] 的结构特征
        # struct_feat = torch.cat([s_v.unsqueeze(-1), deg.unsqueeze(-1)], dim=-1)
        if self.params['tm']==True:
            if self.params['simple_gating']==True:
                tm_signal_raw = F.sigmoid(self.tm_net(torch.cat((x, m,s_v), dim=1)))
            else:
                #原版softmax
                # tm_signal_raw = F.softmax(self.tm_net(torch.cat((x, m,struct_feat), dim=1)), dim=-1)
                # tm_signal_raw = torch.cumsum(tm_signal_raw, dim=-1)


                #温度版softmax
                temperature = self.compute_adaptive_temperature(x, m)

                # 2. 获取原始logits
                logits = self.tm_net(torch.cat((x, m,s_v), dim=1))

                # 3. 使用自适应温度的softmax
                tm_signal_raw = F.softmax(logits / temperature, dim=-1)

                # 4. 累积求和（cumax操作）
                tm_signal_raw = torch.cumsum(tm_signal_raw, dim=-1)




                if self.params['diff_or']==True:
                    tm_signal_raw = last_tm_signal+(1-last_tm_signal)*tm_signal_raw
                    # s_v 已在 [0,1] 区间（scatter 后做的 sigmoid 或归一化即可）
            tm_signal = tm_signal_raw.repeat_interleave(repeats=int(self.params['hidden_channel']/self.params['chunk_size']), dim=1)
            out = x*tm_signal + m*(1-tm_signal)
        else:
            out = m
            tm_signal_raw = last_tm_signal

        out = self.tm_norm(out)

        return out, tm_signal_raw

    def message(self, x_j, edge_weight, scaling):
        # x_j: 邻居节点j的特征（自动由基类根据edge_index提取）
        # scaling: 从propagate传入的同质性权重，形状为[num_edges, ]
        # 逻辑：用scaling调整邻居消息（可结合edge_weight）
        message = x_j * scaling.view(-1, 1)  # 扩展scaling维度以匹配特征维度
        if edge_weight is not None:
            message = message * edge_weight.view(-1, 1)  # 若有边权重，进一步调整
        return message

    def message_and_aggregate(self, adj_t, x, scaling):
        # 确保稀疏矩阵已经进行 coalescing 操作
        if isinstance(adj_t, SparseTensor):
            # 使用 storage.value() 而不是 values()
            row, col, value = adj_t.coo()

            # 将 scaling 应用到边的值上
            if value is not None:
                new_value = value * scaling
            else:
                new_value = scaling

            # 创建新的 SparseTensor
            adj_t = SparseTensor(
                row=row,
                col=col,
                value=new_value,
                sparse_sizes=adj_t.sparse_sizes()
            )

        # 执行稀疏矩阵与稠密矩阵的乘法
        return torch_sparse.matmul(adj_t, x)  # 使用 matmul 代替 spmm
