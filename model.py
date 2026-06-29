from layer import ONGNNConv
import torch
import torch.nn.functional as F
from torch.nn import Module, ModuleList, Linear, LayerNorm
from het_conv import HetGNNConv,_single_modes, _mix_modes, _all_modes

class GONN(Module):
    def __init__(self, params):  # 新增het_mode参数
        super().__init__()
        self.params = params
        self.het_mode = params['het_mode']  # 保存模式
        assert self.het_mode in _all_modes + [None], "Invalid het_mode"  # 校验模式合法性

        self.linear_trans_in = ModuleList()
        self.linear_trans_out = Linear(params['hidden_channel'], params['out_channel'])
        self.norm_input = ModuleList()
        self.convs = ModuleList()  # 现在存储的是HetGNNConv包装层，而非直接ONGNNConv

        self.tm_norm = ModuleList()
        self.tm_net = ModuleList()

        # 输入特征转换层（保持不变）
        self.linear_trans_in.append(Linear(params['in_channel'], params['hidden_channel']))
        self.norm_input.append(LayerNorm(params['hidden_channel']))
        for i in range(params['num_layers_input'] - 1):
            self.linear_trans_in.append(Linear(params['hidden_channel'], params['hidden_channel']))
            self.norm_input.append(LayerNorm(params['hidden_channel']))

        # 时间信号网络（全局/局部gating，保持不变）
        if params['global_gating']:
            tm_net = Linear(2 * params['hidden_channel']+1, params['chunk_size'])
        else:
            tm_net = None  # 局部gating时每层单独创建
        # 核心修改：创建HetGNNConv包装的卷积层
        for i in range(params['num_layers']):
            self.tm_norm.append(LayerNorm(params['hidden_channel']))
            if params['global_gating']:
                self.tm_net.append(tm_net)  # 全局共享tm_net
            else:
                self.tm_net.append(Linear(2 * params['hidden_channel']+1, params['chunk_size']))  # 局部单独创建
            # 根据模式创建ONGNNConv实例（1个或3个）
            if self.het_mode in [None] + _single_modes:
                # 单一模式：1个ONGNNConv
                ongnn_conv = ONGNNConv(
                    tm_net=self.tm_net[i],
                    tm_norm=self.tm_norm[i],
                    params=params,
                    het_mode=params['het_mode'],
                )
                convs = ongnn_conv
            elif self.het_mode in _mix_modes:
                # 混合模式：3个ONGNNConv（分别对应不同子模式）

                convs = ModuleList([
                    ONGNNConv(
                        tm_net=self.tm_net[i],  # 可共享tm_net，也可单独创建（根据需求）
                        tm_norm=self.tm_norm[i],
                        params=params,
                        het_mode=self.het_mode
                    ) for _ in range(3)
                ])



            # 用HetGNNConv包装ONGNNConv，实现模式控制
            het_conv = HetGNNConv(
                convs=convs,
                in_channels=params['hidden_channel'],
                out_channels=params['hidden_channel'],
                het_mode=params['het_mode'],
                moe_f=params['moe_f'],
                num_experts=params['num_experts'],
                top_k=params['top_k'],
            )
            self.convs.append(het_conv)  # 存储包装后的层

        # 整理参数（确保包含HetGNNConv的参数）
        self.params_conv = list(set(
            list(self.convs.parameters()) + list(self.tm_net.parameters())
        ))
        self.params_others = list(self.linear_trans_in.parameters()) + list(self.linear_trans_out.parameters())

    def forward(self, x, edge_index):
        check_signal = []
        # 输入特征转换（保持不变）
        for i in range(len(self.linear_trans_in)):
            x = F.dropout(x, p=self.params['dropout_rate'], training=self.training)
            x = F.relu(self.linear_trans_in[i](x))
            x = self.norm_input[i](x)

        tm_signal = x.new_zeros(self.params['chunk_size'])  # 初始化时间信号

        # 多层卷积（现在调用的是HetGNNConv包装层）
        for j in range(len(self.convs)):
            if self.params['dropout_rate2'] != 'None':
                x = F.dropout(x, p=self.params['dropout_rate2'], training=self.training)
            else:
                x = F.dropout(x, p=self.params['dropout_rate'], training=self.training)

            # 调用HetGNNConv的forward，传递必要参数（包括tm_signal）
            # 注意：HetGNNConv会将参数转发给内部的ONGNNConv
            x, tm_signal = self.convs[j](
                x,
                edge_index,
                last_tm_signal=tm_signal,  # ONGNNConv需要的时间信号
                het_mode=self.het_mode  # 显式传递模式（可选，HetGNNConv内部已保存）
            )


            check_signal.append({'tm_signal': tm_signal})

        # 输出层（保持不变）
        x = F.dropout(x, p=self.params['dropout_rate'], training=self.training)
        x = self.linear_trans_out(x)

        encode_values = {'x': x, 'check_signal': check_signal}
        return encode_values

