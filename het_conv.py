import torch
from torch.nn import Linear, ModuleList
from layer import ONGNNConv
import torch.nn as nn
import torch.nn.functional as F


_single_modes = ['original', 'heterophily', 'homophily']
_mix_modes = ['mix', 'mixfake']
_all_modes = _single_modes + _mix_modes



class HetGNNConv(torch.nn.Module):
    def __init__(self, convs, in_channels, out_channels, het_mode=None):
        super().__init__()
        '''
        convs: convolutional layers
            - one nn, when `het_mode` in `_single_modes`
            - list of 3 nns, when `het_mode` in `_mixed_modes`
        '''
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.het_mode = het_mode

        # Ensure valid het_mode
        assert self.het_mode in _all_modes + [None]

        # If using single mode, store a single convolution layer
        if self.het_mode in _single_modes + [None]:
            self.gnn_conv = convs
        # If using mixed mode, store a list of 3 convolutional layers
        elif self.het_mode in _mix_modes:
            self.gnn_convs = convs
            self.lin = Linear(self.out_channels * 3, self.out_channels, bias=False)

    def forward(self, x, edge_index, **kwargs):
        out = None
        # Ensure valid het_mode
        assert self.het_mode in _all_modes + [None]

        # Single mode: Use the single convolution layer
        if self.het_mode in [None] + _single_modes:
            # Only pass necessary kwargs to gnn_conv, no 'het_mode' needed
            out = self.gnn_conv(x, edge_index, **kwargs)
            return out
        # Mixed mode: Use 3 convolution layers for different modes
        elif self.het_mode in _mix_modes:
            if self.het_mode == 'mix':
                modes = ['original', 'heterophily', 'homophily']
            elif self.het_mode == 'mixfake':
                modes = ['original', 'original', 'original']
            raw_outs = [conv(x, edge_index, het_mode=m, **{k: v for k, v in kwargs.items() if k != 'het_mode'})
                    for conv, m in zip(self.gnn_convs, modes)]
            outs = []
            tm_signal_parts = []
            for raw_out in raw_outs:
                if isinstance(raw_out, tuple):
                    outs.append(raw_out[0])  # Extract the main output tensor
                    tm_signal_parts.append(raw_out[1])  # Extract the tm_signal part
                else:
                    # Handle unexpected return type if necessary
                    raise RuntimeError(f"Expected ONGNNConv to return a tuple, but got {type(raw_out)}")
            concatenated_out = torch.cat(outs, dim=-1)
            out = self.lin(concatenated_out)

            # out = self.lin(concatenated_out)
            tm_signal_raw = tm_signal_parts[-1]

            # For the mixed mode, return the processed 'out' and the 'tm_signal_raw'
            return out, tm_signal_raw  # Return the tuple as expected by GONN


    def reset_parameters(self):
        """Resets all learnable parameters of the module."""
        self.gnn_conv.reset_parameters()
        if hasattr(self, 'lin'):
            self.lin.reset_parameters()

    def switch_het_mode(self, het_mode):
        """Switches the heterophily mode."""
        self.het_mode = het_mode
        if het_mode in ['mix', 'mixfake'] and not hasattr(self, 'lin'):
            self.lin = Linear(self.out_channels * 3, self.out_channels, bias=False, weight_initializer='glorot')
