import torch
import torch.nn.functional as F
# from torch_geometric.utils import to_edge_index
import torch_sparse
from torch_sparse import SparseTensor  # 导入 SparseTensor 类


# def calculate_homophily(x1, x2, het_mode = None):
#     assert x1.shape == x2.shape

#     if het_mode is None or het_mode=='original':
#         out = torch.ones(x1.shape[:-1]).to(device = x1.device)
#     elif het_mode == 'homophily':
#         out = F.cosine_similarity(x1, x2, dim=-1)
#     elif het_mode == 'heterophily':
#         out = 1.0 - F.cosine_similarity(x1, x2, dim=-1)
#     else:
#         raise NameError(f'The het_mode {het_mode} value incorrectly')
#     print('ss calculated!')
#     return out

def ptr2index(ptr: torch.Tensor) -> torch.Tensor:
    """
    Converts a pointer tensor (e.g., crow_indices in CSR) to the corresponding index tensor.

    Args:
        ptr (torch.Tensor): Pointer tensor that points to the start of each row/column in a CSR/CSC matrix.

    Returns:
        torch.Tensor: The index tensor that maps to the corresponding elements in the sparse matrix.
    """
    # 生成每行的元素数量
    num_elements = ptr[1:] - ptr[:-1]

    # 构建索引数组
    idx = torch.cat([torch.full((n,), i, dtype=torch.long) for i, n in enumerate(num_elements)], dim=0)

    return idx
def to_edge_index(adj) :
    r"""Converts a :class:`torch.sparse.Tensor` or a
    :class:`torch_sparse.SparseTensor` to edge indices and edge attributes.

    Args:
        adj (torch.sparse.Tensor or SparseTensor): The adjacency matrix.

    :rtype: (:class:`torch.Tensor`, :class:`torch.Tensor`)

    Example:
        >>> edge_index = torch.tensor([[0, 1, 1, 2, 2, 3],
        ...                            [1, 0, 2, 1, 3, 2]])
        >>> adj = to_torch_coo_tensor(edge_index)
        >>> to_edge_index(adj)
        (tensor([[0, 1, 1, 2, 2, 3],
                [1, 0, 2, 1, 3, 2]]),
        tensor([1., 1., 1., 1., 1., 1.]))
    """
    if isinstance(adj, SparseTensor):
        row, col, value = adj.coo()
        if value is None:
            value = torch.ones(row.size(0), device=row.device)
        return torch.stack([row, col], dim=0).long(), value

    if adj.layout == torch.sparse_coo:
        adj = adj._coalesced_(True)
        return adj.indices().detach().long(), adj.values()

    if adj.layout == torch.sparse_csr:
        row = ptr2index(adj.crow_indices().detach())
        col = adj.col_indices().detach()
        return torch.stack([row, col], dim=0).long(), adj.values()

    if adj.layout == torch.sparse_csc:
        col = ptr2index(adj.ccol_indices().detach())
        row = adj.row_indices().detach()
        return torch.stack([row, col], dim=0).long(), adj.values()

    raise ValueError(f"Unexpected sparse tensor layout (got '{adj.layout}')")
def calculate_homophily(x, edge_index, het_mode=None):
    # if edge_index.layout == torch.sparse_csr:
    #     idx1, idx2 = edge_index.to_sparse().indices()
    if isinstance(edge_index, SparseTensor) or edge_index.layout == torch.sparse_csr:
        edge_index = to_edge_index(edge_index)[0]
    x1, x2 = x[edge_index[0]], x[edge_index[1]]
    if het_mode is None or het_mode == 'original':
        out = torch.ones(x1.shape[:-1]).to(device=x1.device)
    elif het_mode == 'homophily':
        out = F.cosine_similarity(x1, x2, dim=-1)
    elif het_mode == 'heterophily':
        out = 1.0 - F.cosine_similarity(x1, x2, dim=-1)
    else:
        raise NameError(f'The het_mode {het_mode} value incorrectly')
    # print('ss calculated!')
    return out


def MAD(edge_index, hx):
    # d_src, d_dst = degree[edge_index[:,0]], degree[edge_index[:, 1]]
    h_src, h_dst = hx[edge_index[:, 0]], hx[edge_index[:, 1]]
    mad = torch.mean(F.cosine_similarity(h_src, h_dst, dim=-1))
    return mad


def dirichilet_energy(edge_index, hx, degree):
    d_src, d_dst = degree[edge_index[:, 0]], degree[edge_index[:, 1]]
    h_src, h_dst = hx[edge_index[:, 0]], hx[edge_index[:, 1]]
    tmp = torch.norm(h_src / (d_src + 1) ** 0.5 - h_dst / (d_dst + 1) ** 0.5, dim=-1)
    energy = torch.norm(tmp)
    return energy