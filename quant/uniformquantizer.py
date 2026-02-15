import torch
import torch.nn as nn
import torch.nn.functional as F
import math

CLIPMIN = 1e-5

def round_ste(x: torch.Tensor):
    """
    Implement Straight-Through Estimator for rounding operation.
    """
    return (x.round() - x).detach() + x

class UniformAffineQuantizer(nn.Module):
    def __init__(
        self,
        n_bits: int = 8,
        symmetric: bool = False,
        per_channel_axes = [],
        metric = "minmax",
        dynamic = False,
        dynamic_method = "per_cluster",
        group_size = None,
        shape = None,
        lwc = False,
        disable_zero_point = False,
    ):
        """
        support cluster quantize
        dynamic_method support per_token and per_cluster
        """
        super().__init__()
        self.symmetric = symmetric
        self.disable_zero_point = disable_zero_point
        assert 2 <= n_bits <= 16, "bitwidth not supported"
        self.n_bits = n_bits
        if self.disable_zero_point:
            self.qmin = - (2 ** (n_bits - 1))
            self.qmax = 2 ** (n_bits - 1) - 1
        else:
            self.qmin = 0
            self.qmax = 2 ** (n_bits) - 1
        self.per_channel_axes = per_channel_axes
        self.metric = metric
        self.cluster_counts = None
        self.cluster_dim = None

        self.scale = None
        self.zero_point = None
        self.round_zero_point = None

        self.cached_xmin = None
        self.cached_xmax = None
        self.dynamic = dynamic
        self.dynamic_method = dynamic_method
        self.deficiency = 0
        self.lwc = lwc
        
        init_value = 4.             # inti value of learnable weight clipping
        if lwc:
            if group_size:
                dim1 = int(shape[0] * math.ceil(shape[1] / group_size))
                self.deficiency = shape[-1] % group_size
                if self.deficiency > 0:
                    self.deficiency = group_size - self.deficiency
                    assert self.symmetric   # support for mlc-llm symmetric quantization
            else:
                dim1 = shape[0]
            self.upbound_factor = nn.Parameter(torch.ones((dim1, 1)) * init_value)
            self.lowbound_factor = nn.Parameter(torch.ones((dim1, 1)) * init_value)
        self.sigmoid = nn.Sigmoid()

        self.enable = True
        self.group_size = group_size

    def change_n_bits(self, n_bits):
        self.n_bits = n_bits
        if self.disable_zero_point:
            self.qmin = - (2 ** (n_bits - 1))
            self.qmax = 2 ** (n_bits - 1) - 1
        else:
            self.qmin = 0
            self.qmax = 2 ** (n_bits) - 1

    # @torch.no_grad()
    def fake_quant(self, x, scale, round_zero_point):
        """
        if torch.isnan(scale).any():
            print("ERROR: scale has NaN!")
            print("scale:", scale)
            raise ValueError("scale contains NaN")

        if torch.isnan(round_zero_point).any():
            print("ERROR: round_zero_point has NaN!")
            print("round_zero_point:", round_zero_point)
            raise ValueError("round_zero_point contains NaN")
        
        if torch.isnan(x).any():
            raise ValueError("WARNING: input x has NaN before quantization")
        """
        if self.deficiency > 0:
            pad_zeros = torch.zeros((x.shape[0], self.deficiency), dtype = x.dtype, device = x.device)
            x = torch.cat((x, pad_zeros), dim = 1)

        if self.group_size:
            assert len(x.shape) == 2, "only support linear layer now"
            dim1, dim2 = x.shape
            x = x.reshape(-1, self.group_size)
        x_int = round_ste(x / scale)
        if torch.isnan(x_int).any() or torch.isinf(x_int).any():
            print("ERROR: x_int has NaN or Inf!")
            print("x_int:", x_int)
            raise ValueError("x_int contains NaN or Inf")
        if round_zero_point is not None:
            x_int = x_int.add(round_zero_point)
        x_int = x_int.clamp(self.qmin, self.qmax)
        x_dequant = x_int
        if round_zero_point is not None:
            x_dequant = x_dequant.sub(round_zero_point)
        if torch.isnan(x_dequant).any():
            print("ERROR: x_dequant has NaN!")
            print("x_dequant:", x_dequant)
            raise ValueError("x_dequant contains NaN")
        x_dequant = x_dequant.mul(scale)
        if self.group_size:
            x_dequant = x_dequant.reshape(dim1, dim2)
        if self.deficiency > 0:
            x_dequant = x_dequant[:,:-self.deficiency]
        return x_dequant
    
    def forward(self, x: torch.Tensor):
        if self.n_bits >= 16 or not self.enable:
            return x
        if self.metric == "fix0to1":
            return x.mul_(2**self.n_bits-1).round_().div_(2**self.n_bits-1)

        if self.dynamic_method == "per_token" or self.dynamic_method == "per_channel":
            self.per_token_dynamic_calibration(x)
        else:
            raise NotImplementedError()   

        x_dequant = self.fake_quant(x, self.scale, self.round_zero_point)
        return x_dequant

    def per_token_dynamic_calibration(self, x):
        if self.group_size:
            if self.deficiency == 0:
                x = x.reshape(-1, self.group_size)
            else:
                pad_zeros = torch.zeros((x.shape[0], self.deficiency),dtype = x.dtype,device = x.device)
                x = torch.cat((x,pad_zeros), dim = 1)
                x = x.reshape(-1, self.group_size)
        reduce_shape = [-1]
        xmin = x.amin(reduce_shape, keepdim = True)
        xmax =  x.amax(reduce_shape, keepdim = True)
        if self.lwc:
            xmax = self.sigmoid(self.upbound_factor) * xmax
            xmin = self.sigmoid(self.lowbound_factor) * xmin
        if self.symmetric:
            abs_max = torch.max(xmax.abs(), xmin.abs())
            scale = abs_max / (2 ** (self.n_bits - 1) - 1)
            self.scale = scale.clamp(min = CLIPMIN, max = 1e4)
            zero_point = (2 ** (self.n_bits - 1) - 1) * torch.ones_like(self.scale)
        else:
            range = xmax - xmin
            scale = range / (2 ** self.n_bits - 1)
            self.scale = scale.clamp(min = CLIPMIN, max = 1e4)
            zero_point = - (xmin) / (self.scale)
        if self.disable_zero_point:
            self.round_zero_point = None
        else:
            # self.round_zero_point = zero_point.clamp(min = -1e4, max = 1e4).round()
            self.round_zero_point = zero_point.clamp(min = -1e4, max = 1e4).round().clamp(min = self.qmin, max = self.qmax)
        
    def register_scales_and_zeros(self):
        self.register_buffer('scales', self.scale)
        self.register_buffer('zeros', self.round_zero_point)
        del self.scale
        del self.round_zero_point

class WeightQuantizer(nn.Module):
    def __init__(
        self,
        n_bits: int = 4,
        group_size: int = 128,
        dimension: str = "per_channel",
        symmetric: bool = False
    ):
        super().__init__()
        self.n_bits = n_bits
        self.group_size = group_size
        self.dimension = dimension
        self.symmetric = symmetric
        
        if self.symmetric:
            self.qmin = - (2 ** (n_bits - 1))
            self.qmax = 2 ** (n_bits - 1) - 1
        else:
            self.qmin = 0
            self.qmax = 2 ** (n_bits) - 1

    def forward(self, x):
        shape = x.shape
        out_features, in_features = shape
        assert self.dimension == "per_channel"
        
        x = x.view(out_features, -1, self.group_size)
        
        xmax = x.amax(dim = -1, keepdim = True)
        xmin = x.amin(dim = -1, keepdim = True)
        if self.symmetric:
            abs_max = torch.max(xmax.abs(), xmin.abs())
            scale = abs_max / (2 ** (self.n_bits - 1) - 1)
            scale = scale.clamp(min = CLIPMIN, max = 1e4)
            zero_point = None
        else:
            scale = (xmax - xmin) / (2 ** self.n_bits - 1)
            scale = scale.clamp(min = CLIPMIN, max = 1e4)
            # zero_point = torch.round(- (xmin) / (scale)).clamp(min = self.qmin, max = self.qmax)
            zero_point = torch.round(- (xmin) / (scale))
        x_int = torch.round(x / scale)
        if zero_point is not None:
            x_int = x_int.add(zero_point)
        x_int = x_int.clamp(self.qmin, self.qmax)
        x_dequant = x_int
        if zero_point is not None:
            x_dequant = x_dequant.sub(zero_point)
        x_dequant = x_dequant.mul(scale).view(shape)
        return x_dequant

class ActQuantizer(nn.Module):
    def __init__(
        self,
        n_bits: int = 8,
        group_size: int = 128,
        dimension: str = "per_channel",
        symmetric: bool = True
    ):
        super().__init__()
        self.n_bits = n_bits
        self.group_size = group_size
        self.dimension = dimension
        self.symmetric = symmetric

        if self.symmetric:
            self.qmin = - (2 ** (n_bits - 1))
            self.qmax = 2 ** (n_bits - 1) - 1
        else:
            self.qmin = 0
            self.qmax = 2 ** (n_bits) - 1
    
    def forward(self, x, n_bits = None, group_size = None):

        n_bits = n_bits if n_bits is not None else self.n_bits
        group_size = group_size if group_size is not None else self.group_size

        if (self.symmetric):
            qmin = - (2 ** (n_bits - 1))
            qmax = 2 ** (n_bits - 1) - 1
        else:
            qmin = 0
            qmax = 2 ** (n_bits) - 1

        shape = x.shape
        if x.dim() == 3:
            bsz, seq_len, hidden_dim = x.shape
            if self.dimension == "per_token":
                num_groups = hidden_dim // group_size
                assert num_groups * group_size == hidden_dim, "head_dim must be divisible by group_size"
                x = x.view(bsz, seq_len, -1, group_size)
                dim = -1

        elif x.dim() == 4:
            bsz, num_heads, seq_len, head_dim = x.shape
            if self.dimension == "per_token":
                num_groups = head_dim // group_size
                assert num_groups * group_size == head_dim, "head_dim must be divisible by group_size"
                x = x.view(bsz, num_heads, seq_len, -1, group_size)
                dim = -1
            elif self.dimension == "per_channel":
                num_groups = seq_len // group_size
                assert num_groups * group_size == seq_len, "seq_len must be divisible by group_size"
                x = x.view(bsz, num_heads, -1, group_size, head_dim)
                dim = -2

        else:
            raise NotImplementedError("only support 3D or 4D input")
        
        xmax = x.amax(dim = dim, keepdim = True)
        xmin = x.amin(dim = dim, keepdim = True)

        if self.symmetric:
            abs_max = torch.max(xmax.abs(), xmin.abs())
            scale = abs_max / (2 ** (n_bits - 1) - 1)
            scale = scale.clamp(min = CLIPMIN, max = 1e4)
            zero_point = None
        else:
            scale = (xmax - xmin) / (2 ** (n_bits - 1))
            scale = scale.clamp(min = CLIPMIN, max = 1e4)
            # zero_point = torch.round(- (xmin) / (scale)).clamp(min = qmin, max = qmax)
            zero_point = torch.round(- (xmin) / (scale))
        x_int = torch.round(x / scale)
        if zero_point is not None:
            x_int = x_int.add(zero_point)
        x_int = x_int.clamp(qmin, qmax)
        x_dequant = x_int
        if zero_point is not None:
            x_dequant = x_dequant.sub(zero_point)
        x_dequant = x_dequant.mul(scale).view(shape)

        return x_dequant