import torch
import torch.nn as nn
import torch.nn.functional as F
from quant.uniformquantizer import UniformAffineQuantizer, ActQuantizer, WeightQuantizer

class QuantLinear(nn.Module):
    def __init__(
        self,
        org_module: nn.Linear,
        weight_quant_params: dict = {},
        act_quant_params: dict = {},
        disable_input_quant: bool = False
    ):
        super().__init__()
        self.fwd_kwargs = dict()
        self.fwd_func = F.linear
        self.register_buffer("weight", org_module.weight)

        if org_module.bias is not None:
            self.register_buffer("bias", org_module.bias)
        else:
            self.bias = None
        
        self.in_features = org_module.in_features
        self.out_features = org_module.out_features
        # deactivate the quantized forward by default
        self.use_weight_quant = False
        self.use_act_quant = False
        # initialize weight quantizer
        # self.weight_quantizer = UniformAffineQuantizer(**weight_quant_params, shape = org_module.weight.shape)
        self.weight_quantizer = WeightQuantizer(**weight_quant_params)
        if not disable_input_quant:
            self.act_quantizer = ActQuantizer(**act_quant_params)
        else:
            self.act_quantizer = None
        
        self.disable_input_quant = disable_input_quant
        self.use_temporary_parameter = False
    
    def forward(self, input: torch.Tensor):
        if self.use_temporary_parameter:
            weight = self.temp_weight
            bias = self.temp_bias
        elif self.use_weight_quant:
            weight = self.weight_quantizer(self.weight)
            bias = self.bias
        else:
            weight = self.weight
            bias = self.bias
        
        if self.use_act_quant and not self.disable_input_quant:
            input = self.act_quantizer(input)
        
        out = self.fwd_func(input, weight, bias, **self.fwd_kwargs)
    
        return out
    
    def set_quant_state(self, weight_quant: bool = False, act_quant: bool = False):
        self.use_weight_quant = weight_quant
        self.use_act_quant = act_quant