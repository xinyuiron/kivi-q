import torch
from quant.intlinear import QuantLinear
from collections import OrderedDict

def lwc_parameters(model):
    params = []
    for n, m in model.named_parameters():
        if n.find('bound_factor') > -1:
            params.append(m)
    return iter(params)

def get_kivi_parameters(model):
    params = []
    for n, m in model.named_parameters():
        if n.find("bound_factor") > -1:
            params.append(m)
    return iter(params)

def kivi_state_dict(model, destination = None, prefix = '', keep_vars = False):
    if destination is None:
        destination = OrderedDict()
    for name, param in model.named_parameters():
        if  name.find('bound_factor') > -1:
            destination[prefix + name] = param if keep_vars else param.detach()
    return destination

def clear_temp_variable(model):
    for _, module in model.named_modules():
        if isinstance(module, QuantLinear):
            if hasattr(module, "temp_weight"):
                del module.temp_weight
            if hasattr(module, "temp_bias"):
                del module.temp_bias

def quant_temporary(model):
    for _, module in model.named_modules():
        if isinstance(module, QuantLinear):
            module.temp_weight = module.weight
    
    for _, module in model.named_modules():
        if isinstance(module, QuantLinear):
            if hasattr(module, "temp_weight"):
                module.temp_weight = module.weight_quantizer(module.temp_weight)
            else:
                module.temp_weight = module.weight_quantizer(module.weight)
            if not hasattr(module, "temp_bias"):
                module.temp_bias = module.bias
            module.use_temporary_parameter = True

@torch.no_grad()
def quant_inplace(model):
    for _, module in model.named_modules():
        if isinstance(module, QuantLinear):
            module.weight = module.weight_quantizer(module.weight)
            module.use_temporary_parameter = False

def register_scales_and_zeros(model):
    for _, module in model.named_modules():
        if isinstance(module, QuantLinear):
            module.weight_quantizer.register_scales_and_zeros()

def set_quant_state(layer, weight_quant: bool = False, act_quant: bool = False):
    layer.use_weight_quant = weight_quant
    layer.use_act_quant = act_quant
    for m in layer.modules():
        if isinstance(m, QuantLinear):
            m.set_quant_state(weight_quant, act_quant)