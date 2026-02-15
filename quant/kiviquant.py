import torch
import math
import torch.nn as nn
import transformers
import argparse
import copy
import gc
import os

from contextlib import nullcontext
from quant.quantutils import set_quant_state, lwc_parameters, quant_temporary, get_kivi_parameters, clear_temp_variable, \
                             quant_inplace, register_scales_and_zeros, kivi_state_dict
from utils.scalerutils import NativeScalerWithGradNormCount
from quant.intlinear import QuantLinear

import pdb

def kiviquant(model, args, logger):

    for param in model.parameters():
        param.requires_grad = False
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    if "llama" in args.model_name_or_path.lower():
        layers = model.model.layers
    elif "mistral" in args.model_name_or_path.lower():
        layers = model.model.layers
    else:
        raise NotImplementedError(f"Model {args.model_name_or_path} not supported.")
    
    for i in range(len(layers)):
        # pdb.set_trace()
        logger.info(f"=== Start quantize layer {i}'s weight ===")
        layer = layers[i].to(device)
        layer.turn_to_quantmode(args.kivi_quant_params)

        for _, module in layer.named_modules():
            if isinstance(module, QuantLinear):
                module.weight = module.weight_quantizer(module.weight)
        
        set_quant_state(layer, weight_quant = False, act_quant = True)
        layers[i] = layer.to("cpu")
        del layer
    
    return model

"""
def kiviquant(model, args, dataloader, logger):
    
    # freeze model parameters
    for param in model.parameters():
        param.requires_grad = False
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_cache = model.config.use_cache
    model.config.use_cache = False
    is_llama = False
    if "llama" in args.model_name_or_path.lower():
        is_llama = True
        layers = model.model.layers
        model.model.embed_tokens = model.model.embed_tokens.to(device)
        model.model.norm = model.model.norm.to(device)
        model.model.rotary_emb = model.model.rotary_emb.to(device)

        layer_name_prefix = "model.layers"
    elif "mistral" in args.model_name_or_path.lower():
        pass
    else:
        raise NotImplementedError(f"Model {args.model_name_or_path} not supported.")

    layers[0] = layers[0].to(device)
    if args.deactive_amp and args.epochs > 0:
        dtype = torch.float
        traincast = nullcontext
    else:
        dtype = torch.float16
        traincast = torch.amp.autocast
    
    inps = torch.zeros(
        (args.calibration_samples, model.config.seqlen, model.config.hidden_size), dtype = dtype, device = device
    )

    cache = {"i": 0}

    class Catcher(nn.Module):
        def __init__(self, module):
            super().__init__()
            self.module = module
            self.is_llama = False
        
        def forward(self, inp, **kwargs):
            inps[cache["i"]] = inp
            cache["i"] += 1
            cache["attention_mask"] = kwargs["attention_mask"]
            if self.is_llama:
                cache["position_ids"] = kwargs["position_ids"]
            raise ValueError
    
    layers[0] = Catcher(layers[0])
    layers[0].is_llama = is_llama

    with torch.no_grad():
        for batch in dataloader:
            if cache["i"] >= args.calibration_samples:
                break
            try:
                model(batch[0].to(device))
            except ValueError:
                pass
    
    layers[0] = layers[0].module
    layers[0] = layers[0].cpu()

    if "llama" in args.model_name_or_path.lower():
        model.model.embed_tokens = model.model.embed_tokens.cpu()
        model.model.norm = model.model.norm.cpu()
    elif "mistral" in args.model_name_or_path.lower():
        pass
    else:
        raise NotImplementedError(f"Model {args.model_name_or_path} not supported.")
    
    torch.cuda.empty_cache()

    quant_inps = inps
    fp_inps = copy.deepcopy(quant_inps)
    fp_inps_2 = copy.deepcopy(quant_inps) if args.aug_loss else None

    attention_mask = cache["attention_mask"]

    if attention_mask is not None:
        attention_mask_batch = attention_mask.repeat(args.calibration_batch_size, 1, 1, 1) if args.deactive_amp else attention_mask.repeat(args.calibration_batch_size, 1, 1, 1).float()
    else:
        logger.info("No attention mask caught from the first layer. Seems that models' attention works without a mask.")
        attention_mask_batch = None
    
    loss_func = torch.nn.MSELoss()
    
    if is_llama:
        position_ids = cache["position_ids"]
    else:
        position_ids = None
    
    if args.w_resume:
        kivi_parameters = torch.load(args.w_resume)
    else:
        kivi_parameters = {}
    
    for i in range(len(layers)):
        # pdb.set_trace()
        logger.info(f"=== Start quantize layer {i} ===")

        layer = layers[i].to(device)

        if args.epochs > 0:
            with torch.no_grad():
                with torch.amp.autocast("cuda"):
                    for j in range(args.calibration_samples):
                        fp_inps[j] = layer(fp_inps[j].unsqueeze(0), attention_mask = attention_mask, position_ids = position_ids)[0]
                        if args.aug_loss:
                            fp_inps_2[j] = layer(quant_inps[j].unsqueeze(0), attention_mask = attention_mask, position_ids = position_ids)[0]

        layer.turn_to_quantmode(args.kivi_quant_params)
        layer = layer.to(device)

        set_quant_state(layer, weight_quant = False, act_quant = False)
        
        if args.w_resume:
            layer.load_state_dict(kivi_parameters[i], strict = False)
        
        # train registered parameters
        if args.epochs > 0:
            with torch.no_grad():
                layer.float()
            
            optimizer = torch.optim.AdamW([{"params": lwc_parameters(layer), "lr": args.lwc_lr}], weight_decay = args.weight_decay)
            
            loss_scaler = NativeScalerWithGradNormCount()
            
            for epochs in range(args.epochs):
                loss_list = []
                norm_list = []
                for j in range(args.calibration_samples // args.calibration_batch_size):
                    index = j * args.calibration_batch_size
                    with torch.amp.autocast("cuda"):
                        quant_temporary(layer)
                        quant_out = layer(quant_inps[index : (index + args.calibration_batch_size), ], attention_mask = attention_mask_batch, position_ids = position_ids)[0]
                        loss = loss_func(fp_inps[index : (index + args.calibration_batch_size), ], quant_out)
                        if args.aug_loss:
                            loss += loss_func(fp_inps_2[index : (index + args.calibration_batch_size), ], quant_out)

                    if not math.isfinite(loss.item()):
                        logger.info(f"Loss is NAN, stopping training!")
                    loss_list.append(loss.detach().cpu())
                    optimizer.zero_grad()
                    norm = loss_scaler(loss, optimizer, parameters = get_kivi_parameters(layer)).cpu()
                    norm_list.append(norm.data)
                
                loss_mean = torch.stack(loss_list).mean()
                norm_mean = torch.stack(norm_list).mean()
                logger.info(f"layer:{i}; iter: {epochs}; loss: {loss_mean}; norm: {norm_mean}; max memory allocated: {torch.cuda.max_memory_allocated() / (1024**2)} MB.")
            clear_temp_variable(layer)
            del optimizer
        
        layer.half()
        quant_inplace(layer)
        if args.epochs > 0:
            with torch.no_grad():
                with torch.amp.autocast("cuda"):
                    for j in range(args.calibration_samples):
                        quant_inps[j] = layer(quant_inps[j].unsqueeze(0), attention_mask = attention_mask, position_ids = position_ids)[0]
            register_scales_and_zeros(layer)
            set_quant_state(layer, weight_quant = False, act_quant = False)
            layers[i] = layer.to("cpu")
            kivi_parameters[i] = kivi_state_dict(layer)
            torch.save(kivi_parameters, os.path.join(args.saved_dir, "kivi_parameters.pth"))
        else:
            register_scales_and_zeros(layer)
            set_quant_state(layer, weight_quant = False, act_quant = True)
            layers[i] = layer.to("cpu")
        del layer
        torch.cuda.empty_cache()
    
    del inps
    del quant_inps
    del fp_inps
    del fp_inps_2
    torch.cuda.empty_cache()
    gc.collect()
    model.config.use_cache = use_cache
    return model
"""