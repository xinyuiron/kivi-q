import os
import torch
import argparse
from transformers import LlamaForCausalLM, MistralForCausalLM, AutoTokenizer, AutoConfig
from pathlib import Path

from utils.argutils import setup_parser
from utils.datautils import get_dataset
from utils.loggerutils import create_logger
from quant.kiviquant import kiviquant
from evaluation.pred_longbench import longbenchpred
from evaluation.eval_longbench import longbencheval

import pdb

def main(args):
    model_name_or_path = args.model_name_or_path
    model_name = model_name_or_path.split("/")[-1]

    if args.log_dir:
        args.log_dir = os.path.join(args.log_dir, model_name)
        Path(args.log_dir).mkdir(parents = True, exist_ok = True)

    log_dir = Path(args.log_dir)
    logger = create_logger(log_dir, name = "kivi-q")
    logger.info(args)

    # 1. load tokenizer
    tokenizer = AutoTokenizer.from_pretrained(model_name_or_path, use_fast = False, trust_remote_code = True)

    # 2. load config and modify it
    config = AutoConfig.from_pretrained(model_name_or_path)
    config._attn_implementation = "eager"
    config.seqlen = 2048
    config.kv_residual_length = 64

    # pdb.set_trace()
    
    # 3. load model
    if "llama" in model_name_or_path.lower():
        from models.llama_kivi import LlamaForCausalLM_KIVIQ
        model = LlamaForCausalLM_KIVIQ.from_pretrained(
            pretrained_model_name_or_path = model_name_or_path,
            config = config,
            low_cpu_mem_usage = True,
            torch_dtype = torch.float16,
            device_map = "cpu",
        )
    elif "mistral" in model_name_or_path.lower():
        from models.mistral_kivi import MistralForCausalLM_KIVIQ
        model = MistralForCausalLM_KIVIQ.from_pretrained(
            pretrained_model_name_or_path = model_name_or_path,
            config = config,
            low_cpu_mem_usage = True,
            torch_dtype = torch.float16,
            device_map = "cpu",
        )
    else:
        raise NotImplementedError(f"Model {model_name_or_path} not supported.")

    args.kivi_quant_params = {
        "weight_quant_params": {
            "n_bits": args.wbits,
            "group_size": args.w_group_size,
            "dimension": "per_channel",
            "symmetric": False,
        },
        # "weight_quant_params": {
        #     "n_bits": args.wbits,
        #     "per_channel_axes": [0],
        #     "symmetric": False,
        #     "dynamic_method": "per_channel",
        #     "group_size": args.w_group_size,
        #     "lwc": args.lwc,
        #     "disable_zero_point": False
        # },
        "act_quant_params": {
            "n_bits": args.abits,
            "group_size": args.a_group_size,
            "dimension": "per_token"
        },
        "q_quant_params": {
            "n_bits": 9,
            "group_size": 128,       # 128 for others except llama-3.2-1b
            "dimension": "per_token"
        },
        "k_quant_params": {
            "n_bits": 9,
            "group_size": 128,       # 128 for others except llama-3.2-1b
            "dimension": "per_channel",
            "symmetric": False,
        },
        "v_quant_params": {
            "n_bits": 9,
            "group_size": 128,       # 128 for others except llama-3.2-1b
            "dimension": "per_token",
            "symmetric": False,
        },
        "attnw_quant_params": {
            "n_bits": 9,
            "group_size": 128,       # 128 for others except llama-3.2-1b
            "dimension": "per_token"
        }
    }
    
    kiviquant(model, args, logger)

    pred_out_path = longbenchpred(
        model = model,
        tokenizer = tokenizer,
        args = args
    )

    longbencheval(
        path = pred_out_path,
        args = args,
        logger = logger
    )
    

if __name__ == "__main__":
    parser = argparse.ArgumentParser("Arguments Parser", parents = [setup_parser()])
    args = parser.parse_args()
    main(args)