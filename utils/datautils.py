from datasets import load_dataset
from transformers import AutoTokenizer, LlamaTokenizer
import torch
import random

def get_wikitext2(nsamples, seed, seqlen, tokenizer):
    print("============================ Get Wikitext2 ============================")
    traindata = load_dataset("wikitext", "wikitext-2-raw-v1", split = "train")
    testdata = load_dataset("wikitext", "wikitext-2-raw-v1", split = "test")

    trainenc = tokenizer("\n\n".join(traindata["text"]), return_tensors = "pt")
    testenc = tokenizer("\n\n".join(testdata["text"]), return_tensors = "pt")
    
    random.seed(seed)

    trainloader = []
    for _ in range(nsamples):
        i = random.randint(0, trainenc.input_ids.shape[1] - seqlen - 1)
        j = i + seqlen
        inp = trainenc.input_ids[:, i : j]
        tar = inp.clone()
        tar[:, : -1] = -100
        trainloader.append((inp, tar))
    
    return trainloader, testenc

def get_ptb(nsamples, seed, seqlen, tokenizer):
    print("============================ Get PTB ============================")
    # file_path = "/home/wxy/datasets/llm/ptb_text_only/penn_treebank/1.1.0/"
    # traindata = load_dataset(file_path, split = "train")
    # valdata = load_dataset(file_path, split = "validation")
    traindata = load_dataset("ptb_text_only", "penn_treebank", split = "train")
    valdata = load_dataset("ptb_text_only", "penn_treebank", split = "validation")

    trainenc = tokenizer("\n\n".join(traindata["sentence"]), return_tensors = "pt")
    testenc = tokenizer("\n\n".join(valdata["sentence"]), return_tensors = "pt")

    random.seed(seed)

    trainloader = []
    for _ in range(nsamples):
        i = random.randint(0, trainenc.input_ids.shape[1] - seqlen - 1)
        j = i + seqlen
        inp = trainenc.input_ids[:, i : j]
        tar = inp.clone()
        tar[:, : -1] = -100
        trainloader.append((inp, tar))

    return trainloader, testenc

def get_c4(nsamples, seed, seqlen, tokenizer):
    print("============================ Get C4 ============================")
    # file_path = "/home/wxy/datasets/llm/c4/en/"
    # traindata = load_dataset(file_path, data_files={'train': 'c4-train.00000-of-01024.json.gz'}, split='train')
    # valdata = load_dataset(file_path, data_files={'validation': 'c4-validation.00000-of-00008.json.gz'}, split='validation')
    traindata = load_dataset('allenai/c4', data_files={'train': 'en/c4-train.00000-of-01024.json.gz'}, split='train')
    valdata = load_dataset('allenai/c4', data_files={'validation': 'en/c4-validation.00000-of-00008.json.gz'}, split='validation')

    random.seed(seed)

    trainloader = []
    for _ in range(nsamples):
        while True:
            i = random.randint(0, len(traindata) - 1)
            trainenc = tokenizer(traindata[i]["text"], return_tensors = "pt")
            if trainenc.input_ids.shape[1] > seqlen:
                break
        i = random.randint(0, trainenc.input_ids.shape[1] - seqlen - 1)
        j = i + seqlen
        inp = trainenc.input_ids[:, i : j]
        tar = inp.clone()
        tar[:, : -1] = -100
        trainloader.append((inp, tar))
    
    random.seed(0)

    valenc = []
    for _ in range(256):
        while True:
            i = random.randint(0, len(valdata) - 1)
            tmp = tokenizer(valdata[i]["text"], return_tensors = "pt")
            if tmp.input_ids.shape[1] > seqlen:
                break
        i = random.randint(0, tmp.input_ids.shape[1] - seqlen - 1)
        j = i + seqlen
        valenc.append(tmp.input_ids[:, i : j])
    valenc = torch.hstack(valenc)

    return trainloader, valenc

def get_ptb_new(nsamples, seed, seqlen, tokenizer):
    print("============================ Get PTB New ============================")
    file_path = "/home/wxy/datasets/llm/ptb_text_only/penn_treebank/1.1.0/"
    traindata = load_dataset(file_path, split = "train")
    testdata = load_dataset(file_path, split = "test")
    # traindata = load_dataset("ptb_text_only", "penn_treebank", split = "train")
    # testdata = load_dataset("ptb_text_only", "penn_treebank", split = "test")

    trainenc = tokenizer(" ".join(traindata["sentence"]), return_tensors = "pt")
    testenc = tokenizer(" ".join(testdata["sentence"]), return_tensors = "pt")

    random.seed(seed)

    trainloader = []
    for _ in range(nsamples):
        i = random.randint(0, trainenc.input_ids.shape[1] - seqlen - 1)
        j = i + seqlen
        inp = trainenc.input_ids[:, i : j]
        tar = inp.clone()
        tar[:, : -1] = -100
        trainloader.append((inp, tar))

    return trainloader, testenc

def get_c4_new(nsamples, seed, seqlen, tokenizer):
    print("============================ Get C4 New ============================")
    file_path = "/home/wxy/datasets/llm/c4/en/"
    traindata = load_dataset(file_path, data_files={'train': 'c4-train.00000-of-01024.json.gz'}, split='train')
    valdata = load_dataset(file_path, data_files={'validation': 'c4-validation.00000-of-00008.json.gz'}, split='validation')
    # traindata = load_dataset('allenai/c4', data_files={'train': 'en/c4-train.00000-of-01024.json.gz'}, split='train')
    # valdata = load_dataset('allenai/c4', data_files={'validation': 'en/c4-validation.00000-of-00008.json.gz'}, split='validation')

    random.seed(seed)

    trainloader = []
    for _ in range(nsamples):
        while True:
            i = random.randint(0, len(traindata) - 1)
            trainenc = tokenizer(traindata[i]["text"], return_tensors = "pt")
            if trainenc.input_ids.shape[1] > seqlen:
                break
        i = random.randint(0, trainenc.input_ids.shape[1] - seqlen - 1)
        j = i + seqlen
        inp = trainenc.input_ids[:, i : j]
        tar = inp.clone()
        tar[:, : -1] = -100
        trainloader.append((inp, tar))

    valenc = tokenizer(" ".join(valdata[:1100]["text"]), return_tensors = "pt")
    valenc = valenc.input_ids[:, : (256 * seqlen)]

    return trainloader, valenc

def get_dataset(dataset_name, nsamples, seed, seqlen, model_name):
    tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast = False, legacy = False)

    # if "llama" in model_name.lower():
    #     # tokenizer = LlamaTokenizer.from_pretrained(model_name, use_fast = False, legacy = True)
    #     tokenizer = LlamaTokenizer.from_pretrained(model_name, use_fast = False, legacy = False)
    #     if tokenizer.bos_token_id != 1 or tokenizer.eos_token_id != 2:
    #         try:
    #             tokenizer.bos_token_id = 1
    #             tokenizer.eos_token_id = 2
    #             print(f"bos/eos tokens updated: bos_boken_id = {tokenizer.bos_token_id}, eos_token_id = {tokenizer.eos_token_id}")
    #         except AttributeError:
    #             print(f"bos/eos tokens unchanged: bos_boken_id = {tokenizer.bos_token_id}, eos_token_id = {tokenizer.eos_token_id}")
    # else:
    #     tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast = False, legacy = False)
    
    if "wikitext2" in dataset_name.lower():
        return get_wikitext2(nsamples, seed, seqlen, tokenizer)
    
    elif "ptb" in dataset_name.lower():
        if "new" in dataset_name.lower():
            return get_ptb_new(nsamples, seed, seqlen, tokenizer)
        else:
            return get_ptb(nsamples, seed, seqlen, tokenizer)

    elif "c4" in dataset_name.lower():
        if "new" in dataset_name.lower():
            return get_c4_new(nsamples, seed, seqlen, tokenizer)
        else:
            return get_c4(nsamples, seed, seqlen, tokenizer)
    
    else:
        raise ValueError(f"Unknown dataset {dataset_name}.")