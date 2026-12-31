"""collection of helpful functions for re-use across experimental runs and notebooks"""

import torch, numpy as np
from torch.utils.data import DataLoader
from utils import mse
from pathlib import Path
from copy import deepcopy
import json
from rnn import RNN

def sci(I):
    """computes the Squared Input Contrast, our proxy
    for gain contrasts"""
    return (I[1]**2 - I[0]**2)[:, None] 

def get_basis(model, keep_mean=False):
    """
    Latent basis against which to orthogonalize learned ns
    
    """
    rnn = model.rnn
    I = rnn.w_in_scale * rnn.w_in

    # create basis with or without 1 vector
    basis = torch.cat([
    rnn.m,
    I.T,
    *([rnn.m.new_ones(rnn.net_size, 1)] if not keep_mean else [])
    ], dim=1)

    return basis

def residual(x, basis):
    return x - basis @ np.linalg.lstsq(basis, x, rcond=None)[0]

def norms(n):
    return np.array(list(map(lambda x: np.linalg.norm(x), n)))

@torch.no_grad()
def evaluate(model, task):
    inputs, targets, mask = next(iter(DataLoader(
                                    task, 
                                    batch_size=task.__len__(),
                                    shuffle=False
                                )))
    rates, out = model(inputs)
    """this is super hacky
    TODO: fix -> will require many fixes across many modules
    """
    
    return dict(
          rates=rates,
          out=out,
          loss=mse(out, targets, mask),
        )

@torch.no_grad()
def ablate_learned_direction(model, 
                             task, 
                             *,
                            kind='all',
                            cut_off_rank=2, 
                            keep_mean=False
):
    """
    Ablates the learned extra directions after stage2 training
    """

    model_copy = deepcopy(model)
    rnn = model_copy.rnn
    if kind == 'all':
        # set all other directions to zero
        rnn.n[cut_off_rank:].zero_()
    else:
        # get orthogonal parts of all learned directions
        I = rnn.w_in_scale * rnn.w_in
        basis = get_basis(model, keep_mean=keep_mean)
        basisInv = torch.linalg.pinv(basis)
        orth = rnn.n[cut_off_rank:].T-basis @ (basisInv@rnn.n[cut_off_rank:].T)
        par = rnn.n[cut_off_rank:] - orth.T
        
        # kill orth
        if kind=='orth':
            rnn.n[cut_off_rank:].sub_(orth.T)
            
        # kill par
        if kind=='par':
            rnn.n[cut_off_rank:].sub_(par)
            
        # use the contrast measure -> test
        elif kind=='contrast':
            X = rnn.m[:,:cut_off_rank]*sci(rnn.w_in * rnn.w_in_scale)
            X -= basis @ (basisInv @ X)
            contr = X @ torch.linalg.pinv(X) @ orth
            rnn.n[cut_off_rank:].sub_(contr.T)

        else: raise ValueError(f"{kind} not recognized\n")

    return evaluate(model_copy, task)

def load_config(path):
    with open(path, "r") as f:
        config = json.load(f)
    return config

def load_results(path: Path):
    results = {}

    for path in sorted(path.iterdir()):
        if path.is_dir():
            results[path.name] = load_results(path)
        elif path.suffix == ".pt" and path.name != 'task.pt':
            results[path.stem] = torch.load(path)

    return results


    




    

    
            
