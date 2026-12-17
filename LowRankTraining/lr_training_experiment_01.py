"""
Codes for the first set of low-rank training experiments: training low-rank networks 
with a stage-wise learning curriculum.
    -- we train rank-2 networks to learn a single task
    -- we then give the network additional structure 
    and analyse how it uses that structure to learn the second task
"""

import torch, numpy as np # type: ignore
from torch.utils.data import Subset # type: ignore
from rnn import RNN 
from pathlib import Path
from Tasks import cycling
from Tasks.TaskManager import Task
from train import train_rnn
from TrainingLogger import TrainingLogger
from LowRankTraining.helpers import *
from argparse import ArgumentParser

parser = ArgumentParser()

SCRIPT_DIR = Path(__file__).resolve().parent
parser.add_argument(
      "--config",
      type=Path,
      default=SCRIPT_DIR / "configs" / "experiment_01.json",
  )

parser.add_argument("--r", type=Path, default=Path("lr_experiment_01"))

# make only the read- and output vectors trainable
def freeze(model,):
    for p in model.parameters():
        p.requires_grad = False

    model.rnn.n.requires_grad = True
    model.rnn.w_out.requires_grad = True
    return model

@torch.no_grad()
def expand_rank(model,
                rank,
                *,
                seed=4,
                init='zero',
                std=.01,
                train_existing_read=True
):
    
    """
    expand the rank of a trained network while
    keeping its existing structure fixed

    @params
        model: model
        rank: new rank
        init:
            - 'zero': new structure is initialised at zero
            - 'small': new structure generates small eigenvalues 
            - 'supercritical': ... generates large eigenvalues >1
        std: expexted size of eigenvalues when init='small'
        freeze_existing_n: if True inserts a backward hook that masks
        gradients for existing read-directions -> only added read-
        directions get trained.

    """

    old_rank = model.rnn.rank

    if init not in ['zero', 'small', 'supercritical']:
        raise ValueError('invalid initialization')
    
    new_model = freeze(RNN(dict(model.params, rank=rank)))
    rnn1, rnn2 = model.rnn, new_model.rnn
    rnn2.m[:, :old_rank].copy_(rnn1.m)
    rnn2.n[:old_rank].copy_(rnn1.n)

    # insert hook for old directions
    if not train_existing_read:
        mask = torch.zeros_like(rnn2.n)
        mask[:old_rank, :] = 1
        rnn2.n.register_hook(lambda grad: grad * mask)

    for name in ['w_in', 'w_out', 'w_in_scale', 'w_out_scale']:
        getattr(rnn2, name).copy_(getattr(rnn1, name))
    
    new_model.init_hidden.copy_(model.init_hidden)
    
    # create the new direction
    g = torch.Generator().manual_seed(seed)
    rnn2.m[:, old_rank:].normal_(generator=g)

    """
    Rejection sampling to obtain the outlier:
        1. sample Guassian variable z (make variance suitably large to ensure large outlier)
        2. project z onto the orthogonal complement of the write-subspace
        3. n_j = c_ij m_i + z_orth -> <n_jm_i> = ∑_k c_ij<m_i m_k> 
            -> c_ij if ms are orth
            -> this would be our eigenvalue, but we cannot 
            assume fully (or even nearly) orthogonal write directions after training
            -> so we check the resulting eigenvalue, and reject if its not >1
    """
    
    if init == 'zero':
        rnn2.n[old_rank:].zero_()
    elif init == 'small':
        rnn2.n[old_rank:].normal_(std=std, generator=g)
    else:
        N = rnn2.net_size
        Q = torch.linalg.qr(rnn2.m).Q
        for _ in range(1000):
            coeff = 1.5*torch.randn(rank-old_rank, rank, generator=g)
            z = torch.randn(rank-old_rank, N, generator=g)
            z_orth = z - z @ Q @ Q.T
            rnn2.n[old_rank:].copy_(coeff@rnn2.m.T + z_orth)
            if torch.linalg.eigvals(rnn2.n @ rnn2.m / N).real.min() > 1:
                break
        else:
            raise RuntimeError('Rejection sampling failed to produce valid samples')

    return new_model


def train_stage(model,
                task,
                training_params,
                matched=None,
                log_freq=1,
                log_gradients=False

):
    
    logger = TrainingLogger()
    logger.add_parameters()

    if log_gradients:
        logger.add_gradients()

    logger.log(model=model,
               epoch=-1,
               step=0,
               force=True
               )
    
    losses = train_rnn(model, 
                       task, 
                       training_params, 
                       logger=logger
                       )
    
    #log final epoch if it's not a multiple of log_freq
    epoch = len(losses)
    steps = (len(losses)
            *int(np.ceil(len(task) / training_params['batch_size']))
            )
    
    if steps != logger.steps[-1]:
        logger.log(model=model, epoch=epoch, step=steps, force=True)

    return dict(
        model=model,
        logger=logger,
        losses=losses
    )


def run_experiments(task_params,
                    model_params, 
                    training_params,
                    branches,
                    *,
                    train_existing_read=True,
                    expansion_seed=42,
                    stage1_epochs=1500,
                    stage2_epochs=2000,
                    lr=.3,
                    rank2_checkpoint=None,
                    stage1_tol=1e-3
): 
    stage1 = (rank2_checkpoint if rank2_checkpoint 
              else RNN({**model_params, 'rank': 2})
            )
    cycles = Task.load_task("Cycling", task_params)
    stage1_results = train_stage(stage1, 
                Subset(cycles, [0]),
                {**training_params,
                 'loss_tol': stage1_tol,
                 'n_epochs': stage1_epochs}
                )
    
    if stage1_results["losses"][-1] > stage1_tol:
        raise RuntimeError("Stage 1 did not complete")
 
    experiments = {} 
    for rank, init in zip(branches['rank'], branches['init']):

        stage2 = expand_rank(stage1, 
                             rank=rank, 
                             init=init, 
                             seed=expansion_seed, 
                             train_existing_read=train_existing_read
                             )
        
        stage2_results = train_stage(stage2,
                                cycles,
                                {**training_params,
                                 'n_epochs': stage2_epochs
                                }
                                )

        if stage2_results["losses"][-1] > training_params['loss_tol']:
            continue

        else:
            experiments[f'rank{rank}_{init}'] = stage2_results
            
    return dict(
            stage1 = stage1_results,
            branches=experiments
    )

# save as .pt not .pkl
def save_results(results, path):
    path = Path(path); 
    path.mkdir(parents=True, exist_ok=True)
    runs = [('rank2_checkpoint', results['stage1']), *results['branches'].items()]
    for name, run in runs:
        dir = path/name; dir.mkdir(exist_ok=True)
        run['logger'].save(dir/'logger.pt')
        torch.save(dict(
            params=run['model'].params,
            state_dict=run['model'].state_dict(),
            losses=run['losses']
            ),
            dir/'model.pt' 
            )
        
if __name__ == "__main__":

    args = parser.parse_args()
    if not args.r.is_absolute():
      args.r = SCRIPT_DIR / "results" / args.r
      
    config = load_config(args.config)
    results = run_experiments(config["task"],
                              config["model"],
                              config["training"],
                              config["branches"],
                              train_existing_read=config["train_existing_read"]
                            )
    args.r.mkdir(parents=True, exist_ok=True)
    save_results(results, args.r)
    torch.save(config["task"], args.r/'task.pt')






    

    






