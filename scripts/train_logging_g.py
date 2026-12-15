import os
import sys


from rnn import RNN, save_rnn, load_rnn
from train import TrainingLogger, train_rnn
from default_params import default_params
from Tasks import cycling
from Tasks.TaskManager import Task
import os
from argparse import ArgumentParser
from tqdm.auto import tqdm

parser = ArgumentParser()
parser.add_argument("--d", type=str, help="rel_path of directory in which to store results")
parser.add_argument("--g",
                    type=float,
                    nargs="+",
                    help="list of input weight scale")
args = parser.parse_args()

(_, 
model_params,
task_params,
training_params
) = load_rnn("saved_models/g_run/run_0")

num_models = 5
cycles = Task.load_task("Cycling", task_params) # set up task

model_params["spectral_radius"] = 0.9
model_params["recurrent_size"] = 256
training_params["lr"] = .0001
training_params["n_epochs"] = 10000

os.makedirs(args.d, exist_ok=True)

if __name__ == "__main__":

    for g in tqdm(args.g, unit="g"):
        model_params["spectral_radius"] = g

        for idx in tqdm(range(num_models), unit="model"): 
             
            model = RNN(model_params)
            logger = TrainingLogger()
            logger.add_gradients()
            logger.add_parameters()

            losses = train_rnn(model, 
                            cycles, 
                            training_params,
                            logger=logger
                            )
            
            model_path = os.path.join(args.d, f"g={g}_idx={idx}")
            save_rnn(model_path,
                    model,
                    model_params,
                    task_params,
                    training_params
                    )
            logger.save(model_path)

