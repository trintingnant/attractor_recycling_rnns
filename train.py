import torch, torch.nn as nn, numpy as np # type: ignore
from typing import List 
from torch.utils.data import DataLoader
from rnn import RNN
from utils import mse, zero_loss
import time
from tqdm.auto import tqdm
from TrainingLogger import TrainingLogger


def train_rnn(
	model: RNN,
	task,
	training_params,
	init_hidden: None | torch.Tensor=None,
	verbose=True,
	retain_graph=False,
	logger: None | TrainingLogger=None
) -> List:

	dataloader = DataLoader(
		task,
		batch_size=training_params["batch_size"],
		shuffle=training_params["shuffle_dataset"]
	)

	n_epochs = training_params["n_epochs"]

	try:
		loss_func = training_params.get("loss_func")
		if loss_func == "mse":
			loss_func = mse
	except:
		loss_func = zero_loss

	if training_params["optimizer"] == "adam":
		optimizer = torch.optim.Adam(
			model.parameters(),
			lr=training_params["lr"]
		)

	start_time = time.time()
	loss_prev = np.infty
	model.train()
	losses = []
	reg_losses = []
	global_step = 0

	with tqdm(range(n_epochs), unit="epochs") as progress:
		for epoch in progress:

			loss_epoch = .0
			num_len = 0

			if loss_prev <= training_params["loss_tol"]:
				break

			for x, y, m in dataloader:
			
				rates, y_pred = model(x, init_hidden)
				optimizer.zero_grad()

				loss = loss_func(y_pred, y, m)
				loss.backward(retain_graph=retain_graph)

				# log gradients here, before they are flushed after .step()
				if logger is not None:

					logger.log_gradients(
						model=model,
						epoch=epoch,
						step=global_step,
						loss=loss,
						rates=rates,
						y_pred=y_pred,
						x=x,
						y=y,
						mask=m,
						optimizer=optimizer
					)

				optimizer.step()
				global_step += 1
				num_len += 1
				loss_epoch += loss.item()

			loss_epoch /= num_len
			loss_prev = loss_epoch

			# log params here
			if logger is not None:

					logger.log(
						model=model,
						epoch=epoch,
						step=global_step,
						loss=loss,
						rates=rates,
						y_pred=y_pred,
						x=x,
						y=y,
						mask=m,
						optimizer=optimizer
					)

			losses.append(loss_epoch)

		
			if verbose:
				progress.set_postfix(task_loss=f"{loss_epoch:.6g}", refresh=False)

	print(
		f"\nDone: training took "
		f"{time.time()-start_time:.1f} sec."
	)

	model.eval()
	return losses












