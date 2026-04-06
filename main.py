from model import train
from hyperparameters import params
from pipeline import data
import torch
import torch.nn.functional as F

final_probs, samples, Ydev = train()

#Loss
log_probs = torch.log(final_probs)
print(f"Log probs: {log_probs.shape}")
dev_loss = F.nll_loss(log_probs, Ydev)


print(f"FULL ENSEMBLE DEV LOSS: {dev_loss.item()} \n \n")

print(f"Ensemble Samples: {samples}")