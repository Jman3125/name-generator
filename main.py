from model import train
from hyperparameters import params
from pipeline import data
import torch
import torch.nn.functional as F

models_params = train()

_, _, _, _, _, _, _, inputs, models = params()


#get data to test all models ensemble predictions
Xtr, Ytr, Xdev, Ydev = data()


# #This function will return 
def models_logits():
    #populate this with each models predictions
    logits_dev = []
    for m in range(models):
        # C, W1, b1, W2, b2
        model_weights = [models_params[m][0], models_params[m][1], models_params[m][2], models_params[m][3], models_params[m][4]]

        C, W1, b1, W2, b2 = model_weights

        #dev set test
        emb = C[Xdev]
        h = torch.tanh(emb.view(-1,inputs) @ W1 + b1)
        logits = h @ W2 + b2
        logits_dev.append(logits)

    return logits_dev

#get all x number of models predictions
logits = models_logits()


#now take the logits of all models, and take the average for each value
logits_sum = 0

for m in range(models):
    logits_sum += F.softmax(logits[m], dim=1)

final_logits = logits_sum / models

#Loss
log_probs = torch.log(final_logits)
dev_loss = F.nll_loss(log_probs, Ydev)


print(f"DEV LOSS: {dev_loss.item()}")

models_logits()