
# bigram model to use in backoff.py

words = open('names.txt', 'r').read().splitlines()

import torch
import random
import torch.nn.functional as F

#Get list of all letters
chars = sorted(list(set(''.join(words))))
#Create the dictionaries letters to numbers vice versa
stoi = {s:i+1 for i,s in enumerate(chars)}
#identification token
stoi['.'] = 0
itos = {i:s for s,i in stoi.items()}


def build_dataset(words):
    xs, ys = [], []
    #Only first word
    for w in words:
        chs = ['.'] + list(w) + ['.']
        for ch1, ch2 in zip(chs, chs[1:]):
            ix1 = stoi[ch1]
            ix2 = stoi[ch2]
            xs.append(ix1)
            ys.append(ix2)
    xs = torch.tensor(xs)
    ys = torch.tensor(ys)

    return xs, ys

random.seed(42)
random.shuffle(words)
n1 = int(len(words)*0.8)
n2 = int(len(words)*0.9)

#80% train, 10% dev / test
Xtr, Ytr = build_dataset(words[:n1])
Xdev, Ydev = build_dataset(words[n1:n2])
Xtest, Ytest, = build_dataset(words[n2:])

#Initialize Network
g = torch.Generator().manual_seed(2147483647)
W = torch.randn((27,27), generator=g, requires_grad=True)

def train():
    #keep track of final losses
    tr_lss = []
    dev_lss = []
    #Train the model
    for _ in range(50):
        #Forward Pass
        logits = W[Xtr]
    
        train_loss = F.cross_entropy(logits, Ytr) + 0.2*(W**2).mean()

        #Backward Pass
        W.grad = None
        train_loss.backward()

        #Update params
        W.data += -50 * W.grad

        #Dev set
        logits_dev = W[Xdev]
        #loss
        dev_loss = F.cross_entropy(logits_dev, Ydev)

    tr_lss.append(train_loss)
    dev_lss.append(dev_loss)

    return tr_lss, dev_lss


t_loss, d_loss = train()

print(f"Training Loss {t_loss[0].item()}")
print(f"Dev set loss: {d_loss[0].item()}")


def bigram_preds(seq):
    logits = W[seq]

    return logits