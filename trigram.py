#trigram model used in backoff.py

import random 
import torch
import torch.nn.functional as F


words = open('names.txt', 'r').read().splitlines()

#letters
letters = sorted(list(set(''.join(words))))
letters.append('.')

letter_pairs = []

for i in letters:
  for t in letters:
    letter_pairs.extend([i+t])

#pair stoi /itos
pstoi = {s:i for i,s in enumerate(letter_pairs)}
pitos = {i:s for s,i in pstoi.items()}
#regular stoi for y values
stoi = {s:i for i,s in enumerate(letters)}

import random


def build_dataset(words):
  xs, ys = [], []

  for w in words:
    context = '..'
    for chr in w + '.':
      ix1 = pstoi[context]
      ix2 = stoi[chr]
      xs.append(ix1)
      ys.append(ix2)

      #update sliding context window
      context = context[1:] + chr
  return torch.tensor(xs), torch.tensor(ys)


random.seed(42)
random.shuffle(words)
n1 = int(len(words)*0.8)
n2 = int(len(words)*0.9)

Xtr, Ytr = build_dataset(words[n1:])
Xdev, Ydev = build_dataset(words[n1:n2])
Xtest, Ytest = build_dataset(words[:n2])

#Gererate network
g = torch.Generator().manual_seed(2147483647)
W = torch.randn((729,27), generator=g, requires_grad=True)

def train():
  tlss = []
  dlss = []
  for _ in range(50):

    # Forward
    logits = W[Xtr]

    loss = F.cross_entropy(logits, Ytr) + 20*(W**2).mean()

    # Backward
    W.grad = None
    loss.backward()

    # Update
    W.data += -50 * W.grad

    # Dev set
    logits_dev = W[Xdev]
    dev_loss = F.cross_entropy(logits_dev, Ydev)

  tlss.append(loss.item())
  dlss.append(dev_loss.item())
  
  return tlss, dlss

train_loss, dev_loss = train()
print("Training Loss:", train_loss[0])
print("Dev Loss:", dev_loss[0])


def trigram_preds(seq):
    logits = W[seq]

    return logits
