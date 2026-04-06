# collect data and splits for training model

import random
import torch
from hyperparameters import params

_, _, block_size, _, _, _, _, _, _ = params()

words = open('names.txt', 'r').read().splitlines()

#Get list of all letters
chars = sorted(list(set(''.join(words))))
#Create the dictionaries letters to numbers vice versa

stoi = {s:i+1 for i,s in enumerate(chars)}
#identification token
stoi['.'] = 0

def data():

    #Build data splits
    #This is like a sliding window of context name: emma block_size of name in x (emm) --> a (ground truth labels in y)
    def build_dataset(words):
        # build dataset

        X, Y = [], []
        for w in words:

            # print(w)
            context = [0] * block_size
            for ch in w + '.':
                ix = stoi[ch]
                X.append(context)
                Y.append(ix)
                # print(''.join(itos[i] for i in context), '---->', itos[ix])
                context = context[1:] + [ix]

        X = torch.tensor(X)
        Y = torch.tensor(Y)

        return X, Y

    random.shuffle(words)
    n1 = int(len(words)*0.8)
    n2 = int(len(words)*0.9)

    #80% train, 10% dev / test
    Xtr, Ytr = build_dataset(words[:n1])
    Xdev, Ydev = build_dataset(words[n1:n2])
    Xtest, Ytest, = build_dataset(words[n2:])

    return Xtr, Ytr, Xdev, Ydev


Xtr, Ytr, Xdev, Ydev = data()

print(Ydev.shape, Xdev.shape)