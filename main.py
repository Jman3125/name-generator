import torch
import random
import torch.nn.functional as F

#main model

#this is an embedding vector nlp model soon to be paired with a backoff trigram model to generate names by predicting next word

words = open('names.txt', 'r').read().splitlines()

#Get list of all letters
chars = sorted(list(set(''.join(words))))
#Create the dictionaries letters to numbers vice versa
stoi = {s:i+1 for i,s in enumerate(chars)}
#identification token
stoi['.'] = 0
itos = {i:s for s,i in stoi.items()}


# build dataset
block_size = 3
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


#Hyperparameters 
# neurons in hidden layer
neurons = 60

#number of embedding dimensions
emb_dim = 24

#number of characters sampled for input
block_size = 3

#learning rate
lr = 0.42

#batch size
batch_size = 2080

#training runs 40000
truns = 40000

#multiplicative lr rate decay every quarter
lrd = 0.8



#Build data splits
#This is like a sliding window of context name: emma block_size of name in x (emm) --> a (ground truth labels in y)
def build_dataset(words):
  # build dataset

  X, Y = [], []
  for w in words:

    context = [0] * block_size
    for ch in w + '.':
      ix = stoi[ch]
      X.append(context)
      Y.append(ix)
      context = context[1:] + [ix]

  X = torch.tensor(X)
  Y = torch.tensor(Y)
  return X, Y

random.seed(42)
random.shuffle(words)
n1 = int(len(words)*0.8)
n2 = int(len(words)*0.9)

#80% train, 10% dev / test
Xtr, Ytr = build_dataset(words[:n1])
Xdev, Ydev = build_dataset(words[n1:n2])
Xtest, Ytest, = build_dataset(words[n2:])


#Set the network up

g = torch.Generator().manual_seed(2563821)

def init_nn():
  C = torch.randn((27,emb_dim), generator=g)
  inputs = emb_dim * block_size
  W1 = torch.randn((inputs,neurons), generator=g)
  b1 = torch.randn(neurons, generator=g)
  W2 = torch.randn((neurons, 27), generator=g)
  b2 = torch.randn(27, generator=g)
  parameters = [C, W1, b1, W2, b2]
  for p in parameters:
    p.requires_grad = True

  return inputs, C, W1, b1, W2, b2, parameters


#Train the model

def train():
  #Keep track of loss and steps (for graphing)
  lossi = []
  stepi = []

  #Initialize weights
  inputs, C, W1, b1, W2, b2, parameters = init_nn()


  for i in range(truns):
    #Create mini-batch:
    ix = torch.randint(0,Xtr.shape[0],(batch_size,))

    #Create embeddings
    emb = C[Xtr[ix]]
    h = torch.tanh(emb.view(-1,inputs) @ W1 + b1)
    logits = h @ W2 + b2

    #Loss
    loss = F.cross_entropy(logits, Ytr[ix]) + 5*(W1**2).mean() + 2*(W2**2).mean()
    #Backward pass
    for p in parameters:
      p.grad = None

    loss.backward()

    lrn = lr
    for p in parameters:
      #decay the learning rate by lrd every 1/4 training runs
      quarter = truns // 4
      if i % quarter == 0 and i != 0:
        lrn *= lrd

      
      p.data += -lr * p.grad

    stepi.append(i)
    lossi.append(loss.log10().item())

  #full training test
  emb = C[Xtr]
  h = torch.tanh(emb.view(-1,inputs) @ W1 + b1)
  logits = h @ W2 + b2

  #training loss
  training_loss = F.cross_entropy(logits, Ytr)

  #dev set test
  emb = C[Xdev]
  h = torch.tanh(emb.view(-1,inputs) @ W1 + b1)
  logits = h @ W2 + b2

  #Loss
  dev_loss = F.cross_entropy(logits, Ydev)

  #loss to beat: 2.1701
  return lossi, stepi, training_loss, dev_loss, C, W1, b1, W2, b2


#Get losses and call train function along with weights from trained model for sampling
lossi, stepi, training_loss, dev_loss, C, W1, b1, W2, b2 = train()

print("Loss on the training set: {:.7f}".format(training_loss))
print("Loss on the dev set: {:.7f}".format(dev_loss))


#Sample from the model
for _ in range(20):

    # print(w)
    context = [0] * block_size

    out = []


    while True:
      emb = C[torch.tensor(context)]
      inputs = emb_dim * block_size
      h = torch.tanh(emb.view(1, inputs) @ W1 + b1)
      logits = h @ W2 + b2
      probs = F.softmax(logits, dim=1)
      ix = torch.multinomial(probs, num_samples=1, generator=g).item()
      context = context[1:] + [ix]
      out.append(ix)
      if ix == 0:
        break
    print(''.join(itos[i] for i in out))

