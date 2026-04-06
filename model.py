import torch
import torch.nn.functional as F
from hyperparameters import params
from pipeline import data 

#main model

neurons, emb_dim, block_size, lr, batch_size, truns, lrd, inputs, models = params()


words = open('names.txt', 'r').read().splitlines()

#Get list of all letters
chars = sorted(list(set(''.join(words))))
#Create the dictionaries letters to numbers vice versa

stoi = {s:i+1 for i,s in enumerate(chars)}
#identification token
stoi['.'] = 0

itos =  {i:s for s,i in stoi.items()}

#this is an embedding vector nlp model that is broken into many smaller neural nets to increase training speed
#outputs of all neural nets are combined to get next letter probability in sequence of size block_size

#Set the network up

#indicate which models information we are returning
#there will be 3 models with different generators
def init_nn(g):
  C = torch.randn((27,emb_dim), generator=g)
  W1 = torch.randn((inputs,neurons), generator=g)
  b1 = torch.randn(neurons, generator=g)
  W2 = torch.randn((neurons, 27), generator=g)
  b2 = torch.randn(27, generator=g)
  parameters = [C, W1, b1, W2, b2]
  for p in parameters:
    p.requires_grad = True

  return parameters


#this array will dynamically hold the weights of each model after their training.
models_params = [[0]*5]*models
# if 3 models, then 5 outputs per model for x number of models held in this array

#Train the model

def train():

  #Train models # of models each with different parameters. Save their parame
  for m in range(models):
    #Get random data splits
    Xtr, Ytr, Xdev, Ydev = data()


    #Initialize weights

    parameters = init_nn(torch.Generator())

    C, W1, b1, W2, b2 = parameters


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

        #step
        p.data += -lr * p.grad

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

    print(f"Loss on model {m}, training loss: {training_loss}, dev loss {dev_loss}")

    outputs = [C, W1, b1, W2, b2]

    #keep track of the current trained models parameters for later testing
    for j in range(len(outputs)):
      models_params[m][j] = outputs[j]



  #this function will take in a dataset or sequence and return each models logits in an array
  def get_logits_for_model(data):
    logits_array = []
    for m in range(models):
        # C, W1, b1, W2, b2
        model_weights = [models_params[m][0], models_params[m][1], models_params[m][2], models_params[m][3], models_params[m][4]]

        C, W1, b1, W2, b2 = model_weights

        #dev set test
        emb = C[data]
        h = torch.tanh(emb.view(-1,inputs) @ W1 + b1)
        logits = h @ W2 + b2
        logits_array.append(logits)

    return logits_array
  

  #This takes in an array of model output logits and averages all models outputs into one
  def average_outputs(model_predictions_array):
    logits_sum = 0
    for m in range(models):
      logits_sum += model_predictions_array[m]

    avg_logits = logits_sum / models
    final_probs = F.softmax(avg_logits, dim=1)

    return final_probs


  #return the models logits on the dev set, and sample form the model

  #get all x number of models predictions on dev set
  print(f"Dev set shape {Xdev.shape}")
  print(f"YDev set shape {Ydev.shape}")

  logits_dev_array = get_logits_for_model(Xdev)

  final_probs = average_outputs(logits_dev_array)

  print(f"Final probs shape: {final_probs.shape}")


  #get all x number of models predictions on a context window sample
  samples = []
  #Sample from the model
  for _ in range(20):
    context = [0] * block_size

    out = []

    while True:
        logits_array = get_logits_for_model(torch.tensor(context))

        probs = average_outputs(logits_array)

        ix = torch.multinomial(probs, num_samples=1).item()
        context = context[1:] + [ix]
        out.append(ix)
        if ix == 0:
            break
    samples.append(''.join(itos[i] for i in out))

  #need to pass in Ydev because I calculate dev loss in main.py
  return final_probs, samples, Ydev

