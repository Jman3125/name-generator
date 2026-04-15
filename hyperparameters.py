#Hyperparameters 

def params():
    # neurons in hidden layer
    neurons = 180

    #number of embedding dimensions
    emb_dim = 15

    #number of characters sampled for input
    block_size = 3

    #learning rate
    lr = 0.1

    #batch size
    batch_size = 32

    #training runs 40000
    truns = 8000

    #input shape
    inputs = emb_dim * block_size

    #number of models
    models = 5

    return neurons, emb_dim, block_size, lr, batch_size, truns, inputs, models

