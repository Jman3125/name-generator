#Hyperparameters 

def params():
    # neurons in hidden layer
    neurons = 35

    #number of embedding dimensions
    emb_dim = 15

    #number of characters sampled for input
    block_size = 3

    #learning rate
    lr = 0.3

    #batch size
    batch_size = 2080

    #training runs 40000
    truns = 3000

    #multiplicative lr rate decay every quarter
    lrd = 0.8

    #input shape
    inputs = emb_dim * block_size

    #number of models
    models = 3

    return neurons, emb_dim, block_size, lr, batch_size, truns, lrd, inputs, models

