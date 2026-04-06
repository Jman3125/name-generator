#Hyperparameters 

def params():
    # neurons in hidden layer
    neurons = 45

    #number of embedding dimensions
    emb_dim = 17

    #number of characters sampled for input
    block_size = 3

    #learning rate
    lr = 0.26

    #batch size
    batch_size = 1024

    #training runs 40000
    truns = 5000

    #multiplicative lr rate decay every quarter
    lrd = 0.9

    #input shape
    inputs = emb_dim * block_size

    #number of models
    models = 3

    return neurons, emb_dim, block_size, lr, batch_size, truns, lrd, inputs, models

