## Name Generator

This is a very simple neural network ensemble.

Things about this NN:

1. Making it dynamic: Values in hyperparameters.py update across the project so changing things like number of models is easy.
2. Ensemble: This model averages the X number of models softmax outputs trained on the data.
3. The models: They consist of sequence predictors with embedding vectors based of Karpathy's MLP tutorial. Torch is the only framework used.

How to run:

Adjusting hyperparameters.py to customize this model and then running main.py will give you dev loss of the combined models and 20 random name samples.
