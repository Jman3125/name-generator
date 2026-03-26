#trigram Back off model to bigram
#This model will be used when training main model

#Still trying to figure out how to leverage this implementation most effectivly.

import bigram
import trigram

def back_off(context):

    bigram_preds = bigram.bigram_preds(context[-1])
    trigram_preds = trigram.trigram_preds(context)
    print(bigram_preds, trigram_preds)


back_off([])