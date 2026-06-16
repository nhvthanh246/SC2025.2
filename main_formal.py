
import os
os.environ["DDEBACKEND"] = "pytorch"  #set the backend of deepxde

import time             
from trainer import Trainer

import numpy as np
import torch
import deepxde as dde   #PINN  method

from src.model.laaf import DNN_LAAF
from src.pde.swe import SWE2D   #SWE equations


from cases.static_cases import  Static_Flat_Rain_Case,\
                                Static_Cosine_Bump_Rain_Case,\
                                Static_Cosine_Depression_Rain_Case,\
                                Static_Tidal_Rain_Case

cases_list=[
    (SWE2D,Static_Flat_Rain_Case()),
    (SWE2D,Static_Cosine_Bump_Rain_Case()),
    (SWE2D,Static_Cosine_Depression_Rain_Case()),
    (SWE2D,Static_Tidal_Rain_Case())
]


if __name__ == "__main__":
    # CONFIGURATIONS
    EXP_NAME = "ALL_CASES"
    DEVICE = "0"              # "cpu" -> cpu training; "0" -> gpu training
    SEED = None
    N_HIDDEN_LAYERS = 4       # 4 hidden layers (LAAF)
    NEURONS_PER_LAYER = 300
    LR = 1e-3
    ITERATIONS = 50000
    LOG_EVERY = 1             # log every 1 steps
    REPEAT = 1
    DECAY = ['step', 30000, 1e-5/1e-3]

    if SEED is not None: 
        dde.config.set_random_seed(SEED) 
        
    trainer = Trainer(EXP_NAME, DEVICE) 

    for case_config in cases_list:
        def get_model_dde():
            swe_case = case_config[0](**case_config[1]())   # an instance of SWE problem

            # neural network (5 layers total: 4 LAAF hidden layers + 1 linear output layer)
            net = DNN_LAAF(N_HIDDEN_LAYERS, NEURONS_PER_LAYER, swe_case.input_dim, swe_case.output_dim)
            net = net.float()    

            # optimizer
            opt = torch.optim.Adam(net.parameters(), LR)
            
            # create and compile the PINN model
            model = swe_case.create_model(net)         
            model.compile(opt, loss_weights=swe_case.loss_weights, decay=DECAY)    

            return model

        trainer.add_task(
            get_model_dde, {
                "iterations": ITERATIONS,
                "display_every": LOG_EVERY
            }
        )

    trainer.setup()
    trainer.set_repeat(REPEAT)
    trainer.train_all()
    trainer.summary()
