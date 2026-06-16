import argparse         #read arguments from command line
import os
os.environ["DDEBACKEND"] = "pytorch"  #set the backend of deepxde

import time             
from trainer import Trainer

import numpy as np
import torch
import deepxde as dde   #PINN  method

from src.model.laaf import DNN_LAAF
from src.pde.swe import SWE2D   #SWE equations
from src.utils.args import parse_hidden_layers, parse_loss_weight #utils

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
    parser = argparse.ArgumentParser(description='PINN SWE')
    parser.add_argument('--name', type=str, default="ALL_CASES")
    parser.add_argument('--device', type=str, default="0")  
    # "cpu" -> cpu training; "0" -> gpu training
    parser.add_argument('--seed', type=int, default=None)
    parser.add_argument('--hidden-layers', type=str, default='300*6')
    parser.add_argument('--lr', type=float, default=1e-3)
    parser.add_argument('--iter', type=int, default=50000)
    parser.add_argument('--log-every', type=int, default=1000)  #log every 1000 steps
    parser.add_argument('--plot-every', type=int, default=1000) #plot every 1000 steps
    parser.add_argument('--repeat', type=int, default=1)
    parser.add_argument('--decay',type=list,default=['step',30000,1e-5/1e-3])

    command_args = parser.parse_args()

    seed = command_args.seed
    if seed is not None: #set random seed
        dde.config.set_random_seed(seed) 
    trainer = Trainer(command_args.name, command_args.device) #create trainer

    for case_config in cases_list: # for each case in the list

        def get_model_dde():
            swe_case = case_config[0](**case_config[1]())   #an instance of SWE problem

            #neural network 
            hidden_layers = parse_hidden_layers(command_args)
            net = DNN_LAAF(len(hidden_layers) - 1, hidden_layers[0], swe_case.input_dim, swe_case.output_dim)
    
            net = net.float()    # convert to float32 to faster training

            #default optimizer
            opt = torch.optim.Adam(net.parameters(), command_args.lr)
            
            # create the PINN model
            model = swe_case.create_model(net)         

            # compile the model with optimizer and loss weights
            model.compile(opt, loss_weights=swe_case.loss_weights,decay=command_args.decay)    

            return model

        trainer.add_task(
            get_model_dde, {
                "iterations": command_args.iter,
                "display_every": command_args.log_every
            }
        )

    trainer.setup(__file__, seed)
    trainer.set_repeat(command_args.repeat)
    trainer.train_all()
    trainer.summary()
