import os
import random
import sys
import time
import torch
import deepxde as dde


class Trainer:
    def __init__(self, exp_name, device) -> None:
        self.exp_name = exp_name
        self.device = device.split(",")
        self.repeat = 1
        self.tasks = []

    def set_repeat(self, repeat):
        self.repeat = repeat

    def add_task(self, get_model, train_args):
        # add the model builder and training arguments to the task list
        self.tasks.append((get_model, train_args))        

    def setup(self, filename, seed):
        os.makedirs(f"runs/{self.exp_name}", exist_ok=True)

    def train_all(self):
        #setup devices 
        if self.device[0] != 'cpu':
            device = "cuda:" + self.device[0]
            torch.cuda.set_device(device)
            torch.set_default_tensor_type(torch.cuda.FloatTensor)
        else:
            torch.set_default_tensor_type(torch.FloatTensor)
        dde.config.set_default_float('float32')

        #i: the order of case
        #j: the order of repeat times
        for j in range(self.repeat):
            for i, (get_model, train_args) in enumerate(self.tasks):
                seed = random.randint(0, 10**9)
                save_path = f"runs/{self.exp_name}/{i}-{j}"
                os.makedirs(save_path, exist_ok=True) # create a new directory for each task

                dde.config.set_random_seed(seed)

                print(f"***** Begin #{i}-{j} *****")
                model = get_model()
                model.train(**train_args, model_save_path=save_path)
                print(f"*****  End #{i}-{j}  *****")



    def summary(self):
        from src.utils import summary
        summary.summary(f"runs/{self.exp_name}", len(self.tasks), self.repeat, list(map(lambda t:t[1]['iterations'], self.tasks)))
