import torch
from torch.autograd import Variable
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import AdamW, Adam, RMSprop, Adadelta, Adagrad, Adamax, LBFGS, SGD, SparseAdam
import timeit
import sys
import copy
import gc
import numpy as np
import math
import hashlib
from pathlib import Path
from pipetorch.evaluate.evaluate import EvaluatorTorch, EvaluatorSK
from torcheval.metrics import *
from pipetorch.helper import run_magic
from torch.optim.lr_scheduler import OneCycleLR, ConstantLR
from pipetorch.train.tuner import *
from pipetorch.train.helper import tqdm_trainer, partial_replace_args, optimizer_to
from torch.nn.parallel.comm import broadcast
from functools import partial
import pandas as pd
import os
from io import StringIO
from collections import Counter
from operator import itemgetter
import warnings
try:
    import torch_xla.core.xla_model as xm
except: pass
    
class TrainerGan:
    """
    A general purpose trainer for PyTorch.
    

    """
    def __init__(self, 
                 discriminator,
                 generator
                ):
        self.discriminator = discriminator
        self.generator = generator
    
    def train(self, epochs, lr=None, cycle=1, halt_notebook=None, 
              optimizer=None, scheduler=False, 
              weight_decay=None, betas=None, 
              save_lowest=False, silent=False, pbar=None,
              targetloss=None, targettrainloss=None, earlystop=False, 
              validate=True, annotation={}, test=False, gpu=None, cleanup=True):
        
        torch.set_grad_enabled(True)
        discriminator_model = self.discriminator.model
        generator_model = self.generator.model
        discriminator_model.train()
        generator_model.train()
        for i in range(self.epochs):
            generator_iter = iter(self.generator.train_Xy)
            for self.batch, (X_real, y_real) in enumerate(self.discriminator.train_Xy):
                # Discriminator is optimized for real images
                self.discriminator.optimizer.zero_grad()
                loss_real_d, y_real_d = self._loss_xy(X_real, y=y_real)
                loss_real_d.backward()

                # Discriminator is optimized for fake images
                X_vectors, y_fake = next(generator_iter)
                X_fake = generator_model(X_vectors)
                loss_fake_d, y_fake_d = self.discriminator._loss_xy(X_fake.detach(), y=y_fake)
                loss_fake_d.backward()
                self.discriminator.optimizer.step()
                self.discriminator.scheduler.step()
                
                # Generator is optimized for fooling the discriminator
                self.generator.optimizer.zero_grad()
                y_fool = torch.ones(y_fake.shape, device=y_fake.device)
                loss_fool_d, out_fool_d = self.discriminator._loss_xy(X_fake, y=y_fool)
                loss_fool_d.backward()
                self.generator.optimizer.step()
                self.generator.scheduler.step()
                
    
   
            
