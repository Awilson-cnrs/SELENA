# -*- coding: utf-8 -*-
"""
Created on Fri Feb  9 10:21:31 2024

@author: balth
"""
import matplotlib.pyplot as plt
import torch
from torch.optim import Adam
from torch.optim.lr_scheduler import ExponentialLR
import torch.nn as nn
from torch.utils.data import DataLoader
from CorrosionDataset import Fetcher
from munch import Munch
from typing import Callable
from utils import f1_score, iou, accuracy
from IPython.display import clear_output



# def scheduler(epoch, lr, gamma=0.1, start_epoch=15,min_lr=1e-3):
#     if epoch>=start_epoch and lr > 1e-3:
#         lr = lr*torch.exp(-gamma)
    
#     return lr

def train_model(model: nn.Module, loaders: tuple((DataLoader, DataLoader)),
                loss_func : Callable, params : Munch):
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    
    #loader and fetchers
    train_loader, val_loader = loaders
    train_fetcher = Fetcher(train_loader)
    val_fetcher = Fetcher(val_loader)
    
    #get data distribution for weigths
    distribution = train_loader.dataset.compute_distribution()
    weights = (1/distribution).float() #class weights for loss
    weights = weights.to(device)
    
    
    #hyperparams
    epochs= params.epochs
    max_iter = len(train_loader)
    val_max_iter = len(val_loader)
    lr = params.lr
    gamma = params.gamma #learning rate exp decay rate
    start_epoch=params.start_epoch #start epoch for exponential decay
    min_lr=params.min_lr #min lr to stop decay
    
    
    #optimizer
    optimizer = Adam(model.parameters(),lr=lr)
    scheduler = ExponentialLR(optimizer, gamma) #apply scheduler following commented funciton above
    
    
    train_losses = [0]*epochs
    val_losses = [0]*epochs
    metrics=Munch(acc=[0]*epochs, iou=[0]*epochs, f1=[0]*epochs)
    min_loss=torch.tensor(float('inf'))
    
    print("\033[36mTraining started..........................................................................\033[36m")
    for epoch in range(epochs):
        for i in range(max_iter):
            #fetch inputs and targets
            inputs, targets = next(train_fetcher)
            
            #predict
            pred = model(inputs)
            
            #compute loss
            loss = loss_func(pred,targets, weights)
            
            #backpropagation
            optimizer.zero_grad() #reste gradients
            loss.backward() #backprop
            optimizer.step() #grad step
            
            train_losses[epoch]+=loss.item()
        
        
        #scheduler step
        if epoch >= start_epoch and lr > min_lr:
            scheduler.step()
            
        
        #val loss and metrics
        with torch.no_grad():
            val_loss=0
            acc,f1,iou_score = 0,0,0
            for j in range(val_max_iter):
                inputs, targets = next(val_fetcher)
                
                pred = model(inputs)
                
                val_loss+=loss_func(pred, targets, weights).item()
                
                acc+=accuracy(pred, targets).item()
                iou_score+=iou(pred, targets).item()
                f1+=f1_score(pred,targets).item()
                
            
                       
            acc/=val_max_iter
            iou_score/=val_max_iter
            f1/=val_max_iter
            
            metrics.acc[epoch]=acc
            metrics.iou[epoch]=iou_score
            metrics.f1[epoch]=f1
            
        #verbose/information
        train_losses[epoch]/=max_iter #mean loss for i-th epoch
        val_losses[epoch]=val_loss/val_max_iter #mean val loss for i-th epoch
        
        clear_output()
        
        print(f"\033[92mEpoch ..........{epoch + 1}/{epochs},    ||     Loss............{train_losses[epoch]}\033[93m")
        print(f"\033[92mValidation Epoch ..{epoch + 1}/{epochs},    ||    Validation Loss............{val_loss}\033[93m")
            
        
        #plot losses
        plt.figure()
        plt.plot(range(1,epoch+2),train_losses[:epoch+1], label="train los")
        plt.plot(range(1,epoch+2),val_losses[:epoch+1], label="val los")
        plt.legend()
        plt.xlabel("Epochs")
        plt.title("Loss history")
        plt.show()
        
        #plot metrics evolution
        plt.figure()
        plt.plot(range(1,epoch+2), metrics.acc[:epoch+1], label="Accuracy")
        plt.plot(range(1,epoch+2), metrics.iou[:epoch+1], label="IoU")
        plt.plot(range(1,epoch+2), metrics.f1[:epoch+1], label="F1 score")
        plt.legend()
        plt.xlabel("Epochs")
        plt.title("Validation metrics evolution")
        plt.show()
        
        
        #show batch example prediction
        # 1) predcit
        # 2) colorize
        # 3) overlay mask and image
        # 4) show
        
        
        #save model if best validation loss/metrics and start saving after N epochs
        if val_losses[epoch] < min_loss and epoch>start_epoch:
            torch.save({'model_state_dict': model.state_dict(),
                    'loss_history': train_losses[:epoch],
                    'val_loss_history': val_losses[:epoch],}, f'model_best.pth')
        
        
        
    
#%% test train loop
from CFPNet_M import CFPNetM
from CorrosionDataset import get_loader
from losses import custom_tv_loss,tversky_loss

model=CFPNetM()

input_path = ["../data/Images/Ech1- Lower 15kV -2560-180s-X500 _m008.tif"]
target_path = ["../data/Labels/Ech1- Lower 15kV -2560-180s-X500 _m008.tif"]

train_loader=get_loader(8, 256, (256,256), input_path, target_path)

val_input_path = ["../data/Images/Ech1- Lower 15kV -2560-180s-X500 _m009.tif"]
val_target_path = ["../data/Labels/Ech1- Lower 15kV -2560-180s-X500 _m009.tif"]

val_loader=get_loader(8, 256, (256,256), val_input_path, val_target_path,split="val")

params=Munch(epochs= 5,lr = 1e-2, gamma = 0.1, start_epoch=15, min_lr=1e-3)

#train model
train_model(model,(train_loader, val_loader), tversky_loss,params)
  
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    