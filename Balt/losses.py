# -*- coding: utf-8 -*-
"""
Created on Sun Feb  4 14:40:16 2024

@author: balth
"""

import torch
import torch.nn.functional as F

def dice_coeff(y_pred,y_true, epsilon=1e-5):
    #returns dice coefficient by class from 2 one hot encoded masks
    intersection = torch.sum(y_pred*y_true,dim=(2,3))
    denom = torch.sum(y_pred + y_true,dim=(2,3))
    
    dice = (2*intersection+epsilon)/(denom+epsilon) #dice coefficient per batch and class
    dice = torch.mean(dice, dim=0) #compute mean accross batch
    
    return dice #return dice coeff per class

def dice_loss(y_pred, y_true, weights=None):
    if weights!=None:
        assert len(weights)==y_pred.shape[1], "weights must be a tensor of len n_classes"
    
    else : 
        weights=torch.tensor([1.]*y_pred.shape[1],device=y_pred.device)
        weights/=len(weights) #to uniform weight
    
    dice=dice_coeff(y_pred, y_true) #dice coeff per class
    
    dice_loss = 1 - dice #dice loss per class
    
    return torch.sum(weights*dice_loss)

def focal_dice_loss(y_pred, y_true, gamma=1.5):
    dice = dice_coeff(y_pred, y_true)
    
    focal_dice = torch.pow(1-dice, gamma)
    
    return torch.mean(focal_dice)

def tversky_index(y_pred, y_true,eps=1e-6,alpha=0.7):
    TP=torch.sum(y_true*y_pred,dim=(2,3))
    FN=torch.sum(y_true*(1-y_pred),dim=(2,3))
    FP=torch.sum((1-y_true)*y_pred,dim=(2,3))
      
    tv=(TP+eps)/(TP+alpha*FN+(1-alpha)*FP+eps) #(batch_size,n_class)
    
    return torch.mean(tv,dim=0) #return tv index per class

def tversky_loss(y_pred, y_true, weights=None, alpha=0.7):
    if weights!=None:
        assert len(weights)==y_pred.shape[1], "weights must be a tensor of len n_classes"
    
    else : 
        weights=torch.tensor([1.]*y_pred.shape[1],device=y_pred.device)
        weights/=len(weights) #to uniform weight
        
    tv = tversky_index(y_pred, y_true, alpha=alpha)
    
    tv_loss = weights*(1-tv) #class loss weighed 
    
    return torch.sum(tv_loss)

def custom_tv_loss(y_pred, y_true, weights=None, alpha=0.7, beta=0.75):
    if weights!=None:
        assert len(weights)==y_pred.shape[1], "weights must be a tensor of len n_classes"
    
    else : 
        weights=torch.tensor([1.]*y_pred.shape[1],device=y_pred.device)
        weights/=len(weights) #to uniform weight
    
    tv_loss = tversky_loss(y_pred, y_true, weights, alpha) #tversky loss component
    
    nll = F.nll_loss(torch.log(y_pred), torch.argmax(y_true,dim=1),weight=weights,
                     reduction="mean")
    
    loss = beta*tv_loss + (1-beta)*nll
    
    return loss








# y_true = torch.randint(0,2,size=(8,5,256,256)) 
# y_pred = torch.rand((8,5,256,256),dtype=torch.float32)

# d=dice_loss(y_pred,y_true)

# d=custom_tv_loss(y_pred, y_true)

