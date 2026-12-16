# -*- coding: utf-8 -*-
"""
Created on Sun Feb  4 10:45:41 2024

Corrosio Dataset

@author: balth
"""
import matplotlib.pyplot as plt
plt.plot()
plt.show()
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from torchvision.transforms.functional import hflip, vflip, rotate
import numpy as np
import os


class CorrosionDataset(Dataset):

    def __init__(self,  img_size, patch_size, input_img_paths, target_img_paths,
                 n_classes=5,patch_overlap=0.2,augmentations=False,shuffle=False,patch_expansion=False,standardize=False,no_prod_crack=False):
        """
        Inititalisation de la structure et de tous ses attributs.
    
        Args:
          batch_size : nombre de tuiles par itération
          img_size : dimension de l'entrée du modèle (ici 256x256 mais modifiable)
          patch_size : taille de la tuile/patch
          input_img_paths : liste de chemins d'accès aux images (input)
          target_img_paths : liste des chemins d'accès aux masques (output/target)
          n_classes : nombre de classes au total
          patch_overlap : chevauchement des tuiles (horizontal et vertical)
          clahe : booléen pour appliquer CLAHE (egalisation d'histogramme) aux tuiles (pas image entière)
          augmentations : booléen pour appliquer la data augmentatioin au dataset (géo + elastique + colorimetriques)
          shuffle : booléen pour mélanger les tuiles (1 fois)
          patch_expansion : booléen pour activer l'élasticité afin d'augmenter la concentration de pixels non_nuls dans le patch
          standardize : booléen pour appliuqer standardization des patch (moyenne nulle et std unitaire)
          no_prod_crack : booléen pour mettre le produit de corrosion et tranchées dans la classe background/matrice (mettre n_class=3)
        """
        
        super().__init__()
        #self.batch_size = batch_size
        self.img_size = img_size #taille de l'image d'entrée, 256x256
        self.patch_size = patch_size #img_size et patch size peuvent etre diferents
    
    
        self.standardize=standardize
    
        self.input_img_paths = input_img_paths #chemins d'accès aux images
        self.target_img_paths = target_img_paths #chemins d'accès au GT masks
    
        self.W_hop=int(patch_size[1]*(1-patch_overlap)) #saut horizintal des tuiles
        self.H_hop=int(patch_size[0]*(1-patch_overlap)) #saut vertical
    
        #création des patch, on ne garde pas en mémoire chaqeu patch en image mais
        #seulement ses coordonnées au format [path,y0,x0,y1,x1] pour alléger les ressources de memoire vive
        #on crée les patch a partir des masques pour controler la densité puis pour
        #avoir les patch d'entrée on change seulement le chemin d'accès, les coordonnées restent les memes
        self.patch_expansion=patch_expansion
        self.target_patches = self.create_patches(target_img_paths)
        
        #shuffle done by dataloader
        # self.indexes = np.arange(len(self.target_patches)) #liste d'indices possibles - pour mélange/shuffle
        # #shuffle indexes
        # if shuffle==True:
        #   np.random.shuffle(self.indexes)
    
        self.n_classes=n_classes #nombre de classes differentes
        self.augmentations=augmentations # si data augmentation
        self.no_prod_crack=no_prod_crack # si on veut tester le modele sans produit ni tranchées
        
        
        
    def __len__(self):
        return len(self.target_patches)
        
        
    #accesseur [], renvoi un tuple (input_patch, target_patch)
    def __getitem__(self, idx):
        """Returns tuple (input, target) corresponding to #idx."""

        #get input and target patch coords
        target_patch = self.target_patches[idx]
        
        input_patch = self.to_input_patch(self.target_patches[idx].copy()) #change chemins d'acces aux images sans toucher au patch
        
        #passsage de coordonnées en vrai patch (image)
        patch = self.extract_patch(input_patch)

        mask = self.extract_patch(target_patch)
        
        
        #apply transofrms
        patch, mask = self.transform(patch, mask)
        
        
        
        return patch, mask
            
    #renvoi liste de coordonnées (file_path,y0,x0,y1,x1) : indice du fichier et cordonnée des coins
    def create_patches(self,image_paths):
      W_hop=self.W_hop #saut horizontal
      H_hop=self.H_hop #saut vertical
      patches=[] #liste des patch
      tile_shape=self.patch_size

      for path in image_paths:
        im=plt.imread(path)

        N_hjumps=(im.shape[1]-tile_shape[1])//W_hop+1 #sauts horizontaux
        N_vjumps=(im.shape[0]-tile_shape[0])//H_hop+1 #sauts verticaux
        #on va faire en sorte de prendre toute l'image sans rien laisser dû au tilling
        #donc +1 (si il y a un reste du au tuilage) et on gere padding lors de extraction du patch dans getitem
        rv=int(((im.shape[1]-self.patch_size[1])%H_hop)!=0)#reste
        rh=int(((im.shape[0]-self.patch_size[0])%W_hop)!=0)
        for j in range(N_vjumps+rv): #lignes
            for i in range(N_hjumps+rh): #colonnes

                #[file path,y0,x0,y1,x1] pour faciliter elasticité
                patch=[path,j*H_hop,i*W_hop,j*H_hop+self.patch_size[0],i*W_hop+self.patch_size[1]]

                #On vient agrandir les patch lors de leur création, gros calcul une seule fois en préprocessing
                if self.patch_expansion==True:
                  patch=self.expand_patch(patch)

                patches.append(patch)

      return np.array(patches)
    
    
    def extract_patch(self,patch_coord):
      file_path=patch_coord[0]
      y0,x0,y1,x1=patch_coord[1:]
      x0,y0,x1,y1=int(x0),int(y0),int(x1),int(y1)
      im=torch.tensor(plt.imread(file_path).astype('uint8')).unsqueeze(0).float() #add channel dimension
      
      #padding
      if x1>im.shape[2] or y1>im.shape[1] or x0<0 or y0<0:
        top_pad=max(0,-y0)
        left_pad=max(0,-x0)
        right_pad=max(0,x0+self.patch_size[1]-im.shape[2])
        bottom_pad=max(0,y0+self.patch_size[0]-im.shape[1])
        #padding s efait en partant de derniere dimension : x,y(,channels)
        im=F.pad(im,((left_pad, right_pad, top_pad, bottom_pad)),mode="reflect")
        #im=tf.squeeze(im,-1).numpy()

      #dans expand on diminue x0,y0 donc apres padding il faut les remettre a 0
      x0=max(0,x0)
      y0=max(0,y0)

      patch=im[...,y0:y1,x0:x1]

      return patch
      
    #fonction récursive pour aggrandissement du patch lorsque concentration pas suffisante
    def expand_patch(self,patch_coord,elasticity=0,iter=0):

      #récupère patch
      patch=self.extract_patch(patch_coord)

      y0,x0,y1,x1=patch_coord[1:]
      x0,y0,x1,y1=int(x0),int(y0),int(x1),int(y1)

      #calculer densité d'entités qui sont aps matrices dans patch. seuil déterminé de manière empirique
      #on mesure la denisté de pixels non nuls par rapp a la dimension originale
      #si on prend la nouvelle dimension n pixels non nul augmente mais background aussi
      density=np.count_nonzero(patch)/np.prod(self.patch_size)
      #print("densité avant if:",density)
      if density<0.005 and iter<10:
        #print(f"denisté trop faible {density} à iteration {iter}. Agrandissement du patch")

        #si la denistél n'est pas suffisante on va venir ecarter les coins du patch pour
        #espérer inclure plus d'entités
        x0-=int(self.patch_size[1]*elasticity)
        y0-=int(self.patch_size[0]*elasticity)
        x1+=int(self.patch_size[1]*elasticity)
        y1+=int(self.patch_size[0]*elasticity)

        new_patch_coord=[patch_coord[0],y0,x0,y1,x1]

        #appel récursif avec nouvelles coordonnées
        patch=self.expand_patch(new_patch_coord,elasticity=0.2,iter=iter+1)

      else: new_patch_coord=patch_coord

      return new_patch_coord
  
    
    #passage de coordonnées de patch de target/mask a image/input - changement du path
    def to_input_patch(self,patch_coord):
        patch_coord[0]=patch_coord[0].replace("Labels","Images") #on modifie le chemin d'acces

        return patch_coord
    
    #method to transform input and target (resize and data augmentation)
    def transform(self, patch, mask):
        #resize
        resize=transforms.Resize(size=(self.img_size, self.img_size), antialias=False)
        patch = resize(patch)
        #rescale to 0,1
        patch/=255.0
        
        #resize with nearest interpolation to maintain labels
        resize=transforms.Resize(size=(self.img_size, self.img_size), antialias=False, 
                                 interpolation=transforms.InterpolationMode.NEAREST)
        mask = resize(mask)
        
        if self.augmentations:
            #data augmentation : flip and rotate
            
            #horizontal flip
            p=torch.rand((1,))
            if p>0.4:
                patch=hflip(patch)
                mask=hflip(mask)
            
            #vertical flip
            p=torch.rand((1,))
            if p>0.4:
                patch=vflip(patch)
                mask=vflip(mask)
            
            #rotation
            p=torch.rand((1,))
            if p>0.4:
                angle=torch.randint(0,360,(1,),dtype=torch.int).item()
                #rotate patch with bilinear interpolation
                patch=rotate(patch,angle,interpolation=transforms.InterpolationMode.BILINEAR)
                
                #rotate mask with nearest interpolation
                mask=rotate(mask,angle,interpolation=transforms.InterpolationMode.NEAREST)
            
            
            #if needed implement elastic and color transforms (cf tensorflow implementation)
            #for elastic see : https://pytorch.org/vision/stable/generated/torchvision.transforms.v2.ElasticTransform.html#torchvision.transforms.v2.ElasticTransform
            #be careful that the same elastic transform is applied to the input and mask !
            #hint : concatenate mask and image before applying elastic transform and then separate them
        
        
        
        #mask to one hot 
        mask_oh = F.one_hot(mask.to(torch.int64), num_classes=self.n_classes) #oen hot in last dimension
        mask_oh = torch.permute(mask_oh.squeeze(0),[2,0,1]) #CxHxW
        
        return patch, mask_oh
    
    def compute_distribution(self):
        print("Computing distribution...", end="")
        count=torch.zeros(self.n_classes)
        
        for target_path in self.target_img_paths:
            mask = plt.imread(target_path) #open mask (no transform nor patch)
            
            count+=np.bincount(mask.flatten(),minlength=self.n_classes) #counts occurences of each pixel value
        
        distribution=count/sum(count) #use single float precision
        print(" Done.")
        return distribution
            
            
  
#dataloader
def get_loader(batch_size,img_size, patch_size, input_paths, target_paths, split="train",
               n_classes=5,patch_overlap=0.2,augmentations=False,shuffle=False,
               patch_expansion=False,standardize=False,no_prod_crack=False):
    
    

    #create dataloader
    if split=="train":
        shuffle=True  
    
    else:
        shuffle=False
        augmentations=False
        
    #create dataset instance
    dataset = CorrosionDataset(img_size, patch_size, input_paths, target_paths,
                               n_classes,patch_overlap,augmentations,
                               shuffle,patch_expansion,standardize,no_prod_crack)
    
    
    dataloader = DataLoader(dataset,batch_size,shuffle=shuffle) #eventually modify num_workers etc to optimize training
    
    return dataloader

#Fetcher : handles dataloader iteration and sending tensors to device
class Fetcher:
    def __init__(self,loader):
        self.loader=loader
        self.device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    def _fetch_inputs(self):
        #method to fetch next set of inputs
        try:
            #try to fectch next inputs
            inputs = next(self.iter_loader)
        except (AttributeError, StopIteration):
            #if self.iter_loader not already instantiated or end of loader
            self.iter_loader = iter(self.loader)
            inputs = next(self.iter_loader)
        
        return inputs
    
    def __next__(self):
        inputs = self._fetch_inputs()
        inputs = [input.to(self.device) for input in inputs]
        return inputs




#test dataset

# input_path = ["../data/Images/Ech1- Lower 15kV -2560-180s-X500 _m008.tif"]
# target_path = ["../data/Labels/Ech1- Lower 15kV -2560-180s-X500 _m008.tif"]

# loader=get_loader(8, 256, (256,256), input_path, target_path)

# fetcher=Fetcher(loader)

# imgs, masks=next(fetcher)

# d=loader.dataset.compute_distribution()
# dataset = CorrosionDataset(256, (256,256), input_path, target_path, 5,
#                             augmentations=True)     
        
        
# img,mask=dataset[-1]
        
        
        
        
        
        
        
        
        
        
        