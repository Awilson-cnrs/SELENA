import numpy as np
import cv2
import torch 
import torch.nn.functional as F
import matplotlib.pyplot as plt

def stitch_patches(patches, patch_size, overlap, original_shape, num_classes=5):
    #dans cette fonction on s'occupe du stitching des predictions
    height, width = original_shape[:2]
    patch_height, patch_width = patch_size
    overlap_height, overlap_width = overlap #meme chevauchement horizontal et vertical

    W_hop=int(patch_size[1]*(1-overlap_width)) #saut horizintal des tuiles
    H_hop=int(patch_size[0]*(1-overlap_height)) #saut vertical

    #chevauchement en pixels
    overlap_height*=patch_size[0]
    overlap_width*=patch_size[1]


    N_hjumps=(original_shape[1]-patch_size[1])//W_hop+1 #sauts horizontaux
    N_vjumps=(original_shape[0]-patch_size[0])//H_hop+1 #sauts verticaux

    stitched_im=np.zeros(original_shape +(num_classes,) ,dtype=np.float32) #(h,w,n_class)


    # Iterate over patches and stitch them back together
    index = 0
    for i in range(N_vjumps+1):
        #afin de pouvoir appliquer facilement le rounding after averaging on construit ligne par ligne
        line=np.zeros((patch_size[0],original_shape[1], num_classes),dtype=np.float32)

        y_start=int(i*(patch_size[0]-overlap_width))
        y_end=int(min(y_start+patch_size[0],original_shape[0]))
        #print(y_end-y_start)

        for j in range(N_hjumps+1):
            patch=patches[index]

            #resize patch to its original shape
            if patch.shape[:2]!=patch_size:
                patch=cv2.resize(patch, dsize=patch_size)

            x_start=int(j*(patch_size[1]-overlap_width))
            x_end=int(min(x_start+patch_size[1],original_shape[1]))
            #print(x_end-x_start)
            line[:,x_start:x_end]+=patch[:,:(x_end-x_start)]

            #average : on moyenne chaque nouveau patch ajouté dans l'interval correspondant au nouveau chevauchement
            if j!=0:
                line[:,x_start:x_start+int(overlap_width)]/=2


            index+=1

        #on ajoute la nouvelle ligne a l'image
        stitched_im[int(y_start):int(y_end),:]+=line[:(y_end-y_start)]

        #moyenne nouvelle ligne sur interval de chevachement vertical
        if i!=0:
            stitched_im[y_start:y_start+int(overlap_height)]/=2



    return np.argmax(stitched_im,axis=-1)


#metrics
#y_pred et y_true doivent etre en one hot

def f1_score(y_pred,y_true, mean=True):
    TP=torch.sum(y_true*y_pred,dim=(2,3))
    FN=torch.sum(y_true*(1-y_pred),dim=(2,3))
    FP=torch.sum((1-y_true)*y_pred,dim=(2,3))

    f1=TP/(TP+0.5*(FN+FP)) #(batch_size,n_class)
    f1 = torch.mean(f1, dim=0)

    if mean:
        f1=torch.mean(f1)

    return f1

def accuracy(y_pred,y_true,mean=True):
    TP=torch.sum(y_true*y_pred,dim=(2,3))
    FN=torch.sum(y_true*(1-y_pred),dim=(2,3))
    FP=torch.sum((1-y_true)*y_pred,dim=(2,3))
    TN=torch.sum((1-y_true)*(1-y_pred),dim=(2,3))

    acc=(TP+TN)/(TP+FP+TN+FN)

    acc = torch.mean(acc, dim=0)

    if mean:
        acc=torch.mean(acc)

    return acc

def iou(y_pred,y_true, mean=True):
    TP=torch.sum(y_true*y_pred,dim=(2,3))
    FN=torch.sum(y_true*(1-y_pred),dim=(2,3))
    FP=torch.sum((1-y_true)*y_pred,dim=(2,3))

    iou_score=TP/(TP+FN+FP) #(batch_size,n_class)
    iou_score = torch.mean(iou_score, dim=0)

    if mean:
        iou_score = torch.mean(iou_score)

    return iou_score

def plot_metrics_by_class(y_true,y_pred, n_classes=5):
  #fonction recoit les mask en dimension (batch,heigh,width) -déjà collapsé- qui est passé en one hot
  #puis chaque metrique est calculée pour chaque classe

  #one hot encoding
  y_hat=F.one_hot(y_pred, num_classes=n_classes)
  y_true=F.one_hot(y_true,num_classes=n_classes)

  #metriques par classe
  f1=f1_score(y_true,y_hat,mean=False).cpu()
  acc=accuracy(y_true,y_hat,mean=False).cpu()
  iou_score=iou(y_true,y_hat,mean=False).cpu()

  #bar plot
  plt.bar(np.arange(n_classes)-0.2,f1,width=0.15,label="f1_score")
  #plt.bar(np.arange(n_classes),acc,width=0.15,label="accuracy")
  plt.bar(np.arange(n_classes)+0.2,iou_score,width=0.15,label="iou")
  plt.xlabel("class_id")
  plt.legend()
  plt.grid('on')
  plt.show()


  print("Les metriques des differnetes classes valent :")
  print(f"f1={f1}\nacc={acc}\niou={iou}")

#dictionnaire qui fait correspondre chaque classe a une couleur unique
class_to_color={0: [0, 0, 0],
 1: [ 78, 137, 206],
 2: [ 200, 128, 100],
 3: [165,  97,  64],
 4: [159, 219, 176]}

#class_to_color={i:j for i,j in zip(range(n_classes),np.random.randint(0,255,size=(n_classes,3)))}
#class_to_color[0]=np.array([0,0,0])

#permet de coloriser le masque avec le color_map correspondant (dictionnaire comme ci-dessus)
def colorize_mask(mask,color_map):
  mask_color=np.array([color_map.get(class_id, (0,0,0)) for class_id in mask.reshape(-1)], dtype=np.uint8).reshape(mask.shape+(3,))
  return mask_color

#superpose l'image et le masque pour faciliter analyse
def mask_over_image(im,mask):
  m_o_i=cv2.addWeighted(cv2.cvtColor(im,cv2.COLOR_GRAY2RGB),1,colorize_mask(mask,class_to_color),0.5,0)
  return m_o_i

