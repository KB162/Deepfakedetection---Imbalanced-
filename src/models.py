#we will apply the baseline ResNet-50
# its developed by mircrosoft 
# 50 layer deep cnn - microsoft in 2015 
#FINAL O/P -> H(X) = F(X) + x
# 48 CONVOLUTIONAL LAYERS , 1 Max pooling layer , i avg pooling layer 
#pre trained on imagenet dataset -1.4 million images , 1000 caterories - "dog", "cat"etc

#load the ResNet-50 with imagenet weights 
#chop the final layer - "1000 classes" is not something we need we need - 2 classess - real / fake 
#replace it with our own final o/p 


"""baseline architecture of our model 
simple : pretrained ResNet-50 + dropout + linear head 
this is intentionally simple we expect it to work but have its drawbacks 
we will fix later in our project
"""
import torch.nn as nn
from torchvision import models 
class DeepFakeResNet50Baseline(nn.Module):
    def __init__(self , num_classes = 2 , pretrained = True):
        super().__init__()
    
     
    # parameter to log : pretrained = True 
    #we use image pretrained weights rather than training from scratch 
    #with only 890 real images , training from scratch would badly overfit or fail to learn useful fratures at all

        weights = models.ResNet50_Weights.IMAGENET1K_V2 if pretrained else None 
        self.model = models.resnet50(weights= weights)


        #resent-50 original final layer expects to output 1000 classes
        #imagenet categories we need to know the input size so we can build the replacement such that op -2
        in_features = self.model.fc.in_features


        #parameter to log : dropout probablity = 0.5 
        #dropout - randomly cuts of 50 percent of neurons during training 
        #therefore not overly rely on any single feature  - helps to prevent overfitting
        self.model.fc = nn.Sequential(
            nn.Dropout(0.5),
            nn.Linear(in_features , num_classes),
        )

    def forward(self, x):
        #x- batch of images , shape [batch_size , 3 ,224 , 224]
        # returns - raw scores (logits) for each class , shape [batch_size , 2]
        # these are not probablities yet -- no softmax is applied here 
        # we will apply softmax later during evaluation and use cross entropy loss during training
        return self.model(x)
        



