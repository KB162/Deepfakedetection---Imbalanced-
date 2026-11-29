"""enhanced ResNet-50 architecture (stage 2 of improvements)
1. deeper classification head with BatchNorm - more capacity to learn the real / fake decision boundary , with batchnorm helping training stability 

2. layer freezinf - conv1 , bn1 , layer 1 , layer2 are frozen (keep their ImageNet - pretrained weights unchanged)
only layer 3 , layer 4 , and our new head get trained our data

Rationale: our baseline overfit badly (train_acc hit 99%+ while
val_loss kept rising). Freezing early layers reduces the number of
parameters that can overfit to our small dataset (890 real images),
while still letting the model adapt its higher-level, more abstract
feature processing to our specific task.

"""

import torch.nn as nn
from torchvision import models 

class DeepFakeResNet50Enhanced(nn.Module):
    def __init__(self , num_classes =2 , pretrained = True , freeze_early_layers=True):
        super().__init__()

        weights = models.ResNet50_Weights.IMAGENET1K_V2 if pretrained else None
        self.model = models.resnet50(weights= weights)
        in_features = self.model.fc.in_features

        #parameter to log - enhanced head architecture ----
        #Dropout(0.4) -> Linear (2048->512) -> BatchNorm1d(512) ->Relu -> Dropout(0.2) -> linear (512->2)
        #    Why deeper than the baseline's simple Dropout+Linear:
        #   - The extra Linear(2048->512) layer gives the model more
        #     capacity to learn a non-trivial decision boundary between
        #     real and fake, rather than a single linear projection.
        #   - BatchNorm1d(512) normalizes activations at this layer,
        #     which stabilizes training and often speeds up convergence.
        #   - ReLU introduces non-linearity -- without it, stacking two
        #     Linear layers would mathematically collapse into a single
        #     linear layer, gaining us nothing.
        #   - Two separate Dropout layers (0.4 then 0.2) at different
        #     points add regularization at both stages of the head.

        self.model.fc = nn.Sequential(
            nn.Dropout(0.4),   #dropout 
            nn.Linear(in_features , 512), #1st linear layer - infeatures , 512
            nn.BatchNorm1d(512), #batch normalisation
            nn.ReLU(), # relu to add non linearity
            nn.Dropout(0.2), #dropout with 0.2
            nn.Linear(512,num_classes), #linear layer - that results in num_class = 2
        )
        if freeze_early_layers:
            self._freeze_early_layers()

    def _freeze_early_layers(self):
        #parameter to log - frozen layers - conv1 , bn1 , layer1 , layer 2 
        # these are the early layers of resnet-50 they learn general 
        # lower level - features (edges , textures , basic shapes) that are already well trained from the ImgeNet and dont need to change for our task 
        # keep them fixed ("frozen") and only let layer 3 , layer 4 and out fc head adapt real / fake data 
        for name , param in self.model.named_parameters():
            if name.startswith(("conv1 " , "bn1" , "layer1" , "layer2")):
                param.requires_grad = False

                #requires grad = false - tells pytorch dont change gradients for this parameter and dont update it duitng optimiser.step()

    def trainable_parameters(self):
        #helper : returns only the paramters that will actually be updated during the training (NOT FROZEN ONES )
        #we will pass this to the optimiser rather than model.parameters() so - memory bach jaaye rather than tracking the gradients for frozen ones 
        return [p for p in self.model.parameters() if p.requires_grad]
    
    def forward(self, x):
        return self.model(x)

                      
        

