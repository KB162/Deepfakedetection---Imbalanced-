'''scan folders and build the path,label list'''
import os
from pathlib import Path 
from torchvision import transforms 


from torch.utils.data import Dataset #dataset is pytorchs baseclass we inherit from
from PIL import Image
import torch 

REAL_LABEL = 1
FAKE_LABEL = 0

def build_eval_transform():
    """simple transforms : resize , convert to tensor , normalise used for val/test - no augmentation"""
    return transforms.Compose([
        transforms.Resize((224,224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485 , 0.456 , 0.406] , std = [0.229 , 0.224 , 0.225]),
    ])

def build_train_transforms():
    """returns two sperate transforms pipelines : one for real with a more agressive augmentation since its minority class
    one for the fake images - milder augmentation"""
    real_transform = transforms.Compose([
        transforms.Resize((256, 256)), #resize to 256,256
        transforms.RandomCrop((224, 224)), #then randomly cropped 
        transforms.RandomHorizontalFlip(p=0.5), #mirrors the image 
        transforms.RandomRotation(15), #rorates by 15 degrees 
        transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.3, hue=0.05), #randomly we will shift the brightness and everything 
        transforms.ToTensor(), #converts the images to ml learning formats
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    fake_transform = transforms.Compose([
        transforms.Resize((256, 256)),
        transforms.RandomCrop((224, 224)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.ColorJitter(brightness=0.15, contrast=0.15),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    return real_transform , fake_transform




class CelebDFDataset(Dataset): 
    def __init__(self , root , real_transform=None, fake_transform=None):#in __init__ we walk through real and fake subfolders for every image files we find 
        #we store the tuple (full_path , label)
        """
        root : path to a split folder eg - data/celebdf_frames/train
        expected to contain 'real/' and 'fake/' subfolder 
        """
        self.root = Path(root)
        self.samples = []

        for folder_name , label in [("real" , REAL_LABEL) , ("fake" , FAKE_LABEL)]:
            folder = self.root / folder_name
            if not folder.exists():
                continue
            for fname in sorted(os.listdir(folder)):
                if fname.lower().endswith((".jpg" , ".jpeg" , ".png")):
                    self.samples.append((str(folder / fname), label))

        print(f"loaded {len(self.samples)} samples frim {root}")

        default = build_eval_transform()
        self.real_transform = real_transform or default
        self.fake_transform = fake_transform or default

    def __len__(self):
        return len(self.samples)    
    
    def __getitem__(self , idx): 
        path , label = self.samples[idx] #we look up for path and lable for this indices
        image = Image.open(path).convert("RGB") #convert the image to rgb format  as some imges may be grayscale 

        transform = self.real_transform if label == REAL_LABEL else self.fake_transform #transform the image acc to label
        image = transform(image)

        return image , torch.tensor(label , dtype = torch.long) #return the transformed image as tensor + label
    
#we will basically get image shape : torch.size[3,224,224]  - 3 is the colour channels and 224 X 224 is the pixels and min max from -2 to +2 after normalization        