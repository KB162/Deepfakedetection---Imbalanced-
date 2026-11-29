"""
YOLOv11 classification baseline
Trained and evaluated sep from out resnet-50 purely on comparision baseline 
its not a part of ensemble, ultranalytics , handles the training loop internally 
"""

from  ultralytics import YOLO

#parameter to lof : base model = yolo11n -cls fastest - classification variant 

# test on -  both yolo11n-cls (nano) and yolo11s-cls (small).
# We start with nano since it's lightest  we can
# try yolo11s-cls afterward for comparison if this works well.

#this line downloads the pretrained YOLOv11 nano classification 
#weights the first time (similar to resnet weights were downloaded earlier - pretrained on imagenet)

model = YOLO("yolo11n-cls.pt")

#parameter to log : epoch - 30
EPOCHS = 10

#image size 224 --
#matches out resnet input size for a fairer compairision and 

IMGSZ = 224

BATCH_SIZE = 8 #batchsize = 8 same reason as resnet - staying with 8gb memory
DEVICE = "mps" #ultraalytics supports the apples mps backend directly so

#train
# data: points to our existing folder - Ultralytics auto-detects the
# train/val/test + class-subfolder structure, no config file needed
# for classification tasks (unlike YOLO's detection tasks, which
# need a .yaml file).

results = model.train(
    data = "data/celebdf_frames",
    epochs = EPOCHS ,
    imgsz = IMGSZ,
    batch = BATCH_SIZE,
    device = DEVICE ,
    project = "yolo_runs",  #this is jaha results get saved
    name = "deepfake_yolo11n",  #subfolder name for this run

    hsv_h=0.0,          # hue shift
    hsv_s=0.0,          # saturation shift
    hsv_v=0.0,          # brightness shift
    degrees=0.0,        # rotation
    translate=0.0,      # translation
    scale=0.0,          # scaling
    shear=0.0,          # shear
    perspective=0.0,    # perspective warp
    flipud=0.0,         # vertical flip probability
    fliplr=0.0,         # horizontal flip probability
    mosaic=0.0,         # mosaic augmentation
    mixup=0.0,          # mixup augmentation
    erasing=0.0,        # random erasing
    auto_augment=None,  # disables policy-based auto-augment (e.g. randaugment)
)

print(results)