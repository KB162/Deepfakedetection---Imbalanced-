import os 
import random 
import shutil
from pathlib import Path 

import cv2

def extract_middle_frame(video_path: str , out_path: str) -> bool:
    """opens a video grabs the middle frame and saves it as an image"""
    cap = cv2.VideoCapture(video_path) # opens the videofile like a book
    if not cap.isOpened():
        return False 

    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) #tells us how many frames the video has 
    middle_idx = max(frame_count // 2, 0)  #take the middle index 
    cap.set(cv2.CAP_PROP_POS_FRAMES, middle_idx)
    ret, frame = cap.read()#grabs the frames as image (a numpy array)
    cap.release()

    if not ret:
        return False
    cv2.imwrite(out_path , frame) #saves it to a disk as .jpg
    return True 

def collect_videos(root: str , subdirs: list) -> list:
    """gathers all .mp4 paths from the given subfolders"""
    '''basically walks through the folder names you give it and gathers .mp4 path into one list'''
    videos = []
    for sub in subdirs:
        folder = os.path.join(root , sub)
        if not os.path.isdir(folder):
            continue
        for fname in os.listdir(folder):
            if fname.lower().endswith(".mp4"):
                videos.append(os.path.join(folder, fname))
    return videos 

def split_videos(videos : list , train_frac = 0.7 , val_frac = 0.2 , seed = 42) -> dict:
    """shuffle and splits the list of video paths into train / val / test"""
    """shuffles that list using seed = 42 so the split is reproducible - same split everytime we run it  and slices it into the three chunks """
    random.seed(seed)
    videos = list(videos)
    random.shuffle(videos)

    n = len(videos)
    n_train = int(n * train_frac)
    n_val = int(n * val_frac)

    return{
        "train": videos[:n_train],
         "val" : videos[n_train :n_train + n_val],
         "test": videos[n_train + n_val : ],
    }            

'''extract the middle frame of each video in video_paths and save it 
into the out_root / split_name / class_name'''
"""prints the progress very 50 videos so that we can see its working """
def process_split(video_paths : list , out_root: str , split_name : str , class_name : str):
    out_dir = os.path.join(out_root , split_name , class_name)
    os.makedirs(out_dir , exist_ok =True)

    success_count = 0
    fail_count = 0

    for i, video_path in enumerate(video_paths):
        video_name = os.path.splitext(os.path.basename(video_path))[0]
        out_path = os.path.join(out_dir, f"{video_name}.jpg")

        success = extract_middle_frame(video_path, out_path)
        if success:
            success_count += 1
        else:
            fail_count += 1

        if (i + 1) % 50 == 0:
            print(f"  [{split_name}/{class_name}] {i + 1}/{len(video_paths)} processed...")

    print(f"[{split_name}/{class_name}] Done. Success: {success_count}, Failed: {fail_count}")
    return success_count, fail_count

''''basically connects the collect -> split ->extract for both the fake and the real videos '''
def main():
    celebdf_root = "celeb-DF"
    output_root = "data/celebdf_frames"

    real_subdirs = ["celeb-real" , "Youtube-real"]
    fake_subdirs = ["celeb-synthesis"]

    print("collecting video paths ")
    real_videos = collect_videos(celebdf_root , real_subdirs)
    fake_videos = collect_videos(celebdf_root , fake_subdirs)
    print(f"Found {len(real_videos)} real videos, {len(fake_videos)} fake videos")

    print("\nSplitting into train/val/test...")
    real_split = split_videos(real_videos)
    fake_split = split_videos(fake_videos)

    print("\nExtracting frames...")
    for split_name in ["train", "val", "test"]:
        process_split(real_split[split_name], output_root, split_name, "real")
        process_split(fake_split[split_name], output_root, split_name, "fake")

    print("\nAll done! Dataset ready at:", output_root)


if __name__ == "__main__":
    main()
    