"""
face cropped version of the dataset - 

"""
import os
import sys
sys.path.append("src")

import cv2

from preprocess import collect_videos , split_videos

CELEBDF_ROOT = "celeb-DF"
OUTPUT_ROOT = "data/celebdf_faces"

MARGIN = 0.3 #extra context arounf the face box (30% of its size each side)
DETECT_MAX_SIDE = 640 #shrink large frames to this sizze for detecttion (speed)

detector = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")

def crop_face(frame):
    """Return (square crop , True) if a face found else (center crop , False)"""
    h, w = frame.shape[:2]
    scale = min(1.0 , DETECT_MAX_SIDE / max(h,w))
    small = cv2.resize(frame , (int(w * scale) , int(h * scale))) if scale < 1.0 else frame
    gray = cv2.cvtColor(small , cv2.COLOR_BGR2GRAY)
    faces = detector.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(60, 60))
    
    if len(faces) == 0:
        side = min(h , w) #fallback centered square so we never lose a sample 
        y0 , x0 = (h - side) // 2 , (w - side) // 2 
        return frame[y0:y0 + side , x0:x0 + side] , False

    x , y , fw , fh = max(faces , key=lambda b : b[2] * b[3])   
    x , y , fw , fh = [int(v/scale) for v in (x,y,fw,fh)]
    side = min(int(max(fw, fh) * (1+ 2 * MARGIN)) , h, w)
    cx , cy = x + fw // 2 , y + fh // 2 
    x0 = min(max(cx- side // 2 , 0) , w - side)
    y0 = min(max(cy - side // 2 , 0) , h - side)

    return frame[y0:y0 + side , x0 : x0+ side] , True


def read_middle_frame(path):
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        return None
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.set(cv2.CAP_PROP_POS_FRAMES, max(n // 2, 0))
    ok, frame = cap.read()
    cap.release()
    return frame if ok else None

    
def main():
    real_videos = collect_videos(CELEBDF_ROOT, ["celeb-real", "YouTube-real"])
    fake_videos = collect_videos(CELEBDF_ROOT, ["celeb-synthesis"])
    splits = {"real": split_videos(real_videos), "fake": split_videos(fake_videos)}

    for cls, split_dict in splits.items():
        for split_name, videos in split_dict.items():
            out_dir = os.path.join(OUTPUT_ROOT, split_name, cls)
            os.makedirs(out_dir, exist_ok=True)
            found = fallback = failed = 0
            for i, path in enumerate(videos):
                frame = read_middle_frame(path)
                if frame is None:
                    failed += 1
                    continue
                crop, ok = crop_face(frame)
                found += ok
                fallback += (not ok)
                name = os.path.splitext(os.path.basename(path))[0]
                cv2.imwrite(os.path.join(out_dir, f"{name}.jpg"), crop)
                if (i + 1) % 100 == 0:
                    print(f"  [{split_name}/{cls}] {i + 1}/{len(videos)}")
            print(f"[{split_name}/{cls}] done. face found: {found}, fallback crop: {fallback}, failed: {failed}")


if __name__ == "__main__":
    main()

