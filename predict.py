from ultralytics import YOLO

# Load a model
model = YOLO("best.pt")
model('/home/tuchan/桌面/code/00-Reproduction/output_video.mp4',save=True,save_frames=True,show_labels=False,show_boxes=False)