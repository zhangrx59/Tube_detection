import cv2
import os
import cv2
import os
from pathlib import Path

def extract_frames_from_mp4(video_path, output_dir, interval=1):
    """
    从 MP4 视频中按指定间隔提取图像帧

    :param video_path: 输入视频路径（.mp4 文件）
    :param output_dir: 图像输出文件夹
    :param interval: 每隔多少帧提取一帧，默认为 1（每帧都提取）
    """
    # 创建输出文件夹
    os.makedirs(output_dir, exist_ok=True)

    # 打开视频文件
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"无法打开视频文件: {video_path}")
        return

    frame_count = 0
    saved_count = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break  # 视频结束

        if frame_count % interval == 0:
            img_name = os.path.join(output_dir, f"frame_{frame_count:05d}.jpg")
            cv2.imwrite(img_name, frame)
            saved_count += 1

        frame_count += 1

    cap.release()
    print(f"提取完成，总共保存了 {saved_count} 张图像。")

def images_to_video(image_folder, output_video_path, fps=30):
    """
    将一个文件夹中的图像按文件名顺序合成为视频

    :param image_folder: 图像文件夹路径
    :param output_video_path: 输出视频路径（如 output.mp4）
    :param fps: 视频帧率（默认30）
    """
    image_folder = Path(image_folder)
    image_files = sorted([f for f in image_folder.iterdir() if f.suffix.lower() in ['.jpg', '.png', '.jpeg']])

    if not image_files:
        print("图像文件夹中没有图像！")
        return

    # 读取第一张图像确定宽高
    first_frame = cv2.imread(str(image_files[0]))
    height, width, _ = first_frame.shape

    # 定义视频编码器和输出对象
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')  # 'mp4v' 是适用于 .mp4 文件的编码格式
    out = cv2.VideoWriter(str(output_video_path), fourcc, fps, (width, height))

    for img_path in image_files:
        frame = cv2.imread(str(img_path))
        if frame is None:
            print(f"警告：无法读取图像 {img_path}，跳过。")
            continue
        out.write(frame)

    out.release()
    print(f"视频保存完成: {output_video_path}")

if __name__=='__main__':
    # # 示例用法
    # video_file = "/home/tuchan/桌面/code/00-Reproduction/output_video.mp4"           # 你的视频路径
    # output_folder = "/home/tuchan/桌面/code/00-Reproduction/Frame"      # 输出图像文件夹
    # frame_interval = 1                  # 每隔10帧提取一张

    # extract_frames_from_mp4(video_file, output_folder, frame_interval)
    image_folder='/home/tuchan/桌面/code/00-Reproduction/result'
    output_video_path='./temp.mp4'
    fps=30
    images_to_video(image_folder,output_video_path,fps)