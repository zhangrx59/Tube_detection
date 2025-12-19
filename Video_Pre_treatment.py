import cv2
import os


def avi_to_frames_every_10(video_folder, output_folder):
    os.makedirs(output_folder, exist_ok=True)

    for filename in os.listdir(video_folder):
        if filename.lower().endswith(".avi"):  # 处理所有.avi文件
            video_path = os.path.join(video_folder, filename)
            video_name = os.path.splitext(filename)[0]

            # 为每个视频创建一个单独的输出子文件夹
            video_output_dir = os.path.join(output_folder, video_name)
            os.makedirs(video_output_dir, exist_ok=True)

            cap = cv2.VideoCapture(video_path)
            frame_count = 0
            saved_count = 0

            while True:
                ret, frame = cap.read()
                if not ret:
                    break

                # 每隔10帧保存一次
                if frame_count % 10 == 0:
                    frame_filename = f"frame_{frame_count:05d}.jpg"
                    frame_path = os.path.join(video_output_dir, frame_filename)
                    cv2.imwrite(frame_path, frame)
                    saved_count += 1

                frame_count += 1

            cap.release()
            print(f"视频 {filename} 处理完成，共提取 {saved_count} 帧。")


if __name__ == "__main__":
    video_folder = "/media/tuchan/D27AA23E7AA21F6B/02-Reproduction_Data/MV-CU060/新建文件夹"  # 👉 修改为你的.avi文件夹路径
    output_folder = "/media/tuchan/D27AA23E7AA21F6B/02-Reproduction_Data/Pic"  # 👉 修改为输出图片保存路径
    avi_to_frames_every_10(video_folder, output_folder)
