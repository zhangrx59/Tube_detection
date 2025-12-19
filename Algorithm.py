from ultralytics import YOLO
import pdb
import matplotlib.pyplot as plt
import numpy as np
from typing import Union, Optional
import torch.nn.functional as F
import torch
import pandas as pd
import cv2
import os

def main(model,path,file_name):
    results = model(path)
    orig_img = results[0].orig_img
    mask_item=0
    for result in results:
        masks = result.masks
        mask_shape=masks.data.shape[1:3]
        # for item,masks_data in enumerate(masks.data):
        #     visualize_image_tensor(torch.unsqueeze(torch.unsqueeze(masks_data,dim=0),dim=0),file_name='mask'+str(item))
        useful_point_list = masks.data
        for useful_point in useful_point_list:
            pass
            x = extra_edge_x(useful_point)
            x = torch.where(x < 0.9, torch.zeros_like(x), x)
            y = extra_edge_y(useful_point)
            y = torch.where(y < 0.9, torch.zeros_like(y), y)

            y_index = torch.nonzero(torch.squeeze(y))
            y_index = torch.squeeze(y_index)
            y_index = torch.sort(y_index[:, 1]).values
            y_range = [
                y_index[int(len(y_index) * 0.11)].item(),
                y_index[int(len(y_index) * 0.89)].item(),
            ]

            # visualize_image_tensor(x,file_name='x'+str(mask_item))
            # visualize_image_tensor(y,file_name='y'+str(mask_item))
            x_line = torch.nonzero(torch.squeeze(x))
            x_line=x_line.cpu().numpy()
            x_line=x_line[(x_line[:, 1] >= y_range[0]) & (x_line[:, 1] <= y_range[1])]
            

            x_y = x_line[:, 0]
            x_x = x_line[:, 1]
            coef = np.polyfit(x_x,x_y, 1)

            # draw_curve(coef=coef,x=x_x)
            draw_finnal_pic(img=orig_img,coef=coef,x_x=x_x,mask_shape=mask_shape,file_name=file_name)

            # pdb.set_trace()
            mask_item+=1

    pass


def extra_edge_x(tensor):
    tensor = torch.unsqueeze(tensor, dim=0)
    tensor = torch.unsqueeze(tensor, dim=0)
    kernels = torch.tensor([[[[0, -1], [0, 1]]]], dtype=torch.float32).to(tensor.device)
    tensor = F.conv2d(tensor, kernels, stride=[1, 1], padding=1)
    return tensor


def extra_edge_y(tensor):
    tensor = torch.unsqueeze(tensor, dim=0)
    tensor = torch.unsqueeze(tensor, dim=0)
    kernels = torch.tensor([[[[1, 1], [-1, -1]]]], dtype=torch.float32).to(tensor.device)
    tensor = F.conv2d(tensor, kernels, stride=[1, 1], padding=1)
    return tensor


def visualize_image_tensor(
    tensor: Union["torch.Tensor", "tensorflow.Tensor", np.ndarray],
    title: Optional[str] = "Tensor Visualization",
    figsize: tuple = (6, 6),
    normalize: bool = True,
    channel_first: Optional[bool] = None,
    file_name='curve',
) -> None:
    """
    可视化图像Tensor

    支持PyTorch (C,H,W)、TensorFlow (H,W,C)、NumPy数组等多种格式，
    自动处理不同通道顺序、归一化值和批量输入。

    参数:
    tensor: 输入图像张量，支持4D(批量)、3D(单图像)或2D(灰度图)
    title: 图像标题（可选）
    figsize: 图像显示尺寸（宽，高）
    normalize: 是否自动将值域缩放到[0,1]
    channel_first: 明确指定通道顺序(True为C,H,W，False为H,W,C)，不指定时自动检测
    """
    try:
        # 尝试导入PyTorch
        import torch

        is_torch = isinstance(tensor, torch.Tensor)
    except ImportError:
        is_torch = False

    # 转换Tensor为NumPy数组
    if is_torch:
        # 分离计算图并移动到CPU
        tensor = tensor.detach().cpu()

        # 处理不同版本的PyTorch tensor转换
        if hasattr(tensor, "numpy"):
            arr = tensor.numpy()
        else:
            arr = tensor.data.numpy()
    else:
        # TensorFlow或NumPy数组
        if hasattr(tensor, "numpy"):
            arr = tensor.numpy()
        else:
            arr = np.asarray(tensor)

    # 自动检测通道顺序
    if channel_first is None:
        if arr.ndim == 4:
            # 检查最常见的形状：[B, C, H, W] 或 [B, H, W, C]
            if arr.shape[1] <= 4:  # 通道数小于4
                channel_first = True
            else:
                channel_first = False
        elif arr.ndim == 3:
            # 检查最常见的形状：[C, H, W] 或 [H, W, C]
            if arr.shape[0] <= 4:  # 通道数小于4
                channel_first = True
            else:
                channel_first = False

    # 处理批量输入（仅显示第一张）
    if arr.ndim == 4:
        if channel_first:
            arr = arr[0]  # 选择批次中第一张 [C, H, W]
        else:
            arr = arr[0]  # 选择批次中第一张 [H, W, C]

    # 调整通道顺序 (PyTorch格式转为matplotlib格式)
    if channel_first and arr.ndim == 3:
        arr = np.transpose(arr, (1, 2, 0))  # [C, H, W] → [H, W, C]

    # 处理单通道图像格式
    if arr.ndim == 2:
        arr = np.expand_dims(arr, axis=-1)  # [H, W] → [H, W, 1]

    # 归一化处理
    if normalize:
        if arr.dtype == np.uint8:
            arr = arr.astype(np.float32) / 255.0
        else:
            # 自动检测数据范围
            min_val = np.min(arr)
            max_val = np.max(arr)

            if max_val > 1.0 or min_val < 0.0:
                arr = (arr - min_val) / (max_val - min_val)
            elif min_val < 0:  # 负值情况 [-1,1]范围
                arr = (arr + 1) / 2

    # 确保值在[0,1]范围内
    arr = np.clip(arr, 0.0, 1.0)

    # 处理RGBA图像
    if arr.shape[-1] == 4:
        alpha = arr[..., 3:]
        arr = arr[..., :3]  # 只取RGB显示

    # 创建可视化
    plt.figure(figsize=figsize)

    if arr.shape[-1] == 1:  # 灰度图
        plt.imshow(arr[:, :, 0], cmap="gray", vmin=0, vmax=1)
    elif arr.shape[-1] in [3, 4]:  # RGB或RGBA
        plt.imshow(arr, vmin=0, vmax=1)
    else:
        raise ValueError(f"Unsupported tensor format with {arr.shape[-1]} channels")

    plt.title(title)
    plt.axis("off")  # 关闭坐标轴
    plt.colorbar(label="Pixel Value")
    plt.tight_layout()
    plt.savefig(file_name+".png")
    plt.clf()
    # 返回用于调试的信息


def tensor_to_excel(tensor, filename, sheet_name="Sheet1", index=False, header=False):
    """
    将二维Tensor保存为Excel文件

    参数:
    tensor -- 二维Tensor (PyTorch/TensorFlow) 或 NumPy数组
    filename -- 输出Excel文件名 (e.g., 'data.xlsx')
    sheet_name -- 工作表名称 (默认: 'Sheet1')
    index -- 是否保存索引列 (默认: False)
    header -- 是否保存列标题 (默认: False)
    """
    # 框架兼容性处理
    if "torch" in str(type(tensor)):
        # PyTorch Tensor处理 [6,7](@ref)
        if tensor.is_cuda:
            tensor = tensor.cpu()  # GPU数据转到CPU
        array = tensor.numpy()

    elif "tensorflow" in str(type(tensor)):
        # TensorFlow Tensor处理 [1,9](@ref)
        array = tensor.numpy()

    else:
        # 直接处理NumPy数组
        array = tensor

    # 维度验证
    if array.ndim != 2:
        raise ValueError("输入必须是二维Tensor或数组")

    # 创建DataFrame并保存
    df = pd.DataFrame(array)
    df.to_excel(filename, sheet_name=sheet_name, index=index, header=header)
    print(f"成功保存到 {filename} 的工作表 [{sheet_name}]")


def draw_finnal_pic(coef,x_x,img,mask_shape,file_name):
    pass
    z=np.polyval(coef,x_x)

    img_shape=np.array(img.shape[0:2])
    mask_shape=np.array(mask_shape)
    scale_rate=img_shape/mask_shape


    plt.imshow(img)
    
    plt.plot(x_x*scale_rate[1], z*scale_rate[0])

    plt.savefig('/home/tuchan/桌面/code/00-Reproduction/result/'+file_name+'.png')

def list_image_files(folder_path, image_exts={'.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff'}):
    """
    遍历文件夹中的所有图像文件
    :param folder_path: 要遍历的文件夹路径
    :param image_exts: 支持的图像扩展名集合
    :return: 图像文件路径列表
    """
    image_files = []
    for filename in os.listdir(folder_path):
        if os.path.splitext(filename)[1].lower() in image_exts:
            image_files.append(os.path.join(folder_path, filename))
    return image_files


   
def draw_curve(coef,x):
    z=np.polyval(coef,x)
    plt.plot(x, z)
    plt.savefig('curve.png')
if __name__ == "__main__":
    model = YOLO("/home/tuchan/桌面/code/00-Reproduction/best.pt")
    # 示例
    folder = "/home/tuchan/桌面/code/00-Reproduction/Frame"
    images = list_image_files(folder)
    for img_path in images:
        file_name = os.path.basename(img_path)
        file_name=os.path.splitext(file_name)[0]
        main(model ,img_path,file_name)
        plt.cla()