import json
import os

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import tv_tensors
from torchvision.transforms.functional import to_tensor, resize, InterpolationMode
from torchvision.transforms.functional import hflip
import torchvision.transforms.v2 as T

# 残肢三分类
INTACT, DIST_MISS, PROX_MISS, IGNORE = 0, 1, 2, -1

# COCO关键点索引
KP_IDX = {
    'l_arm': {'sh':5, 'el':7, 'wr':9},
    'r_arm': {'sh':6, 'el':8, 'wr':10},
    'l_leg': {'hip':11, 'kn':13, 'an':15},
    'r_leg': {'hip':12, 'kn':14, 'an':16},
}

RES_IDX = {
    # 手臂：above_elbow=近端缺失（proximal），below_elbow=远端缺失（distal）
    'l_arm': {'above_elbow':17, 'below_elbow':19},
    'r_arm': {'above_elbow':18, 'below_elbow':20},
    # 腿：above_knee=近端缺失，below_knee=远端缺失
    'l_leg': {'above_knee':21,  'below_knee':23},
    'r_leg': {'above_knee':22,  'below_knee':24},
}

def get_kp(kpts, idx: int):
    """
    返回第 idx 个关键点的 (x, y, v)
    - 若 kpts 是长度=75 的一维序列：取 kpts[idx*3 : idx*3+3]
    - 若 kpts 是形状 [25,3] 的二维数组：取 kpts[idx]
    - 否则返回 None
    """
    if kpts is None:
        return None
    # numpy / list / tuple 统一视作 array
    arr = np.asarray(kpts)
    if arr.ndim == 1:
        base = idx * 3
        if base + 2 >= arr.size:
            return None
        return (arr[base], arr[base + 1], arr[base + 2])
    elif arr.ndim == 2 and arr.shape[1] >= 3 and idx < arr.shape[0]:
        return (arr[idx, 0], arr[idx, 1], arr[idx, 2])
    else:
        return None

def vis_of(kpts, idx: int, thr: int = 1) -> bool:
    """返回第 idx 个关键点是否“可见/存在”"""
    kp = get_kp(kpts, idx)
    if kp is None:
        return False
    v = kp[2]
    return (v is not None) and (v >= thr)


def gen_arm_label(limb: str, kpts, vis_thr: int = 1) -> int:
    """
    limb: 'l_arm' / 'r_arm'
    规则：
      above_elbow 可见 -> PROX_MISS
      below_elbow 可见 -> DIST_MISS
      都不可见     -> INTACT
    冲突时（极少见）优先 PROX_MISS
    """
    res = RES_IDX[limb]
    above = vis_of(kpts, res['above_elbow'], thr=vis_thr)
    below = vis_of(kpts, res['below_elbow'], thr=vis_thr)
    if above:
        return PROX_MISS
    if below:
        return DIST_MISS
    return INTACT


def gen_leg_label(limb: str, kpts, vis_thr: int = 1) -> int:
    """
    limb: 'l_leg' / 'r_leg'
    规则：
      above_knee 可见 -> PROX_MISS
      below_knee 可见 -> DIST_MISS
      都不可见       -> INTACT
    冲突时优先 PROX_MISS
    """
    res = RES_IDX[limb]
    above = vis_of(kpts, res['above_knee'], thr=vis_thr)
    below = vis_of(kpts, res['below_knee'], thr=vis_thr)
    if above:
        return PROX_MISS
    if below:
        return DIST_MISS
    return INTACT


class LDPosePersons(Dataset):
    """
    将一张图里的所有人体实例拆成若干 ROI 样本：
    返回：
      image: Tensor [3,H,W] （整图，用于提特征）
      boxes: Tensor [N,4]   （图中所有人 xyxy）
      limb_labels: Tensor [N,4]
      limb_valid:  Tensor [N,4]
      file_name: str
    """
    def __init__(self, coco_json:str, img_dir:str, img_size:int=640, vis_thr:int=1, flip_prob=0.5):
        super().__init__()
        self.img_dir = img_dir
        self.img_size = img_size
        self.vis_thr = vis_thr
        self.flip_prob = flip_prob
        self.transform = T.Compose([
            # 1. 随机缩放、平移、旋转（几何增强）
            T.RandomAffine(
                degrees=10,  # 小角度旋转 ±10°
                translate=(0.1, 0.1),  # 平移比例
                scale=(0.8, 1.2),  # 缩放范围
                shear=None,
                interpolation=InterpolationMode.BILINEAR
            ),
            # 3. 颜色扰动（亮度/对比度/饱和度/色相）
            T.ColorJitter(
                brightness=0.3, contrast=0.3, saturation=0.3, hue=0.05
            ),
            # 4. 随机灰度化（偶尔让模型学到亮度不敏感）
            T.RandomGrayscale(p=0.1),
            # 5. 随机高斯模糊（模拟成像模糊）
            T.RandomApply([
                T.GaussianBlur(kernel_size=(3, 3), sigma=(0.1, 1.5))
            ], p=0.2),

        ])

        with open(coco_json, 'r') as f:
            coco = json.load(f)
        self.images = {im['id']: im for im in coco['images']}
        # 只保留 person
        anns_by_img = {}
        for ann in coco['annotations']:
            if ann.get('category_id',1) != 1:  # 1=person
                continue
            anns_by_img.setdefault(ann['image_id'], []).append(ann)
        self.items = []
        for img_id, im in self.images.items():
            insts = anns_by_img.get(img_id, [])
            if len(insts)==0:  # 允许无人体图像（可选）
                continue
            self.items.append((im, insts))

    def __len__(self): return len(self.items)

    def __getitem__(self, idx):
        im, insts = self.items[idx]
        path = os.path.join(self.img_dir, im['file_name'])
        img = Image.open(path).convert('RGB')
        w0, h0 = img.size

        boxes_xyxy = []
        kpts_all_v = []  # 只存 visibility 通道 (N, K, 1)
        for ann in insts:
            x, y, w, h = ann['bbox']
            boxes_xyxy.append([x, y, x + w, y + h])

            kpts = np.array(ann['keypoints'], dtype=np.float32).reshape(-1, 3)
            kpts_all_v.append(kpts[:, 2:3])  # 仅保留 v

        boxes_xyxy = np.array(boxes_xyxy, dtype=np.float32) if boxes_xyxy else np.zeros((0, 4), np.float32)
        boxes_tv = tv_tensors.BoundingBoxes(
            torch.from_numpy(boxes_xyxy),
            format=tv_tensors.BoundingBoxFormat.XYXY,
            canvas_size=(h0, w0)
        )

        # 一次性对 (img, boxes, keypoints) 做同样的几何/颜色增强
        img_aug, boxes_aug = self.transform(img, boxes_tv)

        w1, h1 = img_aug.size

        flip = np.random.rand() < self.flip_prob
        if flip and boxes_aug.numel() > 0:
            img_aug = hflip(img_aug)
            boxes_aug = boxes_aug.clone()
            boxes_aug[:, [0, 2]] = w1 - boxes_aug[:, [2, 0]]  # 翻转bbox
        # letterbox 到正方形

        scale = min(self.img_size / w1, self.img_size / h1)
        nw, nh = int(round(w1 * scale)), int(round(h1 * scale))
        resized = resize(img_aug, [nh, nw])  # F.resize
        canvas = Image.new('RGB', (self.img_size, self.img_size), (114, 114, 114))
        dx, dy = (self.img_size - nw) // 2, (self.img_size - nh) // 2
        canvas.paste(resized, (dx, dy))
        img_t = to_tensor(canvas)

        # bbox: 先取增强后的，再按 letterbox 仿射
        boxes_aug_xyxy = boxes_aug.as_subclass(torch.Tensor).float()  # [N,4]
        if boxes_aug_xyxy.numel() > 0:
            boxes_aug_xyxy[:, [0, 2]] = boxes_aug_xyxy[:, [0, 2]] * scale + dx
            boxes_aug_xyxy[:, [1, 3]] = boxes_aug_xyxy[:, [1, 3]] * scale + dy
            # 裁剪在画布内，避免数值异常
            boxes_aug_xyxy[:, 0::2] = boxes_aug_xyxy[:, 0::2].clamp(0, self.img_size - 1)
            boxes_aug_xyxy[:, 1::2] = boxes_aug_xyxy[:, 1::2].clamp(0, self.img_size - 1)

        limb_labels, limb_valid = [], []
        for v_single in kpts_all_v:
            dummy = np.zeros((max(25, v_single.shape[0]), 3), dtype=np.float32)
            dummy[:v_single.shape[0], 2:3] = v_single

            la = gen_arm_label('l_arm', dummy, self.vis_thr)
            ra = gen_arm_label('r_arm', dummy, self.vis_thr)
            ll = gen_leg_label('l_leg', dummy, self.vis_thr)
            rl = gen_leg_label('r_leg', dummy, self.vis_thr)

            if flip:
                la, ra = ra, la
                ll, rl = rl, ll

            labels = np.array([la, ra, ll, rl], dtype=np.int64)
            valid  = (labels != IGNORE).astype(np.float32)

            limb_labels.append(labels); limb_valid.append(valid)

        boxes_out = boxes_aug_xyxy if boxes_aug_xyxy.numel() > 0 else torch.zeros((0,4), dtype=torch.float32)
        limb_labels = torch.tensor(limb_labels, dtype=torch.long)
        limb_valid  = torch.tensor(limb_valid, dtype=torch.float32)
        return {'image': img_t, 'boxes': boxes_out, 'limb_labels': limb_labels,
                'limb_valid': limb_valid, 'file_name': im['file_name']}

from torchvision import tv_tensors
from torchvision.transforms.functional import hflip

class COCOPersonsIntact(Dataset):
    def __init__(self, coco_json:str, img_dir:str, img_size:int=640,
                 flip_prob:float=0.5):
        super().__init__()
        self.img_dir = img_dir
        self.img_size = img_size
        self.flip_prob = flip_prob

        # 与 LDPosePersons 相同风格的增强（不含水平翻转，翻转自己控制）
        self.transform = T.Compose([
            T.RandomAffine(
                degrees=10, translate=(0.1, 0.1), scale=(0.8, 1.2),
                interpolation=InterpolationMode.BILINEAR
            ),
            T.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.3, hue=0.05),
            T.RandomGrayscale(p=0.1),
            T.RandomApply([T.GaussianBlur(kernel_size=(3, 3), sigma=(0.1, 1.5))], p=0.2),
        ])

        with open(coco_json, 'r') as f:
            coco = json.load(f)
        self.images = {im['id']: im for im in coco['images']}
        anns_by_img = {}
        for ann in coco['annotations']:
            if ann.get('category_id', 1) != 1:
                continue
            anns_by_img.setdefault(ann['image_id'], []).append(ann)

        self.items = []
        for img_id, im in self.images.items():
            insts = anns_by_img.get(img_id, [])
            if len(insts) == 0:
                continue
            self.items.append((im, insts))

    def __len__(self): return 20000

    def __getitem__(self, idx):
        im, insts = self.items[idx]
        path = os.path.join(self.img_dir, im['file_name'])
        img = Image.open(path).convert('RGB')
        w0, h0 = img.size

        # 原始 bbox
        boxes_xyxy = []
        for ann in insts:
            x, y, w, h = ann['bbox']
            boxes_xyxy.append([x, y, x + w, y + h])
        boxes_xyxy = np.array(boxes_xyxy, dtype=np.float32) if boxes_xyxy else np.zeros((0, 4), np.float32)
        boxes_tv = tv_tensors.BoundingBoxes(
            torch.from_numpy(boxes_xyxy),
            format=tv_tensors.BoundingBoxFormat.XYXY,
            canvas_size=(h0, w0)
        )

        # 几何+颜色增强（不含翻转）
        img_aug, boxes_aug = self.transform(img, boxes_tv)
        w1, h1 = img_aug.size

        # 手动水平翻转
        flip = np.random.rand() < self.flip_prob
        if flip and boxes_aug.numel() > 0:
            img_aug = hflip(img_aug)
            boxes_aug = boxes_aug.clone()
            boxes_aug[:, [0, 2]] = w1 - boxes_aug[:, [2, 0]]

        # letterbox
        scale = min(self.img_size / w1, self.img_size / h1)
        nw, nh = int(round(w1 * scale)), int(round(h1 * scale))
        resized = resize(img_aug, [nh, nw])
        canvas = Image.new('RGB', (self.img_size, self.img_size), (114, 114, 114))
        dx, dy = (self.img_size - nw) // 2, (self.img_size - nh) // 2
        canvas.paste(resized, (dx, dy))
        img_t = to_tensor(canvas)

        # 映射 bbox 到 letterbox 后坐标
        boxes_aug_xyxy = boxes_aug.as_subclass(torch.Tensor).float()
        if boxes_aug_xyxy.numel() > 0:
            boxes_aug_xyxy[:, [0, 2]] = boxes_aug_xyxy[:, [0, 2]] * scale + dx
            boxes_aug_xyxy[:, [1, 3]] = boxes_aug_xyxy[:, [1, 3]] * scale + dy
            boxes_aug_xyxy[:, 0::2] = boxes_aug_xyxy[:, 0::2].clamp(0, self.img_size - 1)
            boxes_aug_xyxy[:, 1::2] = boxes_aug_xyxy[:, 1::2].clamp(0, self.img_size - 1)
            # 最小宽高保障
            boxes_aug_xyxy[:, 2] = torch.maximum(boxes_aug_xyxy[:, 2], boxes_aug_xyxy[:, 0] + 1e-3)
            boxes_aug_xyxy[:, 3] = torch.maximum(boxes_aug_xyxy[:, 3], boxes_aug_xyxy[:, 1] + 1e-3)

        # 四肢标签：全 INTACT（0），valid=1
        N = boxes_aug_xyxy.shape[0] if boxes_aug_xyxy.numel() > 0 else 0
        limb_labels = torch.zeros((N, 4), dtype=torch.long)
        limb_valid  = torch.ones((N, 4), dtype=torch.float32)

        return {
            'image': img_t,
            'boxes': boxes_aug_xyxy if boxes_aug_xyxy.numel() > 0 else torch.zeros((0,4), dtype=torch.float32),
            'limb_labels': limb_labels,
            'limb_valid': limb_valid,
            'file_name': im['file_name']
        }
