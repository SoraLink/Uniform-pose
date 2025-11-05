import os
from typing import List


import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, ConcatDataset
from torchvision.ops import roi_align
from tqdm import tqdm

from ultralytics import YOLO
from ultralytics.nn.modules import Detect

from datasets import LDPosePersons, COCOPersonsIntact

NUM_LIMBS, NUM_CLASSES = 4, 3  # [l_arm, r_arm, l_leg, r_leg] × [3类]

# =========================
# 配置
# =========================
LD_ROOT = "/home/sora/Documents/uniform-pose/ldpose_final"    # 改成你的绝对路径
LD_TRAIN_JSON = os.path.join(LD_ROOT, "annotations/ldpose_train.json")
LD_VAL_JSON   = os.path.join(LD_ROOT, "annotations/ldpose_val.json")
LD_TRAIN_DIR  = os.path.join(LD_ROOT, "ldpose_train")
LD_VAL_DIR    = os.path.join(LD_ROOT, "ldpose_val")
COCO_ROOT = "/home/sora/Documents/uniform-pose/Uniform-pose"
COCO_DIR  = os.path.join(COCO_ROOT, "data/coco/train2017")
COCO_JSON = os.path.join(COCO_ROOT, "data/coco/annotations/person_keypoints_train2017.json")

IMG_SIZE = 640
BATCH_SIZE = 8
EPOCHS = 40
LR = 1e-4
WEIGHT_DECAY = 1e-4
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
FEATURE_STRIDE = 8   # 取 YOLO stride=8 的特征图 (P3)
UNFREEZE_YOLO_TAIL = False  # =True 时一并细调 YOLO 最后若干层

# =========================
# Dataset（COCO/LDPose）
# =========================

def collate_fn(batch):
    imgs = torch.stack([b['image'] for b in batch])
    boxes = [b['boxes'] for b in batch]
    limb_labels = [b['limb_labels'] for b in batch]
    limb_valid  = [b['limb_valid'] for b in batch]
    files = [b['file_name'] for b in batch]
    return {'image': imgs, 'boxes': boxes, 'limb_labels': limb_labels,
            'limb_valid': limb_valid, 'file_name': files}

# =========================
# 新的残肢 head
# =========================
class LimbPriorHead(nn.Module):
    """
    为每个 ROI 产生 4 个 limb-specific embedding：
      - 注意力分支 attn_conv 产生 [N, 4, S, S] 的空间注意力图（4 个 limb）
      - 每个 limb 用自己的注意力图对主干特征加权池化 -> h_limb: [N, 4, D]
      - 共享或独立分类头，对每个 limb 做 3 类分类 -> logits: [N, 4, 3]
    """
    def __init__(self, in_channels, out_dim=256, num_limbs=4, num_classes=3, roi_size=7,
                 shared_classifier=True):
        super().__init__()
        self.num_limbs = num_limbs
        self.num_classes = num_classes
        self.roi_size = roi_size
        self.out_dim = out_dim
        self.shared_classifier = shared_classifier

        # 主干特征提炼
        self.conv = nn.Conv2d(in_channels, out_dim, kernel_size=3, padding=1)
        self.gn   = nn.GroupNorm(32, out_dim)
        self.relu = nn.ReLU(inplace=True)

        # 空间注意力：一次性产出 L 张注意力图（L=4）
        self.attn_conv = nn.Conv2d(out_dim, num_limbs, kernel_size=1, bias=True)

        # 分类头：可选共享 or 独立（独立更灵活，共享更省参）
        if shared_classifier:
            self.cls = nn.Linear(out_dim, num_classes)
        else:
            self.cls = nn.ModuleList([nn.Linear(out_dim, num_classes) for _ in range(num_limbs)])

        # 可选：对 h_limb 做一个归一化，便于对比学习/后续融合（不需要可关）
        self.post_norm = nn.LayerNorm(out_dim)

    def forward(self, feat_map, rois):
        """
        feat_map: [B, C, Hf, Wf]
        rois:     [sumN, 5]  (batch_index, x1, y1, x2, y2) —— 坐标已按 stride 对齐
        返回:
          logits: [sumN, 4, 3]
          h_limb: [sumN, 4, D]
        """
        # 1) ROI对齐到统一大小 SxS
        pooled = roi_align(
            feat_map, rois,
            output_size=(self.roi_size, self.roi_size),
            aligned=True
        )   # [N, C, S, S]

        # 2) 主干卷积 + GN + ReLU
        x = self.relu(self.gn(self.conv(pooled)))     # [N, D, S, S]

        # 3) 生成每个 limb 的注意力图
        #    raw_attn: [N, L, S, S]  -> 对每个 limb 在空间维度做 softmax
        raw_attn = self.attn_conv(x)                  # [N, L, S, S]
        N, L, S, _ = raw_attn.shape
        attn = raw_attn.flatten(2)                    # [N, L, S*S]
        attn = F.softmax(attn, dim=-1)                # 空间归一化
        attn = attn.view(N, L, S, S)                  # [N, L, S, S]

        # 4) 注意力加权池化，得到 4 个 limb 的 embedding
        #    x_flat: [N, D, S*S], attn_flat: [N, L, S*S]
        x_flat    = x.flatten(2)                      # [N, D, S*S]
        attn_flat = attn.flatten(2)                   # [N, L, S*S]
        # einsum: (N, L, S) x (N, D, S) -> (N, L, D)
        h_limb = torch.einsum('nls,nds->nld', attn_flat, x_flat)
        h_limb = self.post_norm(h_limb)               # [N, L, D]

        # 5) 分类（共享 or 独立）
        if self.shared_classifier:
            logits = self.cls(h_limb)                 # 广播到每个 limb，(N, L, D) -> (N, L, 3)
        else:
            logits_list = []
            for l in range(self.num_limbs):
                logits_list.append(self.cls[l](h_limb[:, l, :]))
            logits = torch.stack(logits_list, dim=1)  # [N, L, 3]

        return logits, h_limb

# =========================
# 从 YOLO 取 stride=8 特征图
# =========================
class YOLOFeatS8(nn.Module):
    def __init__(self, yolo: YOLO, unfreeze_tail=False, tail_layers=10):
        super().__init__()
        # 只保存 DetectionModel（nn.Module），不要保存 YOLO 高层对象
        self.backbone: nn.Module = yolo.model

        # 冻结或选择性解冻
        for p in self.backbone.parameters():
            p.requires_grad = False
        if unfreeze_tail:
            for n, m in list(self.backbone.model.named_modules())[-tail_layers:]:
                for p in m.parameters():
                    p.requires_grad = True

        self._feat_s8 = None
        self._input_hw = None
        self._handles = []

        # 注册 hook 到“内部各子层”
        allowed = []
        hit_detect = False
        for m in self.backbone.model.modules():
            if isinstance(m, Detect):
                hit_detect = True
            if not hit_detect:
                allowed.append(m)

        # 注册 hook 到“内部各子层”
        def _hook(module, inputs, output):
            if module not in allowed or self._input_hw is None:
                return
            Hi, Wi = self._input_hw

            def maybe_take(t):
                if not isinstance(t, torch.Tensor): return
                Hf, Wf = t.shape[-2:]
                s = max(Hi // max(Hf, 1), Wi // max(Wf, 1))
                if s == FEATURE_STRIDE:
                    # 若出现多个 stride=8，取通道数最大的（通常是 neck 的 P3）
                    if (self._feat_s8 is None) or (t.shape[1] > self._feat_s8.shape[1]):
                        self._feat_s8 = t

            if isinstance(output, (list, tuple)):
                for t in output: maybe_take(t)
            else:
                maybe_take(output)

        for m in allowed:
            self._handles.append(m.register_forward_hook(_hook))

    def forward(self, img: torch.Tensor) -> torch.Tensor:
        # 记录输入尺寸，清空缓存
        self._input_hw = img.shape[-2:]
        self._feat_s8 = None

        # 关键：调用 DetectionModel 的 forward，而不是 YOLO 高层
        _ = self.backbone(img)

        return self._feat_s8
# =========================
# 训练 & 验证
# =========================
def boxes_to_rois(list_boxes: List[torch.Tensor], stride:int, device):
    rois_all = []
    for b, boxes in enumerate(list_boxes):
        if boxes.numel()==0: continue
        bb = boxes.clone()/stride
        bi = torch.full((bb.shape[0],1), b, dtype=bb.dtype, device=bb.device)
        rois_all.append(torch.cat([bi, bb], dim=1))
    if len(rois_all)==0:
        return torch.zeros((0,5), device=device)
    return torch.cat(rois_all, dim=0)

def build_targets(limb_labels_list, limb_valid_list, device):
    labels = torch.cat(limb_labels_list, dim=0).to(device)  # [sumN,4]
    valid  = torch.cat(limb_valid_list,  dim=0).to(device)  # [sumN,4]
    return labels, valid

def train():
    # 数据
    # train_set = LDPosePersons(LD_TRAIN_JSON, LD_TRAIN_DIR, IMG_SIZE)
    val_set   = LDPosePersons(LD_VAL_JSON,   LD_VAL_DIR,   IMG_SIZE)
    ld_train = LDPosePersons(LD_TRAIN_JSON, LD_TRAIN_DIR, IMG_SIZE, vis_thr=1, flip_prob=0.5)
    coco_train = COCOPersonsIntact(COCO_JSON, COCO_DIR, IMG_SIZE, flip_prob=0.5)
    train_set = ConcatDataset([ld_train, coco_train])
    train_loader = DataLoader(train_set, batch_size=BATCH_SIZE, shuffle=True, num_workers=4, collate_fn=collate_fn)
    val_loader   = DataLoader(val_set,   batch_size=BATCH_SIZE, shuffle=False, num_workers=4, collate_fn=collate_fn)

    # YOLO backbone
    yolo = YOLO('yolov8m.pt')   # n/m/l/x 按显存选
    yolo.model.to(DEVICE).train()
    feat_extractor = YOLOFeatS8(yolo, unfreeze_tail=UNFREEZE_YOLO_TAIL).to(DEVICE)

    # 探测通道数
    with torch.no_grad():
        dummy = torch.zeros(1,3,IMG_SIZE,IMG_SIZE, device=DEVICE)
        C = feat_extractor(dummy).shape[1]

    limb_head = LimbPriorHead(in_channels=C, out_dim=256, num_limbs=NUM_LIMBS, num_classes=NUM_CLASSES).to(DEVICE)

    # 优化器（同时优化 limb head + 可能解冻的 YOLO 尾部）
    params = [p for p in limb_head.parameters() if p.requires_grad]
    if UNFREEZE_YOLO_TAIL:
        params += [p for p in yolo.model.parameters() if p.requires_grad]
    optim = torch.optim.AdamW(params, lr=LR, weight_decay=WEIGHT_DECAY)

    best_val_acc = 0.0
    for epoch in range(EPOCHS):
        limb_head.train()
        feat_extractor.train()  # 若未解冻，内部参数不会更新
        tr_loss, tr_corr, tr_valid = 0.0, 0.0, 0.0
        pbar = tqdm(train_loader, desc=f"Epoch {epoch + 1}/{EPOCHS}", ncols=100)

        for batch in pbar:
            imgs = batch['image'].to(DEVICE)
            boxes_list = [b.to(DEVICE) for b in batch['boxes']]
            labels_list = [b.to(DEVICE) for b in batch['limb_labels']]
            valid_list  = [b.to(DEVICE) for b in batch['limb_valid']]

            feats = feat_extractor(imgs)                         # [B,C,H/8,W/8]
            rois  = boxes_to_rois(boxes_list, FEATURE_STRIDE, DEVICE)
            if rois.shape[0]==0: continue

            logits, h_limb = limb_head(feats, rois)              # [sumN,12]
            labels, valid = build_targets(labels_list, valid_list, DEVICE)
            Bn = labels.shape[0]
            logits = logits.view(Bn, NUM_LIMBS, NUM_CLASSES)     # [sumN,4,3]

            ce = F.cross_entropy(logits.permute(0,2,1), labels.clamp_min(0), reduction='none')  # [sumN,4]
            ce = (ce * valid).sum() / (valid.sum() + 1e-6)
            loss = ce

            optim.zero_grad(set_to_none=True)
            loss.backward()
            optim.step()
            with torch.no_grad():
                pred = logits.argmax(dim=-1)
                tr_corr  += ((pred==labels) * (valid>0.5)).sum().item()
                tr_valid += valid.sum().item()
                tr_loss  += loss.item()

        tr_acc = tr_corr / max(tr_valid, 1.0)
        print(f"[Epoch {epoch+1}/{EPOCHS}] train loss {tr_loss/len(train_loader):.4f}  acc {tr_acc:.4f}")

        # 验证
        limb_head.eval(); feat_extractor.eval()
        va_corr, va_valid, va_loss = 0.0, 0.0, 0.0
        with torch.no_grad():
            pbar = tqdm(val_loader, desc=f"Epoch {epoch + 1}/{EPOCHS}", ncols=100)
            for batch in pbar:
                imgs = batch['image'].to(DEVICE)
                boxes_list = [b.to(DEVICE) for b in batch['boxes']]
                labels_list = [b.to(DEVICE) for b in batch['limb_labels']]
                valid_list  = [b.to(DEVICE) for b in batch['limb_valid']]

                feats = feat_extractor(imgs)
                rois  = boxes_to_rois(boxes_list, FEATURE_STRIDE, DEVICE)
                if rois.shape[0]==0: continue

                logits, _ = limb_head(feats, rois)
                labels, valid = build_targets(labels_list, valid_list, DEVICE)
                Bn = labels.shape[0]
                logits = logits.view(Bn, NUM_LIMBS, NUM_CLASSES)

                ce = F.cross_entropy(logits.permute(0,2,1), labels.clamp_min(0), reduction='none')
                ce = (ce * valid).sum() / (valid.sum() + 1e-6)
                va_loss += ce.item()

                pred = logits.argmax(dim=-1)
                va_corr  += ((pred==labels) * (valid>0.5)).sum().item()
                va_valid += valid.sum().item()

        va_acc = va_corr / max(va_valid, 1.0)
        print(f"val loss {va_loss/max(len(val_loader),1):.4f}  acc {va_acc:.4f}")

        if va_acc > best_val_acc:
            best_val_acc = va_acc
            os.makedirs("runs_limb", exist_ok=True)
            torch.save({
                "limb_head": limb_head.state_dict(),
                "yolo": yolo.model.state_dict() if UNFREEZE_YOLO_TAIL else None,
                "feat_channels": C,
                "img_size": IMG_SIZE,
                "stride": FEATURE_STRIDE
            }, "runs_limb/best.pt")
            print(f" -> Saved best to runs_limb/best.pt (acc={best_val_acc:.4f})")

if __name__ == "__main__":
    train()