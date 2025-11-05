# click_to_infer_compare_multi_ldpose.py
import os
import json
import glob
import cv2
import numpy as np
from mmpose.apis import MMPoseInferencer

# ======= 改成你的路径 =======
POSE_CFG  = '/home/sora/Documents/uniform-pose/mmpose/configs/body_2d_keypoint/topdown_heatmap/coco/VIT_ldpose_LDloss_LDMetric.py'
POSE_CKPT = '/home/sora/Documents/uniform-pose/mmpose/work_dirs/ldpose_LDloss_LDMetric_experiment/best_coco_AP_epoch_95.pth'
IMG_DIR   = '/home/sora/Documents/uniform-pose/ldpose_final/ldpose_test/'
ANNO_JSON = '/home/sora/Documents/uniform-pose/ldpose_final/annotations/ldpose_test.json'  # 可置为 None
DEVICE    = 'cuda:0'
# ===========================

EXIST_THRESHOLD = 0.5     # 小于此置信度阈值也显示，但灰色 + (low 0.xx)
SHOW_NAMES = False        # 只显示编号
KPT_RADIUS = 3
FONT = cv2.FONT_HERSHEY_SIMPLEX
FSIZE = 0.5

# 为不同人的上色（BGR）
PALETTE = [
    (0,255,0), (255,0,0), (0,255,255), (255,0,255),
    (255,255,0), (0,128,255), (128,0,255), (0,255,128),
    (128,255,0), (255,128,0), (255,0,128), (0,128,128)
]

IMG_EXTS = ('.jpg', '.jpeg', '.png', '.bmp', '.webp')

# ---- LDPose骨架：COCO 17 + 残肢8（见论文Fig.2）----
# COCO主体
COCO_SKELETON = [
    (5,7), (7,9), (6,8), (8,10),      # 手臂
    (5,6),                            # 双肩
    (11,13), (13,15), (12,14), (14,16),  # 双腿
    (5,11), (6,12), (11,12)          # 躯干（可选 11-12）
]
# 残肢端点连接：上/下肘端点连接到肘/腕；上/下膝端点连接到膝/踝（论文定义：端点是残肢末端）
LIMB_DEFICIENT_LINKS = [
    (17,7),  # 上左肘端 ↔ 左肘
    (19,9),  # 下左肘端 ↔ 左腕
    (18,8),  # 上右肘端 ↔ 右肘
    (20,10), # 下右肘端 ↔ 右腕
    (21,13), # 上左膝端 ↔ 左膝
    (23,15), # 下左膝端 ↔ 左踝
    (22,14), # 上右膝端 ↔ 右膝
    (24,16), # 下右膝端 ↔ 右踝
]
# 兜底骨架（如果读不到 meta 就用这个）
DEFAULT_SKELETON = COCO_SKELETON + LIMB_DEFICIENT_LINKS

# 可选：从 dataset_meta 动态读取（若可用）以 100% 对齐配置
AUTO_META = {"skeleton": None, "num_kpts": 25}


def list_images(folder):
    files = []
    for ext in IMG_EXTS:
        files.extend(glob.glob(os.path.join(folder, f'*{ext}')))
    files.sort()
    return files


def draw_bbox(img, bbox, color=(0,255,0), tag="P", score=None):
    """bbox:[x1,y1,w,h] 或 [x1,y1,x2,y2] 都兼容尝试"""
    if bbox is None:
        return
    b = np.array(bbox, dtype=float).ravel()
    if b.size >= 4:
        x1, y1, x2, y2 = b[0], b[1], (b[0]+b[2] if b[2] > 0 and (b[0]+b[2])>b[0] else b[2]), \
                         (b[1]+b[3] if b[3] > 0 and (b[1]+b[3])>b[1] else b[3])
        x1, y1, x2, y2 = map(int, [round(x1), round(y1), round(x2), round(y2)])
        x1, y1 = max(0,x1), max(0,y1)
        cv2.rectangle(img, (x1,y1), (x2,y2), color, 2, lineType=cv2.LINE_AA)
        label = f'{tag}'
        if score is not None:
            label += f' score={score:.2f}'
        # 画半透明底条可读性更好
        (tw, th), _ = cv2.getTextSize(label, FONT, 0.6, 2)
        cv2.rectangle(img, (x1, y1 - th - 6), (x1 + tw + 6, y1), (0,0,0), -1)
        cv2.putText(img, label, (x1+3, y1-4), FONT, 0.6, (255,255,255), 2, cv2.LINE_AA)


def current_skeleton():
    return AUTO_META["skeleton"] if AUTO_META["skeleton"] else DEFAULT_SKELETON


def draw_skeleton(img, kpts, vis=None, kpt_scores=None, exist_thr=0.5, color=(0,255,0)):
    """两端点均通过可见/阈值检查时画线"""
    for (i, j) in current_skeleton():
        if i >= len(kpts) or j >= len(kpts):
            continue
        xi, yi = kpts[i][:2]; xj, yj = kpts[j][:2]
        if np.isnan(xi) or np.isnan(yi) or np.isnan(xj) or np.isnan(yj):
            continue
        if vis is not None and (vis[i] <= 0 or vis[j] <= 0):
            continue
        if kpt_scores is not None and (kpt_scores[i] < exist_thr or kpt_scores[j] < exist_thr):
            continue
        cv2.line(img, (int(xi), int(yi)), (int(xj), int(yj)), color, 2, lineType=cv2.LINE_AA)


def draw_kpts_with_ids(img_bgr, kpts_xy, vis=None, color=(0,255,0),
                        person_tag=None, kpt_scores=None, exist_thr=0.5, bbox=None, bbox_score=None):
    """画骨架 + 关键点（低分灰色 + (low)），只显示编号；顺便画 bbox"""
    h, w = img_bgr.shape[:2]

    # 先 bbox
    if bbox is not None:
        draw_bbox(img_bgr, bbox, color=color, tag=str(person_tag) if person_tag else "P", score=bbox_score)

    # 再骨架
    draw_skeleton(img_bgr, kpts_xy, vis=vis, kpt_scores=kpt_scores, exist_thr=exist_thr, color=color)

    # 再点 & 标签
    n = kpts_xy.shape[0]
    for i in range(n):
        x, y = float(kpts_xy[i,0]), float(kpts_xy[i,1])
        if np.isnan(x) or np.isnan(y):
            continue
        if vis is not None and vis[i] <= 0:
            continue

        draw_color = color
        conf_text = ""
        if kpt_scores is not None:
            conf = float(kpt_scores[i])
            if conf < exist_thr:
                continue

        xi, yi = int(round(x)), int(round(y))
        if not (0 <= xi < w and 0 <= yi < h):
            continue

        cv2.circle(img_bgr, (xi, yi), KPT_RADIUS, draw_color, -1, lineType=cv2.LINE_AA)
        label = f'{i}'
        if conf_text:
            label += conf_text
        cv2.putText(img_bgr, label, (xi+4, yi-4), FONT, FSIZE, (0,0,0), 3, cv2.LINE_AA)
        cv2.putText(img_bgr, label, (xi+4, yi-4), FONT, FSIZE, (255,255,255), 1, cv2.LINE_AA)

    return img_bgr


def try_load_meta_from_out(last_out):
    """可用时从输出里读取真实 skeleton，避免手写误差"""
    meta = last_out.get('dataset_meta', None)
    if not isinstance(meta, dict):
        return
    sk = meta.get('skeleton', None)
    names = meta.get('keypoint_name', None)
    if sk is None:
        return
    sk_idx = []
    if isinstance(sk, list) and len(sk)>0 and isinstance(sk[0], (list, tuple)) and len(sk[0])==2:
        a, b = sk[0]
        if isinstance(a, int) and isinstance(b, int):
            sk_idx = [(int(i), int(j)) for i, j in sk]
        elif isinstance(a, str) and isinstance(b, str) and isinstance(names, (list, tuple)):
            name2idx = {n:i for i,n in enumerate(names)}
            for u,v in sk:
                if u in name2idx and v in name2idx:
                    sk_idx.append((name2idx[u], name2idx[v]))
    if sk_idx:
        AUTO_META["skeleton"] = sk_idx
    if 'num_keypoints' in meta:
        AUTO_META["num_kpts"] = int(meta['num_keypoints'])


def extract_pred_kpts_all(last_out):
    """
    返回: list[{
        'kpts': (K,2),
        'vis': (K,) or None,
        'kpt_scores': (K,) or None,
        'bbox': [x1,y1,w,h] or [x1,y1,x2,y2],
        'bbox_score': float or None
    }]
    """
    people = []
    preds = last_out.get('predictions', None)
    if preds is None:
        return people
    if isinstance(preds, list) and len(preds) > 0 and isinstance(preds[0], list):
        preds = preds[0]
    if not isinstance(preds, list):
        return people

    for p in preds:
        if not isinstance(p, dict):
            continue
        kpts = np.asarray(p.get('keypoints', []), dtype=float)
        if kpts.ndim != 2 or kpts.shape[1] < 2:
            continue

        vis = None
        if kpts.shape[1] >= 3:
            vis = kpts[:, 2].copy()
            kxy = kpts[:, :2]
        else:
            kxy = kpts[:, :2]

        kpt_scores = None
        if 'keypoint_scores' in p and p['keypoint_scores'] is not None:
            kpt_scores = np.asarray(p['keypoint_scores'], dtype=float)
            K = min(len(kpt_scores), kxy.shape[0])
            kpt_scores = kpt_scores[:K]
            kxy = kxy[:K]
            if vis is not None:
                vis = vis[:K]

        bbox = p.get('bbox', None)
        bscore = float(p.get('bbox_score', p.get('score', 0.0))) if ('bbox' in p or 'bbox_score' in p or 'score' in p) else None

        people.append({'kpts': kxy, 'vis': vis, 'kpt_scores': kpt_scores, 'bbox': bbox, 'bbox_score': bscore})

    return people


def load_coco_kpts_multi(anno_json, img_dir):
    """加载 GT：返回 {abs_img_path: [(kxy, vis), ...]}，只取前 25 个点"""
    if not anno_json or not os.path.exists(anno_json):
        return {}
    with open(anno_json, 'r') as f:
        coco = json.load(f)
    id2name = {im['id']: im['file_name'] for im in coco.get('images', [])}

    mapping = {}
    for ann in coco.get('annotations', []):
        name = id2name.get(ann['image_id'])
        if not name:
            continue
        img_path = os.path.abspath(os.path.join(img_dir, name))
        k = np.array(ann.get('keypoints', []), dtype=float).reshape(-1, 3)
        if k.shape[0] < 25:
            continue
        kxy, vis = k[:25, :2], k[:25, 2]
        mapping.setdefault(img_path, []).append((kxy, vis))
    return mapping


class ClickViewer:
    def __init__(self, inferencer, img_paths, gt_map):
        self.inferencer = inferencer
        self.imgs = img_paths
        if not self.imgs:
            raise RuntimeError(f'No images found in: {IMG_DIR}')
        self.gt_map = gt_map
        self.i = 0
        self.window = 'MMPose Pred (Left) | GT (Right)'
        cv2.namedWindow(self.window, cv2.WINDOW_NORMAL)
        cv2.setMouseCallback(self.window, self.on_mouse)
        self.render_current()

    def on_mouse(self, event, x, y, flags, param):
        if event == cv2.EVENT_FLAG_ALTKEY:
            self.i = (self.i + 1) % len(self.imgs)
            self.render_current()
        elif event == cv2.EVENT_FLAG_CTRLKEY:
            self.i = (self.i - 1 + len(self.imgs)) % len(self.imgs)
            self.render_current()

    def render_current(self):
        path = self.imgs[self.i]
        abs_path = os.path.abspath(path)

        # 推理（不取 visualization）
        gen = self.inferencer(inputs=path, return_vis=False, show=False, save_vis=False)
        last_out = None
        for out in gen:
            last_out = out

        # 尝试一次性从 meta 读骨架
        if last_out is not None and AUTO_META["skeleton"] is None:
            try_load_meta_from_out(last_out)

        # 预测侧
        pred_panel = cv2.imread(path)
        people = extract_pred_kpts_all(last_out) if last_out is not None else []
        for pid, person in enumerate(people):
            kxy = person['kpts']
            vis = person.get('vis')
            kps = person.get('kpt_scores')
            bbox = person.get('bbox')
            bsc  = person.get('bbox_score')
            color = PALETTE[pid % len(PALETTE)]
            draw_kpts_with_ids(pred_panel, kxy, vis=vis, color=color,
                               person_tag=f'P{pid}', kpt_scores=kps, exist_thr=EXIST_THRESHOLD,
                               bbox=bbox, bbox_score=bsc)

        # GT 侧
        gt_panel = cv2.imread(path)
        for pid, (kxy_gt, vis_gt) in enumerate(self.gt_map.get(abs_path, [])):
            color = PALETTE[pid % len(PALETTE)]
            draw_kpts_with_ids(gt_panel, kxy_gt, vis=vis_gt, color=color, person_tag=f'GT{pid}')

        # 拼接显示
        h = min(pred_panel.shape[0], gt_panel.shape[0])
        pred_panel = cv2.resize(pred_panel, (int(pred_panel.shape[1]*h/pred_panel.shape[0]), h))
        gt_panel   = cv2.resize(gt_panel,   (int(gt_panel.shape[1]*h/gt_panel.shape[0]),   h))
        W = max(pred_panel.shape[1], gt_panel.shape[1])
        def pad(img):
            if img.shape[1] == W:
                return img
            padw = W - img.shape[1]
            return np.concatenate([img, np.zeros((img.shape[0], padw, 3), dtype=img.dtype)], axis=1)
        combo = np.concatenate([pad(pred_panel), pad(gt_panel)], axis=1)

        header = f"[{self.i+1}/{len(self.imgs)}] {os.path.basename(path)} | Left: Pred(thr={EXIST_THRESHOLD}) Right: GT | Click L/R or arrows | q quit"
        # cv2.putText(combo, header, (10, 30), FONT, 0.8, (0,0,0), 3, cv2.LINE_AA)
        # cv2.putText(combo, header, (10, 30), FONT, 0.8, (255,255,255), 1, cv2.LINE_AA)

        cv2.imshow(self.window, combo)

    def loop(self):
        while True:
            k = cv2.waitKey(20) & 0xFF
            if k == ord('q'):
                break
            elif k in [81, ord('a')]:  # ←
                self.i = (self.i - 1) % len(self.imgs)
                self.render_current()
            elif k in [83, ord('d')]:  # →
                self.i = (self.i + 1) % len(self.imgs)
                self.render_current()
        cv2.destroyAllWindows()


def main():
    inferencer = MMPoseInferencer(
        pose2d=POSE_CFG,
        pose2d_weights=POSE_CKPT,
        device=DEVICE
    )
    img_paths = list_images(IMG_DIR)
    gt_map = load_coco_kpts_multi(ANNO_JSON, IMG_DIR) if ANNO_JSON else {}
    viewer = ClickViewer(inferencer, img_paths, gt_map)
    viewer.loop()


if __name__ == '__main__':
    main()
