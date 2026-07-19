import argparse
import os
import cv2
import torch
import numpy as np
from tqdm import tqdm
from glob import glob
from PIL import Image

from irsr_deg import IRSR_degradation


def img_to_tensor(img):
    img = img.astype(np.float32) / 255.
    img = img.transpose(2, 0, 1)  # HWC -> CHW
    img = np.ascontiguousarray(img)
    return torch.from_numpy(img)


def save_tensor_as_image(tensor, save_path):
    if tensor.dim() == 4:
        tensor = tensor.squeeze(0)
    img_numpy = tensor.numpy()
    img_uint8 = (np.transpose(img_numpy, (1, 2, 0)) * 255).clip(0, 255).astype(np.uint8)
    img_bgr = cv2.cvtColor(img_uint8, cv2.COLOR_RGB2BGR)
    cv2.imwrite(save_path, img_bgr)


def main(args):
    os.makedirs(args.gtir_output, exist_ok=True)
    os.makedirs(args.lqir_output, exist_ok=True)
    os.makedirs(args.gtvis_output, exist_ok=True)

    device = torch.device('cpu')
    degrader = IRSR_degradation(device=device, scale=args.scale)

    image_extensions = ['*.png', '*.jpg', '*.jpeg', '*.bmp', '*.tif', '*.tiff']
    ir_image_paths = []
    for ext in image_extensions:
        ir_image_paths.extend(glob(os.path.join(args.ir_input, ext)))

    if not ir_image_paths:
        print(f"[!] No IR images found in: {args.ir_input}")
        return

    print(f"[*] Found {len(ir_image_paths)} IR images. Starting processing...")

    target_h = args.height
    target_w = args.width

    for img_path in tqdm(ir_image_paths, desc="Processing Images"):
        img_name = os.path.basename(img_path)

        gtir_save_path = os.path.join(args.gtir_output, img_name)
        lqir_save_path = os.path.join(args.lqir_output, img_name)
        gtvis_save_path = os.path.join(args.gtvis_output, img_name)

        try:
        
            gt_img = Image.open(img_path).convert('RGB')

            
            vis_path = os.path.join(args.vis_input, img_name)
            if not os.path.exists(vis_path):
                print(f"\n[!] Warning: No matching visible image for {img_name} in {args.vis_input}, skipping.")
                continue
            vis_img = Image.open(vis_path).convert('RGB')

           
            gt_img = gt_img.resize((target_w, target_h), Image.Resampling.LANCZOS)
            vis_img = vis_img.resize((target_w, target_h), Image.Resampling.LANCZOS)
            gt, lq, vis = degrader.degrade_process(
                np.asarray(gt_img) / 255.,
                np.asarray(vis_img) / 255.,
                resize_bak=False
            )

            
            save_tensor_as_image(gt, gtir_save_path)
            save_tensor_as_image(lq, lqir_save_path)
            save_tensor_as_image(vis, gtvis_save_path)

        except Exception as e:
            print(f"\n[!] Error: Processing {img_name} failed: {e}")
            import traceback
            traceback.print_exc()

    print(f"\n[*] Finished!")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="IRSR Degradation Pipeline")

    parser.add_argument(
        "--ir_input",
        type=str,
        default="path/to/ir_hq",
        help="Image Folder for IR_HQ"
    )

    parser.add_argument(
        "--vis_input",
        type=str,
        default="/path/to/vis_hq",
        help="Image Folder for VIS_HQ"
    )

    parser.add_argument(
        "--gtir_output",
        type=str,
        default="path/to/gtir",
        help="Output folder for GT IR images"
    )

    parser.add_argument(
        "--lqir_output",
        type=str,
        default="path/to/lqir",
        help="Output folder for LQ IR images"
    )

    parser.add_argument(
        "--gtvis_output",
        type=str,
        default="/path/to/gtvis",
        help="Output folder for the GT VIS image"
    )

    parser.add_argument(
        "--scale",
        type=int,
        default=2,
        help="Degradation scale factor"
    )
    
    parser.add_argument(
        "--height",
        type=int,   
        default=480,
        help="Target height for resizing images"
    )
    
    parser.add_argument(
        "--width",
        type=int,   
        default=640,
        help="Target width for resizing images"
    )

    parser.add_argument(
        "--config",
        type=str,
        default="./params_deg.yml"
    )

    args = parser.parse_args()
    main(args)

