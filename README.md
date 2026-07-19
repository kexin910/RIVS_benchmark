# RIVS: An Infrared–Visible Paired Benchmark for Real-World Infrared Image Super-Resolution

Official benchmark release for the paper
**"Scene Prior Guidance Meets One-Step Diffusion Network: Towards Real-World Infrared Image Super-Resolution"**.

RIVS provides aligned LQ–HQ infrared pairs with co-registered high-quality visible references, generated through a dedicated infrared high-order degradation pipeline that emulates real thermal-sensor corruptions (stripe noise, salt-and-pepper noise, blur, compound noise, JPEG, etc.).

## Highlights
- Two subsets: **RIVS_M3FD** (×2 SR) and **RIVS_LLVIP** (×4 SR)
- Each sample: LQ infrared / HQ infrared / co-registered HQ visible reference
- A physics-inspired two-stage degradation pipeline
- A unified evaluation toolkit (9 metrics consist of 5 consistency metrics (PSNR / SSIM / LPIPS / DISTS / FID) + 4 perceptual metrics (CLIPIQA / NIQE / MUSIQ / MANIQA))

## Dataset Statistics
| Subset      | Task | LQ / HQ resolution      | Train  | Test |
|-------------|------|-------------------------|--------|------|
| RIVS_M3FD   | ×2   | 320×240 / 640×480       | 4000   | 200  |
| RIVS_LLVIP  | ×4   | 160×128 / 640×512       | 11715  | 300  |

## Data Access 
RIVS (LQ–HQ infrared pairs with co-registered visible references) is available at


## Reproduce the Benchmark
```bash
bash reproduce.sh
```
