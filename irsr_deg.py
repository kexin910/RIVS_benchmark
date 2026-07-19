import sys
import os
import numpy as np
import math
import yaml
import random
from collections import OrderedDict
import torch
import torch.nn.functional as F
SCRIPT_DIR = os.path.dirname(os.path.realpath(__file__))
sys.path.append(os.path.dirname(SCRIPT_DIR))
from degradations import (
    DiffJPEG, USMSharp,
    random_mixed_kernels, 
    random_add_gaussian_noise_pt, 
    random_add_poisson_noise_pt, 
    filter2D, img2tensor, augment,
    RandomStripeNoise, RandomSaltAndPepperNoise
)
from torchvision.transforms.functional import  rgb_to_grayscale
cur_path = os.path.dirname(os.path.abspath(__file__))

def ordered_yaml():
    """Support OrderedDict for yaml.

    Returns:
        yaml Loader and Dumper.
    """
    try:
        from yaml import CDumper as Dumper
        from yaml import CLoader as Loader
    except ImportError:
        from yaml import Dumper, Loader

    _mapping_tag = yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG

    def dict_representer(dumper, data):
        return dumper.represent_dict(data.items())

    def dict_constructor(loader, node):
        return OrderedDict(loader.construct_pairs(node))

    Dumper.add_representer(OrderedDict, dict_representer)
    Loader.add_constructor(_mapping_tag, dict_constructor)
    return Loader, Dumper

def opt_parse(opt_path):
    with open(opt_path, mode='r') as f:
        Loader, _ = ordered_yaml()
        opt = yaml.load(f, Loader=Loader)  # ignore_security_alert_wait_for_fix RCE

    return opt

class IRSR_degradation(object):
    def __init__(self, scale=2, opt_name='params_deg.yml', device='cpu'):
        opt_path = f'{cur_path}/{opt_name}'
        self.opt = opt_parse(opt_path)
        self.device = device #torch.device('cpu')
        optk = self.opt['kernel_info']       

        # blur settings for the first degradation
        self.kernel_list = optk['kernel_list']
        self.kernel_prob = optk['kernel_prob']
        self.blur_sigma = optk['blur_sigma']
        self.betag_range = optk['betag_range']
        self.betap_range = optk['betap_range']

        # blur settings for the second degradation
        self.kernel_list2 = optk['kernel_list2']
        self.kernel_prob2 = optk['kernel_prob2']
        self.blur_sigma2 = optk['blur_sigma2']
        self.betag_range2 = optk['betag_range2']
        self.betap_range2 = optk['betap_range2']

        self.sf = scale
        if scale == 4:
            self.kernel_range = [2 * v + 1 for v in range(3, 11)]  # kernel size ranges from 7 to 21
            self.pulse_tensor = torch.zeros(21, 21).float()  # convolving with pulse tensor brings no blurry effect
            self.pulse_tensor[10, 10] = 1
            self.kernel_max = 21
            self.kernel_mid = 13
        
        if scale == 2: 
            self.kernel_range = [2 * v + 1 for v in range(2, 6)]  # kernel size ranges from 7 to 21
            self.pulse_tensor = torch.zeros(11, 11).float()  # convolving with pulse tensor brings no blurry effect
            self.pulse_tensor[5, 5] = 1
            self.kernel_max = 11
            self.kernel_mid = 6
        
        elif scale == 8:
            self.kernel_range = [2 * v + 1 for v in range(5, 21)]  # kernel size ranges from 11 to 41
            self.pulse_tensor = torch.zeros(41, 41).float()  # convolving with pulse tensor brings no blurry effect
            self.pulse_tensor[20, 20] = 1
            self.kernel_max = 41
            self.kernel_mid = 25
            
        self.jpeger = DiffJPEG(differentiable=False).to(self.device)
        self.usm_shaper = USMSharp().to(self.device)
        
        ir_opt = self.opt.get('infrared_settings', {})
        
        # strip noise and salt & pepper noise settings 
        if ir_opt:
            self.stripe_adder = RandomStripeNoise(
                prob=ir_opt.get('stripe_noise_prob', 0.5),
                horizontal_prob=ir_opt.get('stripe_horizontal_prob', 0.2),
                strength_range=ir_opt.get('stripe_strength_range', [0.02, 0.15])
            )
            self.salt_pepper_adder = RandomSaltAndPepperNoise(
                prob=ir_opt.get('salt_pepper_prob', 0.2),
                amount=ir_opt.get('salt_pepper_amount', 0.001),
                salt_vs_pepper=ir_opt.get('salt_vs_pepper', 0.5)
            )
        else:
            print("Warning: 'infrared_settings' not found in config. IR specific noise disabled.")
            self.stripe_adder = None
            self.salt_pepper_adder = None


    
    def random_augment(self, img_gt, img_rgb):
       
        hflip = np.random.random() < 0.5
        vflip = False       

        if hflip:
            img_gt = np.flip(img_gt, axis=1).copy()
            
        if img_rgb is not None:
            if hflip:
                img_rgb = np.flip(img_rgb, axis=1).copy()
       
        img_gt = img2tensor([img_gt], bgr2rgb=False, float32=True)[0].unsqueeze(0)
        
        if img_rgb is not None:
            img_rgb = img2tensor([img_rgb], bgr2rgb=False, float32=True)[0].unsqueeze(0)
                           
        return img_gt, img_rgb
        

    def random_kernels(self):
        # ------------------------ Generate kernels (used in the first degradation) ------------------------ #
        kernel_size = random.choice(self.kernel_range)
       
        kernel = random_mixed_kernels(
                self.kernel_list,
                self.kernel_prob,
                kernel_size,
                self.blur_sigma,
                self.blur_sigma, [-math.pi, math.pi],
                self.betag_range,
                self.betap_range,
                noise_range=None)
        # pad kernel
        pad_size = (self.kernel_max - kernel_size) // 2
        kernel = np.pad(kernel, ((pad_size, pad_size), (pad_size, pad_size)))

        # ------------------------ Generate kernels (used in the second degradation) ------------------------ #
        kernel_size = random.choice(self.kernel_range)
        
        kernel2 = random_mixed_kernels(
            self.kernel_list2,
            self.kernel_prob2,
            kernel_size,
            self.blur_sigma2,
            self.blur_sigma2, [-math.pi, math.pi],
            self.betag_range2,
            self.betap_range2,
            noise_range=None)

        # pad kernel
        pad_size = (self.kernel_max - kernel_size) // 2
        kernel2 = np.pad(kernel2, ((pad_size, pad_size), (pad_size, pad_size)))

        kernel = torch.FloatTensor(kernel)
        kernel2 = torch.FloatTensor(kernel2) 

        return kernel, kernel2

    @torch.no_grad()
    def degrade_process(self, img_gt, img_vis, resize_bak=False):
        if img_gt.shape[1] == 3:
            img_gt_gray = rgb_to_grayscale(img_gt, num_output_channels=1)
            img_gt = img_gt_gray.repeat(1, 3, 1, 1)
        
        img_gt, img_vis = self.random_augment(img_gt, img_vis)
        
        kernel1, kernel2 = self.random_kernels()
        img_gt, kernel1, kernel2 = img_gt.to(self.device), kernel1.to(self.device), kernel2.to(self.device)
        img_vis = img_vis.to(self.device)
        ori_h, ori_w = img_gt.size()[2:4]

        scale_final = self.sf

        # ----------------------- The first degradation process ----------------------- #
        # blur
        out = filter2D(img_gt, kernel1)
        # random resize
        updown_type = random.choices(['up', 'down', 'keep'], self.opt['resize_prob'])[0]
        if updown_type == 'up':
            scale = np.random.uniform(1, self.opt['resize_range'][1])
        elif updown_type == 'down':
            scale = np.random.uniform(self.opt['resize_range'][0], 1)
        else:
            scale = 1
        mode = random.choice(['area', 'bilinear', 'bicubic'])
        out = F.interpolate(out, scale_factor=scale, mode=mode)
        # noise
        gray_noise_prob = self.opt['gray_noise_prob']
        if np.random.uniform() < self.opt['gaussian_noise_prob']:
            out = random_add_gaussian_noise_pt(
                out, sigma_range=self.opt['noise_range'], clip=True, rounds=False, gray_prob=gray_noise_prob)
        else:
            out = random_add_poisson_noise_pt(
                out,
                scale_range=self.opt['poisson_scale_range'],
                gray_prob=gray_noise_prob,
                clip=True,
                rounds=False)
            

        if self.stripe_adder is not None:
            out = self.stripe_adder(out)
        
        if self.salt_pepper_adder is not None:
            out = self.salt_pepper_adder(out)
        # -----------------------------------------------------------    
        
        # JPEG compression
        jpeg_p = out.new_zeros(out.size(0)).uniform_(*self.opt['jpeg_range'])
        out = torch.clamp(out, 0, 1)
        out = self.jpeger(out, quality=jpeg_p)

        # ----------------------- The second degradation process ----------------------- #
        # blur
        if np.random.uniform() < self.opt['second_blur_prob']:
            out = filter2D(out, kernel2)
        # random resize
        updown_type = random.choices(['up', 'down', 'keep'], self.opt['resize_prob2'])[0]
        if updown_type == 'up':
            scale = np.random.uniform(1, self.opt['resize_range2'][1])
        elif updown_type == 'down':
            scale = np.random.uniform(self.opt['resize_range2'][0], 1)
        else:
            scale = 1
        mode = random.choice(['area', 'bilinear', 'bicubic'])
        out = F.interpolate(
            out, size=(int(ori_h / scale_final * scale), int(ori_w / scale_final * scale)), mode=mode)
        # noise
        gray_noise_prob = self.opt['gray_noise_prob2']
        if np.random.uniform() < self.opt['gaussian_noise_prob2']:
            out = random_add_gaussian_noise_pt(
                out, sigma_range=self.opt['noise_range2'], clip=True, rounds=False, gray_prob=gray_noise_prob)
        else:
            out = random_add_poisson_noise_pt(
                out,
                scale_range=self.opt['poisson_scale_range2'],
                gray_prob=gray_noise_prob,
                clip=True,
                rounds=False)

        # JPEG compression
        jpeg_p = out.new_zeros(out.size(0)).uniform_(*self.opt['jpeg_range2'])
        out = torch.clamp(out, 0, 1)
        out = self.jpeger(out, quality=jpeg_p)
        # final resize 
        mode = random.choice(['area', 'bilinear', 'bicubic'])
        out = F.interpolate(out, size=(ori_h // scale_final, ori_w // scale_final), mode=mode)

        out = rgb_to_grayscale(out, num_output_channels=3)


        if resize_bak:
            mode = random.choice(['area', 'bilinear', 'bicubic'])
            out = F.interpolate(out, size=(ori_h, ori_w), mode=mode)
        img_lq = torch.clamp((out * 255.0).round(), 0, 255) / 255.
        

        return img_gt, img_lq, img_vis