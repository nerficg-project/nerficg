"""
Thirdparty/MILO.py: Copy of the model classes from MILO_runner.py of the official MILO repository:
  https://github.com/ugurcogalan06/MILO/blob/647c42fc93548a4b57e86af1adc5494bb9f0b782/MILO_runner.py
Integrated into NeRFICG by Philipp Gronek. Differences to the reference implementation:
  - this docstring, the license text below, line endings converted from CRLF to LF
  - removed the command-line runner (prepare_image, map_visualization, __main__) and its now unused imports (os, transforms)
  - MILO.__init__: weights are downloaded from the repository via torch.hub instead of loaded from a local weights/ directory
"""

"""
Copyright 2025 Uğur Çoğalan, Mojtaba Bemana, Karol Myszkowski, Hans-Peter Seidel, Colin Groth

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

   http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.

----

MILO: A Lightweight Perceptual Quality Metric for Image and Latent-Space Optimization
Authors: Uğur Çoğalan, Mojtaba Bemana, Karol Myszkowski, Hans-Peter Seidel, Colin Groth
Max Planck Institute for Informatics
"""

import torch
import math


class ScalerNetwork(torch.nn.Module):
    def __init__(self, chn_mid=32, use_sigmoid=True):
        super(ScalerNetwork, self).__init__()

        layers = [torch.nn.Conv2d(1, chn_mid, 1, stride=1, padding=0, bias=True),]
        layers += [torch.nn.LeakyReLU(0.2,True),]
        layers += [torch.nn.Conv2d(chn_mid, chn_mid, 1, stride=1, padding=0, bias=True),]
        layers += [torch.nn.LeakyReLU(0.2,True),]
        layers += [torch.nn.Conv2d(chn_mid, 1, 1, stride=1, padding=0, bias=True),]
        if(use_sigmoid):
            layers += [torch.nn.Sigmoid(),]
        self.model = torch.nn.Sequential(*layers)

    def forward(self, val):
        return self.model.forward(val)


class MaskFinder(torch.nn.Module):
    def __init__(self, input_channels, num_features=64):
        super(MaskFinder, self).__init__()

        self.netBasic = torch.nn.Sequential(
            torch.nn.Conv2d(in_channels=input_channels, out_channels=32, kernel_size=3, stride=1, padding=1),
            torch.nn.ReLU(inplace=False),
            torch.nn.Conv2d(in_channels=32, out_channels=64, kernel_size=3, stride=1, padding=1),
            torch.nn.ReLU(inplace=False),
            torch.nn.Conv2d(in_channels=64, out_channels=32, kernel_size=3, stride=1, padding=1),
            torch.nn.ReLU(inplace=False),
            torch.nn.Conv2d(in_channels=32, out_channels=16, kernel_size=3, stride=1, padding=1),
            torch.nn.ReLU(inplace=False),
            torch.nn.Conv2d(in_channels=16, out_channels=1, kernel_size=3, stride=1, padding=1)
        )

        self.sigmoid = torch.nn.Sigmoid()

    def forward(self, inputChannels):
        out_net = self.netBasic(inputChannels)

        out = self.sigmoid(out_net)

        return out


class MILO(torch.nn.Module):
    def __init__(self):

        super(MILO, self).__init__()

        # Init All Components
        self.cuda()

        self.mask_finder_1 = MaskFinder(7).cuda()

        self.mask_finder_1.requires_grad = False
        self.number_of_scales = 3

        self.scaler_network = ScalerNetwork()

        self.load_state_dict(torch.hub.load_state_dict_from_url('https://github.com/ugurcogalan06/MILO/raw/647c42fc93548a4b57e86af1adc5494bb9f0b782/weights/MILO.pth', map_location='cpu', weights_only=True), strict=True)


    def mask_generator(self, x, y):
        B, C, H, W = y.shape[0:4]

        refScale = [x]
        distScale = [y]

        for intLevel in range(self.number_of_scales):
            refScale.insert(0, torch.nn.functional.avg_pool2d(input=refScale[0], kernel_size=2, stride=2,
                                                              count_include_pad=False))
            distScale.insert(0, torch.nn.functional.avg_pool2d(input=distScale[0], kernel_size=2, stride=2,
                                                               count_include_pad=False))

        mask = refScale[0].new_zeros([refScale[0].shape[0], 1, int(math.floor(refScale[0].shape[2] / 2.0)),
                                      int(math.floor(refScale[0].shape[3] / 2.0))])

        for intLevel in range(len(refScale)):
            maskUpsampled = torch.nn.functional.interpolate(input=mask, scale_factor=2, mode='bilinear',
                                                            align_corners=True)

            if maskUpsampled.shape[2] != refScale[intLevel].shape[2]: maskUpsampled = torch.nn.functional.pad(
                input=maskUpsampled, pad=[0, 0, 0, 1], mode='replicate')
            if maskUpsampled.shape[3] != refScale[intLevel].shape[3]: maskUpsampled = torch.nn.functional.pad(
                input=maskUpsampled, pad=[0, 1, 0, 0], mode='replicate')

            mask = self.mask_finder_1(
                torch.cat([refScale[intLevel], distScale[intLevel], maskUpsampled], 1)) + maskUpsampled

        return mask


    def forward(self, y, x):

        mask = self.mask_generator(x, y)

        score = ((mask * torch.abs(x - y))).mean()

        return score 

    def MOS_score(self, y, x):
        
        mask = self.mask_generator(x, y)

        score = ((mask * torch.abs(x - y))).mean()

        return 5 * (1 - self.scaler_network(score.reshape(1,1,1,1)))


    def MILO_map(self, y, x):

        C, H, W = x.shape[0:3]

        masks = self.mask_generator(x, y)

        return self.scaler_network((masks*torch.abs(x - y)).mean([1], keepdim=True)) - self.scaler_network(torch.tensor(0.0).cuda().reshape(1,1,1,1)), masks[0]
