"""
Thirdparty/RoMaV2.py: Dense feature matching from https://github.com/Parskatt/RoMaV2.
Note: RoMa v2 itself is MIT-licensed, but its pretrained weights contain DINOv3 weights, which are subject to the DINOv3 License (https://ai.meta.com/resources/models-and-libraries/dinov3-license/).
"""

import Framework

__extension_name__ = 'romav2'
__install_command__ = [
    'pip', 'install',
    'romav2==2.0.1',
]

try:
    from romav2 import RoMaV2
except ImportError:
    raise Framework.ExtensionError(name=__extension_name__, install_command=__install_command__)
