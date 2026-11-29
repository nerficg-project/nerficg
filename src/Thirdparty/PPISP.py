"""
Thirdparty/PPSIP.py: post-processing module for common photometric variations from https://github.com/nv-tlabs/ppisp.
"""

import Framework

__extension_name__ = 'PPISP'
__install_command__ = [
    'pip', 'install',
    'git+https://github.com/nv-tlabs/ppisp@df33809f7b3b20ac06de088dfc871b144b8fb54d',  # 1.2.1, the unseen-camera fit uses its private regularization signature
    '--no-build-isolation',
]

try:
    from ppisp import PPISP, PPISPConfig, ppisp_apply, _PPISPRegularizationFunction
    from ppisp.report import export_ppisp_report
except ImportError:
    raise Framework.ExtensionError(name=__extension_name__, install_command=__install_command__)
