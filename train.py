"""
DEIM: DETR with Improved Matching for Fast Convergence
Copyright (c) 2024 The DEIM Authors. All Rights Reserved.
---------------------------------------------------------------------------------
Modified from RT-DETR (https://github.com/lyuwenyu/RT-DETR)
Copyright (c) 2023 lyuwenyu. All Rights Reserved.

Modified: train / calibrate / test three-stage pipeline.
"""
import warnings
warnings.filterwarnings('ignore')

import os
# os.environ["CUDA_VISIBLE_DEVICES"] = "0"
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
import sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))

import json
import argparse

from engine.logger_module import get_logger
from engine.extre_module.torch_utils import check_cuda
from engine.misc import dist_utils
from engine.core import YAMLConfig, yaml_utils
from engine.solver import TASKS

RED, GREEN, BLUE, YELLOW, ORANGE, RESET = "\033[91m", "\033[92m", "\033[94m", "\033[93m", "\033[38;5;208m", "\033[0m"
logger = get_logger(__name__)
debug = False

if debug:
    import torch
    def custom_repr(self):
        return f'{{Tensor:{tuple(self.shape)}}} {original_repr(self)}'
    original_repr = torch.Tensor.__repr__
    torch.Tensor.__repr__ = custom_repr


# ---------------------------------------------------------------------------
# 阶段定义：train -> calibrate -> test
# ---------------------------------------------------------------------------
STAGE_TRAIN     = 'train'
STAGE_CALIBRATE = 'calibrate'
STAGE_TEST      = 'test'


def _run_train(solver, cfg_str):
    """阶段 1：训练"""
    logger.info(f"{GREEN}[Stage: TRAIN]{RESET} start training")
    solver.fit(cfg_str)
    logger.info(f"{GREEN}[Stage: TRAIN]{RESET} done")


def _run_calibrate(solver):
    """阶段 2：校准（原验证阶段，重命名为 calibrate）

    说明：
      - 原代码中的 solver.val() 本质是对验证集做前向评估，
        用于选择 best checkpoint / 统计指标。
      - 这里统一改称"校准(calibrate)"，语义上对应校准集评估。
    """
    logger.info(f"{BLUE}[Stage: CALIBRATE]{RESET} start calibration")
    solver.calibrate()   # 需在 solver 中提供 calibrate()；若沿用旧实现可映射到 val()
    logger.info(f"{BLUE}[Stage: CALIBRATE]{RESET} done")


def _run_test(solver, args):
    """阶段 3：测试

    若提供 --path，则使用 onnx/engine 模型做测试；否则用 PyTorch 权重测试。
    """
    logger.info(f"{ORANGE}[Stage: TEST]{RESET} start testing")
    if args.path:
        solver.test_onnx_engine()
    else:
        solver.test()
    logger.info(f"{ORANGE}[Stage: TEST]{RESET} done")


def main(args) -> None:
    """main
    """
    dist_utils.setup_distributed(args.print_rank, args.print_method, seed=args.seed)
    check_cuda()

    # tuning 与 resume 互斥（原逻辑保留）
    assert not all([args.tuning, args.resume]), \
        'Only support from_scrach or resume or tuning at one time'

    # 解析 CLI 覆盖项
    update_dict = yaml_utils.parse_cli(args.update)
    update_dict.update({k: v for k, v in args.__dict__.items()
                        if k not in ['update', ] and v is not None})

    cfg = YAMLConfig(args.config, **update_dict)

    if args.resume or args.tuning:
        if 'HGNetv2' in cfg.yaml_cfg:
            cfg.yaml_cfg['HGNetv2']['pretrained'] = False

    cfg_str = json.dumps(cfg.__dict__, indent=4, ensure_ascii=False)
    print(GREEN + cfg_str + RESET)

    solver = TASKS[cfg.yaml_cfg['task']](cfg)

    # -----------------------------------------------------------------------
    # 三阶段调度
    # -----------------------------------------------------------------------
    if args.test_only:
        # 仅测试（对应原 --test-only 语义）
        _run_test(solver, args)
        dist_utils.cleanup()
        return

    # 阶段 1：训练
    if not args.calibrate_only:
        _run_train(solver, cfg_str)

    # 阶段 2：校准
    if args.calibrate or args.calibrate_only or args.test:
        _run_calibrate(solver)

    # 阶段 3：测试
    if args.test:
        _run_test(solver, args)

    dist_utils.cleanup()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()

    # priority 0
    parser.add_argument('-c', '--config', type=str, required=True)
    parser.add_argument('-r', '--resume', type=str, help='resume from checkpoint')
    parser.add_argument('-t', '--tuning', type=str, help='tuning from checkpoint')
    parser.add_argument('-d', '--device', type=str, help='device',)
    parser.add_argument('--seed', type=int, help='exp reproducibility')
    parser.add_argument('--use-amp', action='store_true', help='auto mixed precision training')
    parser.add_argument('--output-dir', type=str, help='output directoy')
    parser.add_argument('--summary-dir', type=str, help='tensorboard summry')

    # ---- 三阶段开关 ----
    parser.add_argument('--calibrate', action='store_true', default=False,
                        help='run calibration stage after training (post-training evaluation)')
    parser.add_argument('--calibrate-only', action='store_true', default=False,
                        help='only run calibration stage (skip training)')
    parser.add_argument('--test', action='store_true', default=False,
                        help='run test stage after training/calibration')
    parser.add_argument('--test-only', action='store_true', default=False,
                        help='only run test stage (skip training & calibration)')

    parser.add_argument('-p', '--path', type=str,
                        help='onnx/engine model path, used in test stage')

    # priority 1
    parser.add_argument('-u', '--update', nargs='+', help='update yaml config')

    # env
    parser.add_argument('--print-method', type=str, default='builtin', help='print method')
    parser.add_argument('--print-rank', type=int, default=0, help='print rank id')

    parser.add_argument('--local-rank', type=int, help='local rank id')
    args = parser.parse_args()

    main(args)