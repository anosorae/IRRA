import os
import os.path as op
import time
import random
import numpy as np
import torch

from datasets import build_dataloader
from processor.processor import do_train
from utils.checkpoint import Checkpointer
from utils.iotools import save_train_configs
from utils.logger import setup_logger
from solver import build_optimizer, build_lr_scheduler
from model import build_model
from utils.metrics import Evaluator
from utils.options import get_args
from utils.comm import get_rank, synchronize


def set_seed(seed=0):
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = True


def init_distributed(args):
    num_gpus = int(os.environ.get("WORLD_SIZE", "1"))
    args.distributed = num_gpus > 1
    if args.distributed:
        torch.cuda.set_device(args.local_rank)
        torch.distributed.init_process_group(backend="nccl", init_method="env://")
        synchronize()
    return num_gpus


if __name__ == '__main__':
    args = get_args()
    set_seed(1 + get_rank())

    # init DDP (if any)
    num_gpus = init_distributed(args)

    # device
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # run directory
    cur_time = time.strftime("%Y%m%d_%H%M%S", time.localtime())
    args.output_dir = op.join(args.output_dir, args.dataset_name, f'{cur_time}_{args.name}')

    # logger & configs
    logger = setup_logger('IRRA', save_dir=args.output_dir, if_train=args.training, distributed_rank=get_rank())
    logger.info("Using {} GPUs".format(num_gpus))
    logger.info(f"Device: {device}")
    logger.info(str(args).replace(',', '\n'))
    save_train_configs(args.output_dir, args)

    # dataloaders
    train_loader, val_img_loader, val_txt_loader, num_classes = build_dataloader(args)

    # model
    model = build_model(args, num_classes)
    logger.info('Total params: %2.fM' % (sum(p.numel() for p in model.parameters()) / 1000000.0))
    model.to(device)

    # DDP wrap
    if args.distributed:
        model = torch.nn.parallel.DistributedDataParallel(
            model,
            device_ids=[args.local_rank],
            output_device=args.local_rank,
            broadcast_buffers=False,
        )

    # optim & sched
    optimizer = build_optimizer(args, model)
    scheduler = build_lr_scheduler(args, optimizer)

    # helpers
    is_master = get_rank() == 0
    checkpointer = Checkpointer(model, optimizer, scheduler, args.output_dir, is_master)
    evaluator = Evaluator(val_img_loader, val_txt_loader)

    # resume
    start_epoch = 1
    if getattr(args, "resume", False):
        checkpoint = checkpointer.resume(getattr(args, "resume_ckpt_file", ""))
        start_epoch = checkpoint.get('epoch', start_epoch)

    # train
    do_train(start_epoch, args, model, train_loader, evaluator, optimizer, scheduler, checkpointer)