import logging
import time
import torch
from utils.meter import AverageMeter
from utils.metrics import Evaluator
from utils.comm import get_rank, synchronize
from torch.utils.tensorboard import SummaryWriter
from prettytable import PrettyTable


def do_train(start_epoch, args, model, train_loader, evaluator, optimizer,
             scheduler, checkpointer):

    log_period = args.log_period
    eval_period = args.eval_period
    device = "cuda" if torch.cuda.is_available() else "cpu"
    num_epoch = args.num_epoch
    arguments = {}
    arguments["num_epoch"] = num_epoch
    arguments["iteration"] = 0

    logger = logging.getLogger("IRRA.train")
    logger.info('start training')

    meters = {
        "loss": AverageMeter(),
        "sdm_loss": AverageMeter(),
        "itc_loss": AverageMeter(),
        "id_loss": AverageMeter(),
        "mlm_loss": AverageMeter(),
        "img_acc": AverageMeter(),
        "txt_acc": AverageMeter(),
        "mlm_acc": AverageMeter(),
        # attribute-aware meters
        "attr_total": AverageMeter(),
        "attr_pos": AverageMeter(),
        "attr_neg": AverageMeter(),
        "attr_cls": AverageMeter(),
        # pair-level meters
        "pair_align_loss": AverageMeter(),
        "pair_color_loss": AverageMeter(),
        "pair_item_loss": AverageMeter(),
        "pair_pos_loss": AverageMeter(),
        "pair_color_acc": AverageMeter(),
        "pair_item_acc": AverageMeter(),
        "pair_pos_acc": AverageMeter(),
    }

    tb_writer = SummaryWriter(log_dir=args.output_dir)

    best_top1 = 0.0

    # helper to safely convert possible tensor-like to float scalar
    def _to_scalar(x):
        try:
            if isinstance(x, torch.Tensor):
                return x.item()
            return float(x)
        except Exception:
            return 0.0

    # train
    for epoch in range(start_epoch, num_epoch + 1):
        start_time = time.time()
        for meter in meters.values():
            meter.reset()
        model.train()

        for n_iter, batch in enumerate(train_loader):
            # move batch to device
            batch = {k: v.to(device) for k, v in batch.items()}

            # If attribute loss is enabled but dataset hasn't provided phrase fields,
            # inject debug placeholders so forward won't crash. This produces no attr
            # supervision because labels are -1, but it allows testing the code path.
            if (getattr(args, 'use_attr_loss', False) or ('attr' in getattr(args, 'loss_names', ''))) \
                    and (('phrase_feats' not in batch) or ('phrase_mask' not in batch) or ('phrase_attr_labels' not in batch)):
                B = batch['images'].shape[0]
                M = getattr(args, 'max_phrases', 6)   # default max phrase slots
                # If model is wrapped in DistributedDataParallel, model may be module
                embed_dim = getattr(model, 'embed_dim', None)
                if embed_dim is None and hasattr(model, 'module'):
                    embed_dim = getattr(model.module, 'embed_dim', None)
                if embed_dim is None:
                    # fallback default
                    embed_dim = getattr(args, 'embed_dim', 512)

                device_tensor = batch['images'].device
                batch['phrase_feats'] = torch.zeros((B, M, embed_dim), device=device_tensor, dtype=torch.float32)
                batch['phrase_mask'] = torch.zeros((B, M), dtype=torch.bool, device=device_tensor)
                batch['phrase_attr_labels'] = -1 * torch.ones((B, M), dtype=torch.long, device=device_tensor)

            # forward
            ret = model(batch)

            # include standard "*_loss" keys and any attribute-related losses (keys starting with 'attr_')
            total_loss = sum([v for k, v in ret.items() if (("loss" in k) or k.startswith('attr_'))])

            batch_size = batch['images'].shape[0]
            # update meters (use _to_scalar to handle tensors or scalars)
            meters['loss'].update(_to_scalar(total_loss), batch_size)
            meters['sdm_loss'].update(_to_scalar(ret.get('sdm_loss', 0)), batch_size)
            meters['itc_loss'].update(_to_scalar(ret.get('itc_loss', 0)), batch_size)
            meters['id_loss'].update(_to_scalar(ret.get('id_loss', 0)), batch_size)
            meters['mlm_loss'].update(_to_scalar(ret.get('mlm_loss', 0)), batch_size)

            meters['img_acc'].update(_to_scalar(ret.get('img_acc', 0)), batch_size)
            meters['txt_acc'].update(_to_scalar(ret.get('txt_acc', 0)), batch_size)
            meters['mlm_acc'].update(_to_scalar(ret.get('mlm_acc', 0)), 1)

            # --- update attribute-aware meters if present ---
            meters['attr_total'].update(_to_scalar(ret.get('attr_total', 0.0)), batch_size)
            meters['attr_pos'].update(_to_scalar(ret.get('attr_pos', 0.0)), batch_size)
            meters['attr_neg'].update(_to_scalar(ret.get('attr_neg', 0.0)), batch_size)
            meters['attr_cls'].update(_to_scalar(ret.get('attr_cls', 0.0)), batch_size)
            # --------------------------------------------------

            meters['pair_align_loss'].update(_to_scalar(ret.get('pair_align_loss', 0.0)), batch_size)
            meters['pair_color_loss'].update(_to_scalar(ret.get('pair_color_loss', 0.0)), batch_size)
            meters['pair_item_loss'].update(_to_scalar(ret.get('pair_item_loss', 0.0)), batch_size)
            meters['pair_pos_loss'].update(_to_scalar(ret.get('pair_pos_loss', 0.0)), batch_size)
            meters['pair_color_acc'].update(_to_scalar(ret.get('pair_color_acc', 0.0)), batch_size)
            meters['pair_item_acc'].update(_to_scalar(ret.get('pair_item_acc', 0.0)), batch_size)
            meters['pair_pos_acc'].update(_to_scalar(ret.get('pair_pos_acc', 0.0)), batch_size)

            optimizer.zero_grad()
            total_loss.backward()
            optimizer.step()
            synchronize()

            if (n_iter + 1) % log_period == 0:
                info_str = f"Epoch[{epoch}] Iteration[{n_iter + 1}/{len(train_loader)}]"
                # log loss and acc info
                for k, v in meters.items():
                    if v.avg > 0:
                        info_str += f", {k}: {v.avg:.4f}"
                info_str += f", Base Lr: {scheduler.get_lr()[0]:.2e}"
                logger.info(info_str)

        tb_writer.add_scalar('lr', scheduler.get_lr()[0], epoch)
        # temperature: use latest 'ret' from last batch
        if 'temperature' in ret:
            tb_writer.add_scalar('temperature', _to_scalar(ret['temperature']), epoch)
        for k, v in meters.items():
            if v.avg > 0:
                tb_writer.add_scalar(k, v.avg, epoch)

        scheduler.step()
        if get_rank() == 0:
            end_time = time.time()
            time_per_batch = (end_time - start_time) / (n_iter + 1)
            logger.info(
                "Epoch {} done. Time per batch: {:.3f}[s] Speed: {:.1f}[samples/s]"
                .format(epoch, time_per_batch,
                        train_loader.batch_size / time_per_batch))
        if epoch % eval_period == 0:
            if get_rank() == 0:
                logger.info("Validation Results - Epoch: {}".format(epoch))
                if args.distributed:
                    top1 = evaluator.eval(model.module.eval())
                else:
                    top1 = evaluator.eval(model.eval())

                torch.cuda.empty_cache()
                if best_top1 < top1:
                    best_top1 = top1
                    arguments["epoch"] = epoch
                    checkpointer.save("best", **arguments)
    if get_rank() == 0:
        logger.info(f"best R1: {best_top1} at epoch {arguments.get('epoch', -1)}")


def do_inference(model, test_img_loader, test_txt_loader):

    logger = logging.getLogger("IRRA.test")
    logger.info("Enter inferencing")

    evaluator = Evaluator(test_img_loader, test_txt_loader)
    top1 = evaluator.eval(model.eval())