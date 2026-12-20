"""Count training-only candidate conflicts without modifying assignments."""
import time
from pathlib import Path
import torch
from ultralytics.utils.tal import TaskAlignedAssigner


def attach(model, path):
    original = TaskAlignedAssigner.select_highest_overlaps
    counts = []

    def observe(self, mask_pos, *args, **kwargs):
        result = original(self, mask_pos, *args, **kwargs)
        if counts:
            n = mask_pos.sum(1)
            counts[0] += torch.stack(((n > 0).sum(), (n > 1).sum(),
                                     ((mask_pos.sum(2) > 0) & (result[2].sum(2) == 0)).sum()))
        return result

    def begin(trainer):
        counts[:] = [torch.zeros(3, dtype=torch.long, device=trainer.device)]

    def finish(trainer):
        path.parent.mkdir(exist_ok=True, parents=True)
        with path.open("a") as stream:
            if stream.tell() == 0:
                print("epoch,positive_anchors,shared_anchors,gt_losing_all", file=stream)
            print(trainer.epoch + 1, *counts.pop().tolist(), sep=",", file=stream)

    def budget(trainer):
        deadline = Path("state/deadline")
        if deadline.exists() and time.time() >= int(deadline.read_text()) - 1800:
            trainer.stop = True

    model.add_callback("on_train_epoch_end", budget)
    TaskAlignedAssigner.select_highest_overlaps = observe
    model.add_callback("on_train_epoch_start", begin)
    model.add_callback("on_train_epoch_end", finish)
