"""Training-only G loss, pinned to Ultralytics 8.4.236 single-class Detect."""
import torch
from ultralytics.utils.loss import v8DetectionLoss


def neighbors(gt):
    """Most overlapping *other* annotated GT per valid padded row."""
    lo,hi=gt[...,:2],gt[...,2:]
    area=(hi-lo).clamp_min(0).prod(-1)
    inter=(torch.minimum(hi[:,:,None],hi[:,None])-torch.maximum(lo[:,:,None],lo[:,None])).clamp_min(0).prod(-1)
    iou=inter/(area[:,:,None]+area[:,None]-inter).clamp_min(1e-6)
    iou=iou.masked_fill(torch.eye(gt.shape[1],device=gt.device,dtype=torch.bool),0)
    score,index=iou.max(2)
    return gt.gather(1,index[...,None].expand(-1,-1,4)),score


def penalty(pred,own,other,kind):
    """One term per positive. Preserve nonzero separation and legitimate GT overlap."""
    scale=(own[...,2:]-own[...,:2]).clamp_min(1).repeat(1,2)
    e=(pred-own)/scale
    if kind=='pair':
        # Directed projection of the 4-edge error onto the GT-to-neighbor displacement.
        # Changes orthogonal to the displacement remain governed by CIoU and DFL.
        direction=(other-own)/scale
        unit=direction/direction.norm(dim=-1,keepdim=True).clamp_min(.05)
        return (e*unit).sum(-1).relu().clamp_max(2)
    if kind=='direct':
        return e.abs().mean(-1).clamp_max(2)
    raise ValueError(kind)


class PairLoss(v8DetectionLoss):
    def __init__(self,model,kind):
        super().__init__(model)
        self.kind=kind

    def get_assigned_targets_and_loss(self,preds,batch,**kwargs):
        assigned,loss,items=super().get_assigned_targets_and_loss(preds,batch,**kwargs)
        fg,idx,_,points,stride=assigned
        if not batch['bboxes'].numel():
            return assigned,loss,items
        raw=torch.cat((batch['batch_idx'].reshape(-1,1),batch['cls'].reshape(-1,1),batch['bboxes']),1)
        h,w=preds['feats'][0].shape[-2:]
        scale=points.new_tensor([w,h,w,h],dtype=torch.float32)*self.stride[0]
        gt=self.preprocess(raw.to(self.device).float(),len(fg),scale_tensor=scale)[...,1:]
        other,overlap=neighbors(gt)
        batch_idx,anchor_idx=fg.nonzero(as_tuple=True)
        ids=idx[batch_idx,anchor_idx].long()
        own=gt[batch_idx,ids]
        peer=other[batch_idx,ids]
        weight=(overlap[batch_idx,ids]>=.3).float()
        # Same positive set, normalization and coefficient for the direct ablation.
        dist=preds['boxes'].transpose(1,2)[batch_idx,anchor_idx].float()
        with torch.autocast(device_type=dist.device.type,enabled=False):
            box=self.bbox_decode(points[anchor_idx].float(),dist[None])[0]*stride[anchor_idx].float()
            aux=(penalty(box,own,peer,self.kind)*weight).sum()/weight.sum().clamp_min(1)
        loss[0]=loss[0]+.5*aux
        items[self.loss_names[0]]=loss[0].detach()
        return assigned,loss,items


def install(kind):
    """Process-local factory. No new inference modules or changes to saved layers."""
    from ultralytics.nn.tasks import DetectionModel
    if kind not in ('direct','pair'):
        raise ValueError(kind)
    DetectionModel.init_criterion=lambda self: PairLoss(self,kind)
