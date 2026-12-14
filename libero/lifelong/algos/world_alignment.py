"""Re-estimate an output readout from paired measurements of the same raw frames, per camera."""
import torch


class Readout:
    def __init__(self, prev, now, counts, strength=.1):
        assert prev.shape == now.shape and sum(counts) == len(prev)
        self.d = prev.size(1)//4
        # The two times of a view use the same encoder. Fit both in one solve.
        weights, offsets = [], []
        for src, dst in zip(prev.split(counts), now.split(counts)):
            src, dst = [v.reshape(-1,2,2,self.d).transpose(0,1).reshape(2,-1,self.d).float()
                        for v in (src,dst)]
            mx, my = src.mean(1,keepdim=True), dst.mean(1,keepdim=True)
            x, y = src-mx, dst-my
            gram = x@x.transpose(-1,-2)
            ridge = strength*gram.diagonal(dim1=-2,dim2=-1).mean(1).clamp(min=1e-8)
            coef = torch.linalg.solve(gram+ridge[:,None,None]*torch.eye(x.size(1),device=x.device),y)
            w = x.transpose(-1,-2)@coef
            weights.append(w)
            offsets.append(my-mx@w)
        self.w, self.b = torch.stack(weights), torch.stack(offsets)

    def __call__(self, z, task):
        """For the policy batch, each observation has one corresponding readout."""
        return (z.reshape(-1,2,2,self.d)@self.w[task]+self.b[task]).flatten(1)

    def ordered(self, z, task):
        """For end-of-task distillation, reuse the readout over all the members of each task."""
        assert torch.all(task[1:] >= task[:-1])
        out = []
        for t, part in enumerate(z.split(torch.bincount(task).tolist())):
            # One matrix per camera. Broadcasting matmul across observations can
            # materialize gigabytes of repeated 512 x 512 weights on CUDA.
            views = part.reshape(-1, 2, 2, self.d).transpose(0, 1)
            mapped = torch.bmm(views.flatten(1, 2), self.w[t]) + self.b[t]
            out.append(mapped.view_as(views).transpose(0, 1).flatten(1))
        return torch.cat(out)


@torch.no_grad()
def refresh(algo, current=None):
    if current is None:
        was_training = algo.policy.training
        algo.policy.eval()
        current = torch.cat([algo.policy.encode_latents(b)[0][:,:algo._image_dim()] for b in algo.seed_batches])
        algo.policy.train(was_training)
    if algo.world_source is None:
        algo.world_source = current.contiguous()
    else:
        counts = torch.bincount(algo.seed_task).tolist()
        algo.world_readout = Readout(algo.world_source, current, counts)
