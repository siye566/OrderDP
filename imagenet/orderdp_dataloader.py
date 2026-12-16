"""ImageNet OrderDP dataloader (ICLR 2026, arXiv:2606.08574).

Formula/code map (mirrors cifar/orderDP/orderDP.py and paper Algorithm 1):
  Algorithm 1 L3 (uniform candidate pool S_t, |S_t|=s)  -> OrderDP.prune(): np.random.choice
  Algorithm 1 L4-5 (Top-q selection Q_t)                -> OrderDP.prune(): torch.topk
  Eq. (3) gamma_j = P((j) in Q_t)                       -> orderdp_gamma_weights() in cifar/orderDP/orderDP.py
  Algorithm 1 L7/L11 (subgradient + score refresh)      -> OrderDP.__setscore__() / training script
  Eq. (4) Theorem 1 unbiasedness for L_q                -> comment on OrderDP.__setscore__
  Eq. (6) / Thm.4 convergence & generalization bounds   -> OrderDPSampler.stop_prune comment
"""
import os
import torch
import numpy as np
import torchvision
import math
import time
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms, utils
from collections import defaultdict
from torch.utils.data import Dataset, Sampler
from torch.utils.data.distributed import DistributedSampler
from operator import itemgetter
from typing import Iterator, List, Optional, Union

class OrderDP(Dataset):
    def __init__(self, dataset, random_len_ratio: float = 0.75, top_q_ratio: float = 0.85, ratio = 0.5, num_epoch=None, delta = None):
        self.dataset = dataset
        self.ratio = ratio
        self.num_epoch = num_epoch
        # Algorithm 1: exploration size s = |S_t| = random_len_ratio * |D|
        #              exploitation size q = |Q_t| = top_q_ratio * s
        # Exact pruning ratio = 1 - q/n (paper Sec. 2.1).
        self.random_len = int(random_len_ratio * len(self.dataset))
        print(len(self.dataset))
        self.top_q = int(top_q_ratio * self.random_len)
        self.delta = delta
        # Paper Eq. (1) / Algorithm 1 L1: score H_1(theta_1, z_i) = per-sample loss.
        self.scores = torch.ones([len(self.dataset)])
        self.transform = dataset.transform
        self.weights = np.ones(len(self.dataset))
        self.save_num = 0

    def __setscore__(self, indices, values):
        # Algorithm 1 L11: H_{t+1}(theta_{t+1}, z_i) = L_i(theta_t, z_i) for i in Q_t
        # Only retained samples refresh scores; others keep H_t (Eq. 4 Theorem 1
        # defines the surrogate loss L_q built from these order statistics).
        self.scores[indices] = torch.from_numpy(values)

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, index):
        data, target = self.dataset[index]
        weight = self.weights[index]
        return data, target, index, weight

    def prune(self):
        # prune samples that are well learned, rebalence the weight by scaling up remaining
        # well learned samples' learning rate to keep estimation about the same
        # for the next version, also consider new class balance
        # Algorithm 1 L3: uniform exploration - draw candidate pool S_t, |S_t| = s,
        # without replacement from D.
        selected_indices = np.random.choice(len(self.dataset), 
            self.random_len, replace=False)
        # Algorithm 1 L4-5: Top-q exploitation by score (argmax_{|Q|=q} sum_{i in Q} H_t).
        # The inclusion probability of rank j is gamma_j (Eq. 3), giving
        # E[g_tilde] in partial L_q(theta) (Theorem 1 / Eq. 4).
        top_indices = torch.topk(self.scores[selected_indices],self.top_q, dim=0, largest=True, sorted=False)[1]
        result_indices = selected_indices[top_indices]
        print('Cut {} samples for next iteration'.format(len(self.dataset)-len(result_indices)))
        self.save_num += len(self.dataset) - len(result_indices)
        np.random.shuffle(result_indices)
        # b = self.scores<self.scores.mean()
        # well_learned_samples = np.where(b)[0]
        # pruned_samples=np.where(np.invert(b))[0]
        # selected = np.random.choice(well_learned_samples, int(self.ratio*len(well_learned_samples)))
        # self.reset_weights()
        # if len(selected)>0:
        #     self.weights[selected]=1/self.ratio
        #     pruned_samples=np.append(pruned_samples,selected)
        # print('Cut {} samples for next iteration'.format(len(self.dataset)-len(pruned_samples)))
        # self.save_num += len(self.dataset)-len(pruned_samples)
        # np.random.shuffle(pruned_samples)
        return result_indices #pruned_samples

    def pruning_sampler(self):
        return OrderDPSampler(self, self.num_epoch, self.delta)

    def no_prune(self):
        samples = list(range(len(self.dataset)))
        np.random.shuffle(samples)
        return samples

    def mean_score(self):
        return self.scores.mean()

    def normal_sampler_no_prune(self):
        return OrderDPSampler(self.no_prune)

    def get_weights(self,indexes):
        return self.weights[indexes]

    def total_save(self):
        return self.save_num

    def reset_weights(self):
        self.weights = np.ones(len(self.dataset))



class OrderDPSampler():
    def __init__(self, orderdp_dataset, num_epoch = math.inf, delta = 1):
        self.orderdp_dataset = orderdp_dataset
        self.seq = None
        self.stop_prune = num_epoch * delta
        self.seed = 0
        self.reset()

    def reset(self):
        np.random.seed(self.seed)
        self.seed+=1
        self.seq = self.orderdp_dataset.prune()
        # if self.seed>self.stop_prune:
        #     if self.seed <= self.stop_prune+1:
        #         self.orderdp_dataset.reset_weights()
        #     self.seq = self.orderdp_dataset.no_prune()
        # else:
        #     self.seq = self.orderdp_dataset.prune()
        self.ite = iter(self.seq)
        self.new_length = len(self.seq)

    def __next__(self):
        try:
            nxt = next(self.ite)
            return nxt
        except StopIteration:
            self.reset()
            raise StopIteration

    def __len__(self):
        return len(self.seq)

    def __iter__(self):
        # NOTE(compat PyTorch >= 2.4): BatchSampler calls iter(sampler) per batch.
        # Returning self would re-run iter(self.seq) without resetting, which is
        # equivalent here (same seq); kept for backwards compatibility.
        self.ite = iter(self.seq)
        return self

class DatasetFromSampler(Dataset):
    """Dataset to create indexes from `Sampler`.
    Args:
        sampler: PyTorch sampler
    """

    def __init__(self, sampler: Sampler):
        """Initialisation for DatasetFromSampler."""
        self.sampler = sampler
        self.sampler_list = None

    def __getitem__(self, index: int):
        """Gets element of the dataset.
        Args:
            index: index of the element in the dataset
        Returns:
            Single element by index
        """
        if self.sampler_list is None:
            self.sampler_list = list(self.sampler)
        return self.sampler_list[index]

    def __len__(self) -> int:
        """
        Returns:
            int: length of the dataset
        """
        return len(self.sampler)

class DistributedSamplerWrapper(DistributedSampler):
    """
    Wrapper over `Sampler` for distributed training.
    Allows you to use any sampler in distributed mode.
    It is especially useful in conjunction with
    `torch.nn.parallel.DistributedDataParallel`. In such case, each
    process can pass a DistributedSamplerWrapper instance as a DataLoader
    sampler, and load a subset of subsampled data of the original dataset
    that is exclusive to it.
    .. note::
        Sampler can change size during training.
    """

    def __init__(
        self,
        sampler,
        num_replicas: Optional[int] = None,
        rank: Optional[int] = None,
        shuffle: bool = True,
    ):
        """
        Args:
            sampler: Sampler used for subsampling
            num_replicas (int, optional): Number of processes participating in
                distributed training
            rank (int, optional): Rank of the current process
                within ``num_replicas``
            shuffle (bool, optional): If true (default),
                sampler will shuffle the indices
        """
        super(DistributedSamplerWrapper, self).__init__(
            DatasetFromSampler(sampler),
            num_replicas=num_replicas,
            rank=rank,
            shuffle=shuffle,
        )
        self.sampler = sampler

    def __iter__(self) -> Iterator[int]:
        """Iterate over sampler.
        Returns:
            python iterator
        """
#         self.sampler.reset()
        self.dataset = DatasetFromSampler(self.sampler)
        if self.drop_last and len(self.dataset) % self.num_replicas != 0:  # type: ignore[arg-type]
            # Split to nearest available length that is evenly divisible.
            # This is to ensure each rank receives the same amount of data when
            # using this Sampler.
            self.num_samples = math.ceil(
                (len(self.dataset) - self.num_replicas) / self.num_replicas  # type: ignore[arg-type]
            )
        else:
            self.num_samples = math.ceil(len(self.dataset) / self.num_replicas)  # type: ignore[arg-type]
        self.total_size = self.num_samples * self.num_replicas
        indexes_of_indexes = super().__iter__()
        subsampler_indexes = self.dataset
        return iter(itemgetter(*indexes_of_indexes)(subsampler_indexes))


@torch.no_grad()
def concat_all_gather(tensor, dim=0):
    """
    Performs all_gather operation on the provided tensors.
    *** Warning ***: torch.distributed.all_gather has no gradient.
    """
    tensors_gather = [torch.ones_like(tensor) for _ in range(torch.distributed.get_world_size())]
    torch.distributed.all_gather(tensors_gather, tensor, async_op=False)
    output = torch.cat(tensors_gather, dim=dim)
    return output

def is_master():
    if not torch.distributed.is_available():
        return True

    if not torch.distributed.is_initialized():
        return True

    if torch.distributed.get_rank()==0:
        return True

    return False

def split_index(t):
    low_mask = 0b111111111111111
    low = torch.tensor([x&low_mask for x in t])
    high = torch.tensor([(x>>15)&low_mask for x in t])
    return low,high

def recombine_index(low,high):
    original_tensor = torch.tensor([(high[i]<<15)+low[i] for i in range(len(low))])
    return original_tensor