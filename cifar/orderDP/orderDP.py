"""OrderDP: Ordered Dynamic Data Pruning (ICLR 2026, arXiv:2606.08574).

Paper formula <-> code map (full line-level table in docs/formula_code_map.md):
  Eq. (1)  L(theta) = 1/n * sum_i L_i(theta, z_i)            -> OrderDP.__init__: self.scores (H_1 = per-sample loss)
  Eq. (3)  gamma_j = sum_l C(j-1,l-1)C(n-j,s-l) / C(n,s)     -> orderdp_gamma_weights()
  Eq. (4)  E[g_tilde_t] in partial L_q(theta_t) (Theorem 1)  -> OrderDP.update() / OrderDP.prune()
  Eq. (5)  lim n*gamma_j = gamma(z); 1-gamma(z)/s = CDF Beta(q,s-q) -> normalized_surrogate_weights()
  Eq. (6)  convergence bound (Theorem 3)                     -> OrderDP.update() comment / stop_prune
  Thm. 4   generalization error bound (bias + unbiased term) -> OrderDP.prune() / update() comments
  Eq. (7)-(10) proof of Theorem 1 (selection probability)     -> orderdp_gamma_weights() / prune()
  Algorithm 1 lines 1-11                                      -> OrderDP.prune() / update() / IBSampler

The original public release is kept functionally unchanged; Chinese/English
comments were added so every paper formula can be located in code line by line.
"""
import math
import numpy as np
from typing import Iterator, Optional
import torch
from torch.utils.data.dataloader import _BaseDataLoaderIter
from torch.utils.data import Dataset, _DatasetKind
from torch.utils.data.distributed import DistributedSampler
from operator import itemgetter
import torch.distributed as dist
import warnings
from collections import defaultdict

__all__ = ['OrderDP', 'orderdp_gamma_weights', 'normalized_surrogate_weights']


def orderdp_gamma_weights(n: int, s: int, q: int) -> torch.Tensor:
    """Paper Eq. (3): gamma_j for j = 1..n (j is the 1-based loss rank).

    gamma_j = sum_{l = max(1, s - n + j)}^{min(q, j)}
                  C(j-1, l-1) * C(n-j, s-l) / C(n, s)

    Meaning: gamma_j = P((j) in Q_t), the probability that the sample whose
    loss has rank j (1 = largest loss) is selected into the Top-q exploitation
    set Q_t when the candidate pool S_t of size s is drawn uniformly without
    replacement from the n samples.

    Proof of Theorem 1 (Appendix A.1, Eq. 7-10): the sample (j) belongs to S_t
    with prob C(n-1,s-1)/C(n,s); given (j) in S_t, it is among Top-q iff at
    most q-1 of the j-1 larger-loss samples are in S_t, which yields
        P((j) in Q_t) = sum_{l=max(1,s-n+j)}^{min(q,j)} C(j-1,l-1)C(n-j,s-l)/C(n,s)
                      = gamma_j.
    Then E[g_tilde_t] = (1/q) * sum_j gamma_j * g_(j) in partial L_q(theta_t),
    i.e. Eq. (4) / Theorem 1: the pruned update is an unbiased subgradient of
        L_q(theta) = (1/q) * sum_{j=1}^n gamma_j * L_(j)(theta).   (Eq. 3)
    """
    denom = math.comb(n, s)
    weights = torch.zeros(n, dtype=torch.float64)
    for j in range(1, n + 1):
        l_lo = max(1, s - n + j)
        l_hi = min(q, j)
        total = 0
        for l in range(l_lo, l_hi + 1):
            total += math.comb(j - 1, l - 1) * math.comb(n - j, s - l)
        weights[j - 1] = total / denom
    return weights


def normalized_surrogate_weights(n: int, s: int, q: int) -> torch.Tensor:
    """Normalized weights gamma_j / q of the surrogate loss L_q (Eq. 3-5).

    Appendix A.2 proves sum_{j=1}^n gamma_j / q = 1, so {gamma_j / q} is a
    probability distribution over loss ranks. Proposition 2 / Eq. (5): for
    j, n -> infinity with j/n = z,
        gamma(z) = sum_{l=1}^q z^{l-1} (1-z)^{s-l} s! / ((l-1)! (s-l)!),
    and 1 - gamma(z)/s is the CDF of Beta(q, s-q).
    """
    return orderdp_gamma_weights(n, s, q) / float(q)


def info_hack_indices(self):
    with torch.autograd.profiler.record_function(self._profile_name):
        if self._sampler_iter is None:
            self._reset()  # type: ignore[call-arg]
        # Duck-typed check so subclasses/extensions (e.g. SC_OrderDP) work too.
        if hasattr(self._dataset, 'set_active_indices'):
            indices, data = self._next_data()
        else:
            data = self._next_data()
        self._num_yielded += 1
        if self._dataset_kind == _DatasetKind.Iterable and \
                self._IterableDataset_len_called is not None and \
                self._num_yielded > self._IterableDataset_len_called:
            warn_msg = ("Length of IterableDataset {} was reported to be {} (when accessing len(dataloader)), but {} "
                        "samples have been fetched. ").format(self._dataset, self._IterableDataset_len_called,
                                                                self._num_yielded)
            if self._num_workers > 0:
                warn_msg += ("For multiprocessing data-loading, this could be caused by not properly configuring the "
                                "IterableDataset replica at each worker.")
            warnings.warn(warn_msg)
        if hasattr(self._dataset, 'set_active_indices'):
            # Expose the sample indices of the yielded batch so that update()
            # can attribute per-sample losses back to scores H_t(theta_t, z_i).
            self._dataset.set_active_indices(indices)
        return data


_BaseDataLoaderIter.__next__ = info_hack_indices


@torch.no_grad()
def concat_all_gather(tensor, dim=0):
    """
    Performs all_gather operation on the provided tensors.
    *** Warning ***: torch.distributed.all_gather has no gradient.
    """
    tensors_gather = [torch.ones_like(tensor)
                      for _ in range(dist.get_world_size())]
    dist.all_gather(tensors_gather, tensor, async_op=False)
    output = torch.cat(tensors_gather, dim=dim)
    return output


class OrderDP(Dataset):
    """
    OrderDP aims to achieve lossless training speed up by randomly prunes a portion of less informative samples
    based on the loss distribution and rescales the gradients of the remaining samples to approximate the original
    gradient.

    .. note::.
        Dataset is assumed to be of constant size.

    Args:
        dataset: Dataset used for training.
        num_epochs (int): The number of epochs for pruning.
        prune_ratio (float, optional): The proportion of samples being pruned during training.
        delta (float, optional): The first delta * num_epochs the pruning process is conducted. It should be close to 1. Defaults to 0.875.
    """

    def __init__(self, dataset: Dataset, num_epochs: int, random_len_ratio: float = 0.75, top_q_ratio: float = 0.85,
                 prune_ratio: float = 0.5, delta: float = 0.875):
        self.dataset = dataset
        self.total = len(self.dataset)
        # Algorithm 1: exploration size s = |S_t| = random_len_ratio * |D|;
        # exploitation size q = |Q_t| = top_q_ratio * s.
        # Exact pruning ratio = 1 - (q/s)*(s/|D|) = 1 - q/|D| (paper Sec. 2.1).
        self.random_len = int(random_len_ratio * len(self.dataset))
        self.top_q = int(top_q_ratio * self.random_len)
        self.keep_ratio = min(1.0, max(1e-1, 1.0 - prune_ratio))
        self.num_epochs = num_epochs
        self.delta = delta
        # Paper Eq. (1): L(theta) = 1/n sum_i L_i(theta, z_i).
        # Algorithm 1 line 1: H_1(theta_1, z_i) holds per-sample losses as score.
        # Smaller value indicates the sample is better learned by the network;
        # initialised to 3, matching the public release.
        self.scores = torch.ones(len(self.dataset)) * 3
        self.num_pruned_samples = 0
        self.sample_usage = defaultdict(int)
        self.cur_batch_index = None

    def set_active_indices(self, cur_batch_indices: torch.Tensor):
        self.cur_batch_index = cur_batch_indices

    def update(self, values):
        """Algorithm 1 lines 7 & 11: subgradient of L_Q and score refresh.

        ``values`` are the unreduced per-sample losses L_i(theta_t, z_i) of the
        samples in the current batch (the retained set Q_t; the public release
        also yields a few tail samples when the epoch length is not divisible).

        * ``return values.mean()`` instantiates Algorithm 1 line 7:
              g_tilde_t in partial L_{Q_t}(theta_t),
              L_{Q_t}(theta_t) = (1/q) sum_{i in Q_t} L_i(theta_t, z_i).
          Theorem 1 / Eq. (4) proves E[g_tilde_t] in partial L_q(theta_t).
        * ``self.scores[indices] = loss_val`` is Algorithm 1 line 11:
              H_{t+1}(theta_{t+1}, z_i) = L_i(theta_t, z_i)  if i in Q_t,
              H_{t+1}(theta_{t+1}, z_i) = H_t(theta_t, z_i)  otherwise.
          Only retained samples refresh their scores (stale scores remain for
          unselected samples, which motivates the SC-OrderDP extension).
        """
        assert isinstance(values, torch.Tensor)
        batch_size = values.shape[0]
        assert len(self.cur_batch_index) == batch_size, 'not enough index'
        device = values.device

        indices = self.cur_batch_index.to(device)
        loss_val = values.detach().clone()
        self.cur_batch_index = []

        if dist.is_available() and dist.is_initialized():
            print('use multi gpu')
            iv = torch.cat([indices.view(1, -1), loss_val.view(1, -1)], dim=0)
            iv_whole_group = concat_all_gather(iv, 1)
            indices = iv_whole_group[0]
            loss_val = iv_whole_group[1]
        # Algorithm 1 line 11: refresh scores ONLY for samples in Q_t;
        # unselected samples keep their previous (stale) scores H_t.
        self.scores[indices.cpu().long()] = loss_val.cpu()
        # Optional importance re-scaling weights would multiply here:
        #   values.mul_(weights)   # see SC-OrderDP extension in docs/
        # Algorithm 1 line 7: subgradient of L_Q = (1/q) sum_{i in Q} L_i.
        # By Theorem 1 (Eq. 4), E[values.mean()] in partial L_q(theta_t).
        return values.mean()

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, index):
        # Return the global sample index together with (x, y) so the DataLoader
        # iterator can restore which samples form the batch (Algorithm 1 line 11).
        return index, self.dataset[index]

    def prune(self):
        """Algorithm 1 lines 3-5: Ordered Data Pruning selection for one step.

        Line 3: sample candidate batch S_t subset D uniformly, |S_t| = s.
        Lines 4-5: Q_t = argmax_{Q subset S_t, |Q|=q} sum_{i in Q} H_t(theta_t, z_i)
                   i.e. keep the Top-q samples with largest score.
        Eq. (3)-(4): the probability that the j-th ranked sample enters Q_t is
        gamma_j; thus the resulting subgradient is unbiased for L_q (Theorem 1).
        The exact prune ratio is 1 - q/n, controlled by (s, q) only.
        """
        # Algorithm 1 line 3: uniform random candidate batch S_t of size s,
        # sampled WITHOUT replacement from the whole dataset (exploration).
        selected_indices = np.random.choice(len(self.dataset),
            self.random_len, replace=False)
        if self.top_q == self.random_len:
            # Special case s = q: no pruning, Q_t = S_t. Then gamma_j/q = 1/n,
            # the surrogate L_q reduces to L and the bias term vanishes (Thm. 4).
            result_indices = selected_indices
        else:
            # Algorithm 1 lines 4-5: Top-q selection by score (argmax).
            # torch.topk implements argmax_{|Q|=q} sum_{i in Q} H_t.
            top_indices = torch.topk(self.scores[selected_indices], self.top_q, dim=0, largest=True, sorted=False)[1]
            result_indices = selected_indices[top_indices]

        # Bookkeeping: pruned sample count and usage histogram (paper Fig. 9-11).
        self.num_pruned_samples += len(self.dataset) - len(result_indices)
        for idx in result_indices:
            self.sample_usage[idx] += 1
        # Shuffle the retained set so that DataLoader batches are not ordered
        # by loss rank (the order of Q_t carries no information).
        np.random.shuffle(result_indices)

        return result_indices

    @property
    def sampler(self):
        sampler = IBSampler(self)
        print(dist.is_available(), dist.is_initialized())
        return sampler

    def no_prune(self):
        samples_indices = list(range(len(self)))
        np.random.shuffle(samples_indices)
        return samples_indices

    def mean_score(self):
        return self.scores.mean()

    def get_weights(self, indexes):
        return self.weights[indexes]

    def get_sample_usage(self):
        return self.sample_usage

    def get_pruned_count(self):
        return self.num_pruned_samples

    @property
    def stop_prune(self):
        # Release compatibility switch: after delta * num_epochs, IBSampler keeps
        # the same pruning rule (the paper's OrderDP needs no annealing; delta
        # defaults to 0.875 in the public release).
        return self.num_epochs * self.delta

    def reset_weights(self):
        self.weights[:] = 1


class IBSampler(object):
    def __init__(self, dataset: OrderDP):
        self.dataset = dataset
        self.stop_prune = dataset.stop_prune
        self.iterations = 0
        self.sample_indices = None
        self.iter_obj = None
        self.reset()

    def __getitem__(self, idx):
        return self.sample_indices[idx]

    def reset(self):
        # Called at every epoch by DataLoader; triggers one OrderDP.prune()
        # (Algorithm 1 lines 3-5) and fixes the retained subset for the epoch.
        np.random.seed(self.iterations)
        if self.iterations > self.stop_prune:
            self.sample_indices = self.dataset.prune()
        else:
            self.sample_indices = self.dataset.prune()
        self.iter_obj = iter(self.sample_indices)
        self.iterations += 1

    def __next__(self):
        return next(self.iter_obj)  # may raise StopIteration

    def __len__(self):
        return len(self.sample_indices)

    def __iter__(self):
        # NOTE(compat PyTorch >= 2.4): BatchSampler calls iter(sampler) for every
        # batch via itertools.islice; returning self would call __iter__ again
        # and reset the epoch selection. Return the underlying list_iterator so
        # reset() runs exactly once per epoch.
        self.reset()
        return self.iter_obj


class DistributedIBSampler(DistributedSampler):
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
    class DatasetFromSampler(Dataset):
        def __init__(self, sampler: IBSampler):
            self.dataset = sampler

        def reset(self):
            self.indices = None
            self.dataset.reset()

        def __len__(self):
            return len(self.dataset)

        def __getitem__(self, index: int):
            """Gets element of the dataset.
            Args:
                index: index of the element in the dataset
            Returns:
                Single element by index
            """
            return self.dataset[index]

    def __init__(self, dataset: IBSampler, num_replicas: Optional[int] = None,
                 rank: Optional[int] = None, shuffle: bool = True,
                 seed: int = 0, drop_last: bool = True) -> None:
        sampler = self.DatasetFromSampler(dataset)
        super(DistributedIBSampler, self).__init__(
            sampler, num_replicas, rank, shuffle, seed, drop_last)
        self.sampler = sampler
        self.dataset = sampler.dataset.dataset  # the real dataset.
        self.iter_obj = None

    def __iter__(self) -> Iterator[int]:
        """
        Notes self.dataset is actually an instance of IBSampler rather than OrderDP.
        """
        self.sampler.reset()
        if self.drop_last and len(self.sampler) % self.num_replicas != 0:  # type: ignore[arg-type]
            # Split to nearest available length that is evenly divisible.
            # This is to ensure each rank receives the same amount of data when
            # using this Sampler.
            self.num_samples = math.ceil(
                (len(self.sampler) - self.num_replicas) /
                self.num_replicas  # type: ignore[arg-type]
            )
        else:
            self.num_samples = math.ceil(
                len(self.sampler) / self.num_replicas)  # type: ignore[arg-type]
        self.total_size = self.num_samples * self.num_replicas

        if self.shuffle:
            # deterministically shuffle based on epoch and seed
            g = torch.Generator()
            g.manual_seed(self.seed + self.epoch)
            # type: ignore[arg-type]
            indices = torch.randperm(len(self.sampler), generator=g).tolist()
        else:
            indices = list(range(len(self.sampler)))  # type: ignore[arg-type]

        if not self.drop_last:
            # add extra samples to make it evenly divisible
            padding_size = self.total_size - len(indices)
            if padding_size <= len(indices):
                indices += indices[:padding_size]
            else:
                indices += (indices * math.ceil(padding_size /
                            len(indices)))[:padding_size]
        else:
            # remove tail of data to make it evenly divisible.
            indices = indices[:self.total_size]
        assert len(indices) == self.total_size
        indices = indices[self.rank:self.total_size:self.num_replicas]
        self.iter_obj = iter(itemgetter(*indices)(self.sampler))
        return self.iter_obj
