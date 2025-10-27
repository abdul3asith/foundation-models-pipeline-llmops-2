

import os, random, numpy as np, torch
from torch.utils.data import Dataset, DataLoader
from glob import glob



def seed_everything(seed: int = 42):
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True, warn_only=True)


def seed_worker(_id):
    worker_seed = torch.initial_seed() % 2 ** 32
    np.random.seed(worker_seed)
    random.seed(worker_seed)



class ShardedTokenDataset(Dataset):

    def __init__(self, shards_dir: str):
        self.files = sorted(glob(os.path.join(shards_dir, "blocks_*.pt")))
        if not self.files:
            raise FileNotFoundError(f"No shard files found in {shards_dir}")


        self.index = []
        self.cache = {}
        for fi, fp in enumerate(self.files):
            t = torch.load(fp, map_location="cpu")
            n = t.size(0)
            self.index.extend([(fi, i) for i in range(n)])
        print(f"Loaded index for {len(self.files)} shard files "
              f"({len(self.index):,} total blocks)")

    def __len__(self):
        return len(self.index)

    def __getitem__(self, idx):
        fi, row = self.index[idx]
        if fi not in self.cache:
            self.cache = {fi: torch.load(self.files[fi], map_location="cpu")}
        block = self.cache[fi][row].long()
        return block, block



def get_dataloader(
        shards_dir: str = "data/tokenized/shards",
        batch_size: int = 8,
        shuffle: bool = True,
        num_workers: int = 2,
        seed: int = 42,
):
    seed_everything(seed)
    g = torch.Generator()
    g.manual_seed(seed)

    ds = ShardedTokenDataset(shards_dir)
    loader = DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        worker_init_fn=seed_worker,
        generator=g,
        pin_memory=False,
    )
    return loader


if __name__ == "__main__":
    loader = get_dataloader(batch_size=8)
    xb, yb = next(iter(loader))
    print(f"Batch shape: {xb.shape}")  # e.g. [8, 1024]
    os.makedirs("artifacts", exist_ok=True)
    torch.save({"xb": xb, "yb": yb}, "artifacts/sample_dataset.pt")
    print("✅ Sample batch saved at artifacts/sample_dataset.pt")
