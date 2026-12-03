
"""Pretrained ChemBERTa encoder with a readout head from models/readouts.py."""

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset
from rdkit import Chem

from models.readouts import build_readout


class Smiles(Dataset):
    def __init__(self, frame, targets):
        self.frame = frame.reset_index(drop=True)
        self.y = frame.reindex(columns=targets).to_numpy(dtype=np.float32)

    def __len__(self):
        return len(self.frame)

    def __getitem__(self, i):
        s = self.frame.iloc[i].SMILES
        mol = Chem.MolFromSmiles(s)

        if mol is None:
            raise ValueError(f"Invalid SMILES: {s}")

        return {
            "smiles": Chem.MolToSmiles(mol),
            "y": torch.tensor(self.y[i])
        }


class ChemBERTaModel(nn.Module):
    def __init__(self, cfg, readout, n_targets, data_dir, device):
        super().__init__()

        from transformers import AutoModel, AutoTokenizer

        self.cfg = cfg

        self.encoder = AutoModel.from_pretrained(
            cfg.checkpoint,
            trust_remote_code=False
        ).to(device)

        self.tokenizer = AutoTokenizer.from_pretrained(
            cfg.checkpoint,
            trust_remote_code=False
        )

        self.encoder.requires_grad_(not cfg.freeze_encoder)

        self.readout = build_readout(
            readout,
            self.encoder.config.hidden_size,
            n_targets
        ).to(device)

    @property
    def device(self):
        return next(self.encoder.parameters()).device

    def train(self, mode=True):
        super().train(mode)

        if self.cfg.freeze_encoder:
            self.encoder.eval()

        return self

    def fit_preprocessing(self, train):
        pass

    def collate(self, batch):
        out = self.tokenizer(
            [b["smiles"] for b in batch],
            padding=True,
            truncation=True,
            max_length=512,
            return_tensors="pt"
        )

        out["y"] = torch.stack([b["y"] for b in batch])

        return out

    def loader(self, frame, targets, batch_size, shuffle=False):
        return DataLoader(
            Smiles(frame, targets),
            batch_size=batch_size,
            shuffle=shuffle,
            collate_fn=self.collate,
            num_workers=0
        )

    def param_groups(self):
        groups = [
            {
                "params": list(self.readout.parameters()),
                "lr": self.cfg.readout_lr
            }
        ]

        if not self.cfg.freeze_encoder:
            groups.append({
                "params": list(self.encoder.parameters()),
                "lr": self.cfg.encoder_lr
            })

        return groups

    def forward(self, batch):
        ids = batch["input_ids"].to(self.device)
        mask = batch["attention_mask"].to(self.device)

        outputs = self.encoder(
            input_ids=ids,
            attention_mask=mask
        )

        x = outputs.last_hidden_state

        mask = mask.unsqueeze(-1).to(x.dtype)

        x = (x * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1e-9)

        return self.readout(x)
