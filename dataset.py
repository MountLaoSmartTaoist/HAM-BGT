import numpy as np
import torch
from torch.utils.data import Dataset
import os
import scipy


class myDataset(Dataset):
    def __init__(self, FC, HE, evalues, evectors, labels, args):
        super().__init__()
        self.FC = torch.tensor(FC, dtype=torch.float32).to(args.device)
        self.HE = torch.tensor(HE, dtype=torch.float32).to(args.device)
        self.evalues = torch.tensor(evalues, dtype=torch.float32).to(args.device)
        self.evectors = torch.tensor(evectors, dtype=torch.float32).to(args.device)
        self.labels = torch.tensor(labels, dtype=torch.long).to(args.device)

    def __getitem__(self, idx):
        FC = self.FC[idx]
        HE = self.HE[idx]
        evalues = self.evalues[idx]
        evectors = self.evectors[idx]
        labels = self.labels[idx]
        return {'FC': FC, 'HE': HE, 'evalues': evalues, 'evectors': evectors, 'labels': labels}

    def __len__(self):
        return self.labels.shape[0]
    
    def __getlabel__(self, idx):
        return self.labels[idx].item()

