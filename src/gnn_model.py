import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import HeteroConv, SAGEConv, Linear

# For each kind of connector node: the name of the forward and the reverse connection
RELATIONS = {"card": ("uses", "rev_uses"),
             "device": ("uses", "rev_uses"),
             "holder": ("by", "rev_by")}


class FraudGNN(nn.Module):
    def __init__(self, in_dim, cat_sizes=(), emb_dim=8, hidden=64, use_graph=True,
                 entities=("card", "device")):
        super().__init__()
        self.use_graph = use_graph
        self.entities = tuple(entities)
        # One small learned "profile" table per category column
        self.embs = nn.ModuleList([nn.Embedding(n, emb_dim) for n in cat_sizes])
        self.tx_in = Linear(in_dim + emb_dim * len(cat_sizes), hidden)
        self.conv1 = HeteroConv({
            ("transaction", RELATIONS[e][0], e): SAGEConv((hidden, hidden), hidden)
            for e in self.entities}, aggr="sum")
        self.conv2 = HeteroConv({
            (e, RELATIONS[e][1], "transaction"): SAGEConv((hidden, hidden), hidden)
            for e in self.entities}, aggr="sum")
        self.out = Linear(hidden * 2, 1)

    def forward(self, data):
        # Step 1: numbers + category profiles -> one summary per transaction
        x = data["transaction"].x
        if len(self.embs) > 0:
            cat = data["transaction"].cat
            x = torch.cat([x] + [e(cat[:, k]) for k, e in enumerate(self.embs)], dim=1)
        h_tx = F.relu(self.tx_in(x))

        if not self.use_graph:
            # Control experiment: skip the graph, use only each transaction's own summary
            return self.out(torch.cat([h_tx, torch.zeros_like(h_tx)], dim=1)).squeeze(-1)

        # The connector nodes (cards, devices, ...) start empty: they have no notes of their own
        start = {"transaction": h_tx}
        for e in self.entities:
            start[e] = torch.zeros(data[e].num_nodes, h_tx.size(1))

        # Step 2: connector nodes listen to their transactions
        mid = self.conv1(start, data.edge_index_dict)
        mid = {k: F.relu(v) for k, v in mid.items()}

        # Step 3: transactions listen to their connector nodes
        end = self.conv2({"transaction": h_tx, **mid}, data.edge_index_dict)
        heard = F.relu(end["transaction"])

        # Combine own summary + what was heard, and output one score per transaction
        return self.out(torch.cat([h_tx, heard], dim=1)).squeeze(-1)
