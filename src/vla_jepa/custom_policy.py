import torch
from torch import nn

class MyPolicy(nn.Module):
    def __init__(self, input_dim=8, hidden_dim=128, output_dim=7):
        super().__init__()

        self.network = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),

            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),

            nn.Linear(hidden_dim, output_dim),
        )

    def forward(self, state):
        return self.network(state)

model = MyPolicy().to("cuda")