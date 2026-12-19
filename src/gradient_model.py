import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


class SurrogateMLP(nn.Module):
    def __init__(self, input_size=76):
        super().__init__()

        self.network = nn.Sequential(
            nn.Linear(input_size, 64),
            nn.ReLU(),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, 2)
        )

    def forward(self, x):
        return self.network(x)


if __name__ == "__main__":
    torch.set_num_threads(2)
    torch.manual_seed(42)

    model = SurrogateMLP()

    sample = torch.rand(32, 76)
    output = model(sample)

    print(model)
    print("Input shape:", sample.shape)
    print("Output shape:", output.shape)
    print("MODEL CHECK COMPLETE")   