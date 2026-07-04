from torchvision import datasets, transforms
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader


transform = transforms.ToTensor()



train_dataset = datasets.MNIST(
    root="data",
    train=True,
    download=True,
    transform=transform
)


test_dataset = datasets.MNIST(
    root="data",
    train=False,
    download=True,
    transform=transform
)


train_loader = DataLoader(
    train_dataset,
    batch_size=64,
    shuffle=True
)

test_loader = DataLoader(
    train_dataset,
    batch_size=64,
    shuffle=False
)




images,labels = next(iter(train_loader))


print(images.shape)
print(labels.shape)

