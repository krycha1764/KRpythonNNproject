import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torchvision import datasets, transforms
from torch.optim.lr_scheduler import StepLR

import tt

def mnist(params, model, device):

	torch.manual_seed(params.seed)

	transform=transforms.Compose([
		transforms.ToTensor(),
		transforms.Normalize((0.1307,), (0.3081,))
		])

	dataset_mnist_train = datasets.MNIST('./data', train=True, download=True, transform=transform)
	dataset_mnist_test = datasets.MNIST('./data', train=False, transform=transform)

	train_kwargs = {'batch_size': params.batch_size}
	test_kwargs = {'batch_size': params.test_batch_size}
	accel_kwargs = {'num_workers': 1,
						'persistent_workers': True,
						'pin_memory': True,
						'shuffle': True}
	train_kwargs.update(accel_kwargs)
	test_kwargs.update(accel_kwargs)

	train_loader_mnist = torch.utils.data.DataLoader(dataset_mnist_train,**train_kwargs)
	test_loader_mnist = torch.utils.data.DataLoader(dataset_mnist_test, **test_kwargs)

	optimizer_mnist = optim.Adam(model.parameters(), lr=params.lr)
	scheduler_mnist = StepLR(optimizer_mnist, step_size=1, gamma=params.gamma)

	for epoch in range(1, params.epochs + 1):
		tt.train(10, model, device, train_loader_mnist, optimizer_mnist, epoch)
		correct = tt.test(model, device, test_loader_mnist)
		scheduler_mnist.step()

	#torch.save(model1_mnist.state_dict(), "mnist1.pt")
	return correct
